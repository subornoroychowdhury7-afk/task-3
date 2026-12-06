"""Model packaging, checksum-verified loading, input validation, and top-3 inference API."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn

from cuisine_clf import __version__ as PACKAGE_VERSION
from cuisine_clf.data import (
    COUNTRY_CODE_NAMES,
    DEFAULT_RAW_DATA_PATH,
    OTHER_CLASS_LABEL,
    compute_file_sha256,
    load_raw_dataset,
)
from cuisine_clf.features import DROPPED_COLUMNS, RAW_FEATURE_COLUMNS

DEFAULT_MODEL_PATH = Path("models/cuisine_classifier.joblib")
DEFAULT_MODEL_CARD_PATH = Path("models/model_card.md")
DEFAULT_MODEL_METADATA_PATH = Path("models/model_metadata.json")

NUMERIC_INPUT_COLUMNS: tuple[str, ...] = (
    "Latitude",
    "Longitude",
    "Average Cost for two",
    "Price range",
    "Aggregate rating",
    "Votes",
)

LOW_CONFIDENCE_THRESHOLD = 0.35
LOW_MARGIN_THRESHOLD = 0.08


class InputValidationError(ValueError):
    """Raised when inference inputs fail schema, type, or range validation."""


class ModelIntegrityError(RuntimeError):
    """Raised when a serialized model artifact fails existence or checksum checks."""


@dataclass(frozen=True)
class ModelTaskSpec:
    """Extensible task descriptor allowing future multilabel models to coexist independently."""

    task_id: str
    target_scope: str
    is_multilabel: bool
    is_calibrated: bool
    score_type: str


PRIMARY_MODEL_TASK = ModelTaskSpec(
    task_id="primary_first_listed_16class",
    target_scope="primary_first_listed_cuisine",
    is_multilabel=False,
    is_calibrated=False,
    score_type="uncalibrated_model_score",
)


# Five hand-crafted example restaurants spanning distinct cuisines and geographies.
HAND_MADE_EXAMPLES: list[dict[str, Any]] = [
    {
        "Restaurant Name": "Tandoor Haveli",
        "Country Code": 1,
        "City": "New Delhi",
        "Locality": "Connaught Place",
        "Longitude": 77.2197,
        "Latitude": 28.6328,
        "Average Cost for two": 1200,
        "Has Table booking": "Yes",
        "Has Online delivery": "Yes",
        "Price range": 3,
        "Aggregate rating": 4.3,
        "Votes": 410,
    },
    {
        "Restaurant Name": "Bella Napoli Woodfire Pizza",
        "Country Code": 1,
        "City": "Mumbai",
        "Locality": "Bandra West",
        "Longitude": 72.8295,
        "Latitude": 19.0596,
        "Average Cost for two": 1400,
        "Has Table booking": "Yes",
        "Has Online delivery": "No",
        "Price range": 3,
        "Aggregate rating": 4.5,
        "Votes": 320,
    },
    {
        "Restaurant Name": "Golden Dragon Wok",
        "Country Code": 1,
        "City": "Bangalore",
        "Locality": "Indiranagar",
        "Longitude": 77.6408,
        "Latitude": 12.9784,
        "Average Cost for two": 800,
        "Has Table booking": "No",
        "Has Online delivery": "Yes",
        "Price range": 2,
        "Aggregate rating": 4.0,
        "Votes": 185,
    },
    {
        "Restaurant Name": "Sugar & Crumb Bakery",
        "Country Code": 1,
        "City": "Gurgaon",
        "Locality": "DLF Phase 4",
        "Longitude": 77.0816,
        "Latitude": 28.4673,
        "Average Cost for two": 450,
        "Has Table booking": "No",
        "Has Online delivery": "Yes",
        "Price range": 1,
        "Aggregate rating": 4.1,
        "Votes": 95,
    },
    {
        "Restaurant Name": "Bean & Brew Coffee House",
        "Country Code": 216,
        "City": "Austin",
        "Locality": "Downtown",
        "Longitude": -97.7431,
        "Latitude": 30.2672,
        "Average Cost for two": 35,
        "Has Table booking": "No",
        "Has Online delivery": "No",
        "Price range": 2,
        "Aggregate rating": 4.4,
        "Votes": 210,
    },
]


def validate_top_k(top_k: Any) -> int:
    """Validate that top_k is a positive integer (rejecting booleans, floats, strings, <=0)."""
    if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)):
        raise InputValidationError(f"top_k must be a positive integer, got {top_k!r}.")
    top_k_int = int(top_k)
    if top_k_int < 1:
        raise InputValidationError(f"top_k must be >= 1, got {top_k_int}.")
    return top_k_int


def _is_missing_scalar(val: Any) -> bool:
    if val is None:
        return True
    try:
        res = pd.isna(val)
        return bool(res) if isinstance(res, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def _coerce_records_to_df(
    records: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    if records is None:
        raise InputValidationError("Input records cannot be None.")
    if isinstance(records, pd.DataFrame):
        return records.copy()
    if isinstance(records, Mapping):
        if not records:
            raise InputValidationError("Input restaurant record dictionary cannot be empty.")
        return pd.DataFrame([dict(records)])
    if isinstance(records, (str, bytes)):
        raise InputValidationError("Input records must be a DataFrame, dict, or sequence of dicts.")
    if isinstance(records, Sequence):
        items = list(records)
        if not items:
            return pd.DataFrame(columns=list(RAW_FEATURE_COLUMNS))
        if not all(isinstance(item, Mapping) for item in items):
            raise InputValidationError("Every element in records sequence must be a mapping/dict.")
        if any(len(item) == 0 for item in items):
            raise InputValidationError("Input sequence contains an empty restaurant record dictionary.")
        return pd.DataFrame([dict(item) for item in items])
    raise InputValidationError(
        f"Unsupported records type {type(records).__name__}; expected DataFrame, dict, or list of dicts."
    )


def validate_and_prepare_records(
    records: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> tuple[pd.DataFrame, list[bool]]:
    """Validate schema, numeric types, and physical ranges before running sklearn inference.

    Returns:
        df_clean: Validated copy containing recognised raw feature columns (with +-inf -> NaN).
        had_nonfinite_per_row: Flags marking whether each row contained +-inf inputs sanitized to NaN.
    """
    df_raw = _coerce_records_to_df(records)
    if df_raw.empty:
        return df_raw, []

    # Drop Cuisines if passed in raw CSV uploads to guarantee target text is never treated as input.
    df_raw = df_raw.drop(columns=["Cuisines"], errors="ignore")

    recognized = [c for c in RAW_FEATURE_COLUMNS if c in df_raw.columns]
    if not recognized:
        raise InputValidationError(
            "Input contains none of the recognised restaurant feature columns: "
            + ", ".join(RAW_FEATURE_COLUMNS)
        )

    had_nonfinite = np.zeros(len(df_raw), dtype=bool)
    df_out = df_raw.copy()

    range_bounds: dict[str, tuple[float | None, float | None]] = {
        "Latitude": (-90.0, 90.0),
        "Longitude": (-180.0, 180.0),
        "Aggregate rating": (0.0, 5.0),
        "Price range": (1.0, 4.0),
        "Average Cost for two": (0.0, None),
        "Votes": (0.0, None),
    }

    for col in NUMERIC_INPUT_COLUMNS:
        if col not in df_out.columns:
            continue
        raw_vals = df_out[col].tolist()
        parsed_vals: list[float] = []
        for row_idx, val in enumerate(raw_vals):
            if _is_missing_scalar(val):
                parsed_vals.append(np.nan)
                continue
            if isinstance(val, bool):
                raise InputValidationError(
                    f"Row {row_idx}: column '{col}' expects a number, got boolean {val!r}."
                )
            if isinstance(val, str):
                stripped = val.strip()
                if stripped == "" or stripped.lower() in {"nan", "none", "null", "na", "n/a"}:
                    parsed_vals.append(np.nan)
                    continue
            try:
                num = float(val)
            except (TypeError, ValueError) as exc:
                raise InputValidationError(
                    f"Row {row_idx}: column '{col}' has invalid numeric value {val!r}."
                ) from exc

            if not np.isfinite(num):
                had_nonfinite[row_idx] = True
                parsed_vals.append(np.nan)
                continue

            lo, hi = range_bounds[col]
            if lo is not None and num < lo:
                raise InputValidationError(
                    f"Row {row_idx}: column '{col}' value {num} is below minimum {lo}."
                )
            if hi is not None and num > hi:
                raise InputValidationError(
                    f"Row {row_idx}: column '{col}' value {num} exceeds maximum {hi}."
                )
            parsed_vals.append(num)
        df_out[col] = pd.Series(parsed_vals, index=df_out.index, dtype="float64")

    # Keep only recognised feature columns + harmless dropped metadata columns if present.
    allowed_cols = set(RAW_FEATURE_COLUMNS) | set(DROPPED_COLUMNS)
    keep_cols = [c for c in df_out.columns if c in allowed_cols]
    return df_out[keep_cols].copy(), had_nonfinite.tolist()


def load_model_metadata(metadata_path: str | Path = DEFAULT_MODEL_METADATA_PATH) -> dict[str, Any] | None:
    """Load machine-readable model metadata JSON if available."""
    path = Path(metadata_path)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    verify_checksum: bool = True,
    expected_sha256: str | None = None,
    metadata_path: str | Path = DEFAULT_MODEL_METADATA_PATH,
) -> Any:
    """Reload a trusted packaged scikit-learn Pipeline after verifying artifact SHA-256 integrity."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at {path.resolve()}")
    if not path.is_file():
        raise ModelIntegrityError(f"Model artifact path is not a file: {path}")

    expected = expected_sha256
    if expected is None and verify_checksum:
        meta = load_model_metadata(metadata_path)
        if meta is not None:
            meta_artifact = Path(str(meta.get("artifact_path", ""))).name
            if not meta_artifact or meta_artifact == path.name:
                expected = meta.get("artifact_sha256")

    if verify_checksum and expected:
        actual = compute_file_sha256(path)
        if actual.lower() != str(expected).lower():
            raise ModelIntegrityError(
                f"Checksum mismatch for {path.name}: expected {expected[:12]}..., got {actual[:12]}..."
            )

    try:
        return joblib.load(path)
    except Exception as exc:
        raise ModelIntegrityError(f"Failed to deserialize model artifact {path.name}: {exc}") from exc


def _build_row_warnings(
    row: pd.Series,
    top_items: list[dict[str, Any]],
    had_nonfinite: bool,
) -> list[str]:
    warnings: list[str] = []

    raw_name = row.get("Restaurant Name")
    if _is_missing_scalar(raw_name) or str(raw_name).strip() == "":
        warnings.append(
            "Empty restaurant name: the classifier relies heavily on name character patterns, so uncertainty is elevated."
        )

    raw_cc = row.get("Country Code")
    country_str = "Unknown"
    if not _is_missing_scalar(raw_cc):
        try:
            cc_int = int(float(raw_cc))
            country_str = COUNTRY_CODE_NAMES.get(cc_int, f"Unknown ({cc_int})")
        except (TypeError, ValueError):
            country_str = str(raw_cc)
    if country_str != "India":
        warnings.append(
            f"Underrepresented geography ({country_str}): 90.6% of training data is India-based; offline non-India Macro-F1 is 0.2347."
        )

    if had_nonfinite:
        warnings.append("Non-finite numeric value(s) (+/-inf) were converted to missing and imputed.")

    missing_meta = []
    if _is_missing_scalar(row.get("Aggregate rating")) or float(row.get("Aggregate rating", 0) or 0) == 0.0:
        missing_meta.append("rating")
    if _is_missing_scalar(row.get("Average Cost for two")) or float(row.get("Average Cost for two", 0) or 0) <= 0.0:
        missing_meta.append("cost")
    if (
        _is_missing_scalar(row.get("Latitude"))
        or _is_missing_scalar(row.get("Longitude"))
        or float(row.get("Latitude", 0) or 0) == 0.0
        or float(row.get("Longitude", 0) or 0) == 0.0
    ):
        missing_meta.append("coordinates")
    if missing_meta:
        warnings.append(
            "Missing or zero-coded fields (" + ", ".join(missing_meta) + ") were handled via training-median imputation."
        )

    top1_score = float(top_items[0]["score"])
    margin = top1_score - float(top_items[1]["score"]) if len(top_items) > 1 else top1_score
    if top1_score < LOW_CONFIDENCE_THRESHOLD or margin < LOW_MARGIN_THRESHOLD:
        warnings.append(
            f"Low model confidence/separation (top score={top1_score:.2f}, margin={margin:.2f}); inspect all top-3 primary-cuisine candidates."
        )
    return warnings


def predict_top_k(
    records: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    model: Any | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    top_k: int = 3,
    verify_checksum: bool = True,
) -> list[dict[str, Any]]:
    """Predict top-K primary cuisine candidates with uncalibrated model scores.

    Note: The classifier outputs uncalibrated softmax scores from a class-balanced
    Logistic Regression model predicting the first-listed primary cuisine. Top-K
    candidates represent competing primary-cuisine hypotheses rather than calibrated
    probabilities or multi-label menu tags.
    """
    k_valid = validate_top_k(top_k)
    df_in, nonfinite_flags = validate_and_prepare_records(records)
    if df_in.empty:
        return []

    clf = model if model is not None else load_model(model_path, verify_checksum=verify_checksum)
    proba_matrix = clf.predict_proba(df_in)
    if not np.all(np.isfinite(proba_matrix)):
        raise RuntimeError("Model produced non-finite prediction scores.")

    classes = np.asarray(clf.classes_)
    k = min(k_valid, len(classes))

    results: list[dict[str, Any]] = []
    for row_idx in range(len(df_in)):
        row = df_in.iloc[row_idx]
        probs = proba_matrix[row_idx]
        top_indices = np.argsort(probs)[::-1][:k]
        top_items = [
            {
                "rank": rank,
                "cuisine": str(classes[cls_idx]),
                "score": round(float(probs[cls_idx]), 4),
                # Preserve 'probability' key for backward schema compatibility, labelled uncalibrated below.
                "probability": round(float(probs[cls_idx]), 4),
            }
            for rank, cls_idx in enumerate(top_indices, start=1)
        ]

        name_val = row.get("Restaurant Name")
        city_val = row.get("City")
        clean_name = "" if _is_missing_scalar(name_val) else str(name_val).strip()
        clean_city = "" if _is_missing_scalar(city_val) else str(city_val).strip()
        row_warnings = _build_row_warnings(
            row=row,
            top_items=top_items,
            had_nonfinite=nonfinite_flags[row_idx],
        )

        results.append(
            {
                "restaurant_name": clean_name,
                "city": clean_city,
                "predicted_cuisine": top_items[0]["cuisine"],
                "top_k": top_items,
                "score_type": PRIMARY_MODEL_TASK.score_type,
                "is_calibrated": PRIMARY_MODEL_TASK.is_calibrated,
                "target_scope": PRIMARY_MODEL_TASK.target_scope,
                "warnings": row_warnings,
            }
        )
    return results


def write_model_metadata(
    model_path: str | Path,
    metadata_path: str | Path,
    data_path: str | Path,
    classes: list[str],
    selection_summary: dict[str, Any],
    final_metrics: dict[str, Any],
) -> Path:
    """Persist machine-readable artifact checksum, runtime versions, and verified metrics."""
    payload = {
        "package_version": PACKAGE_VERSION,
        "artifact_path": Path(model_path).as_posix(),
        "artifact_sha256": compute_file_sha256(model_path),
        "data_path": Path(data_path).as_posix(),
        "data_sha256": compute_file_sha256(data_path) if Path(data_path).exists() else None,
        "model_family": selection_summary["selected_model_family"],
        "hyperparameters": selection_summary["selected_best_params"],
        "classes": classes,
        "raw_feature_columns": list(RAW_FEATURE_COLUMNS),
        "task_spec": {
            "task_id": PRIMARY_MODEL_TASK.task_id,
            "target_scope": PRIMARY_MODEL_TASK.target_scope,
            "is_multilabel": PRIMARY_MODEL_TASK.is_multilabel,
            "is_calibrated": PRIMARY_MODEL_TASK.is_calibrated,
            "score_type": PRIMARY_MODEL_TASK.score_type,
        },
        "historical_strict_metrics": final_metrics["strict_protocol"]["final_model"],
        "build_versions": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "integrity_note": (
            "SHA-256 verification protects against accidental file corruption or unexpected modification "
            "when loading the committed repository artifact; it is not a cryptographic signature."
        ),
    }
    out = Path(metadata_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def generate_model_card(
    model_path: str | Path,
    card_path: str | Path,
    data_path: str | Path,
    classes: list[str],
    selection_summary: dict[str, Any],
    final_metrics: dict[str, Any],
) -> Path:
    """Write models/model_card.md from verified data fingerprints, versions, and metrics."""
    data_sha = compute_file_sha256(data_path)
    model_sha = compute_file_sha256(model_path)
    s_m = final_metrics["strict_protocol"]["final_model"]
    r_m = final_metrics["standard_protocol"]["final_model"]
    d_m = final_metrics["strict_protocol"]["dummy_majority_baseline"]
    gap = final_metrics["leakage_gap"]

    card_lines = [
        "# Model Card — Restaurant Cuisine Classifier (Cognifyz Task 3)",
        "",
        "## Overview",
        f"- **Package Version:** `{PACKAGE_VERSION}`",
        f"- **Selected Model Family:** `{selection_summary['selected_model_family']}`",
        f"- **Artifact Path:** `{Path(model_path).as_posix()}` (SHA-256: `{model_sha}`)",
        f"- **Training Data:** `{Path(data_path).as_posix()}` (SHA-256: `{data_sha}`)",
        "- **Training Split Used for Packaged Artifact:** Strict-protocol training fold (`7,634` rows; `1,908` unseen-chain test rows held out so test-set reproduction can be verified directly after reload).",
        "- **Score Calibration Status:** Uncalibrated balanced-class softmax scores (`is_calibrated = false`). Post-hoc sigmoid/isotonic calibration degraded strict-CV Macro-F1 (`0.4402` -> `0.3753` / `0.3724`) by re-imposing majority-class priors.",
        "",
        "## Target Classes (16 Frozen Labels)",
        ", ".join(f"`{c}`" for c in classes),
        "",
        "## Hyperparameters",
        "```json",
        json.dumps(selection_summary["selected_best_params"], indent=2),
        "```",
        "",
        "## Verified Held-Out Evaluation Metrics",
        "",
        "| Protocol | Macro-F1 (95% CI) | Accuracy | Balanced Acc | Weighted-F1 | Top-3 Acc | Macro-F1 (Excl. Other) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        (
            f"| **Strict Split (Headline, n=1,908)** | "
            f"`{s_m['macro_f1']:.4f}` ([{s_m['macro_f1_ci95_low']:.4f}, {s_m['macro_f1_ci95_high']:.4f}]) | "
            f"`{s_m['accuracy']:.4f}` | `{s_m['balanced_accuracy']:.4f}` | "
            f"`{s_m['weighted_f1']:.4f}` | `{s_m['top_3_accuracy']:.4f}` | "
            f"`{s_m['without_other']['macro_f1']:.4f}` |"
        ),
        (
            f"| **Standard Split (Random 80/20, n=1,909)** | "
            f"`{r_m['macro_f1']:.4f}` ([{r_m['macro_f1_ci95_low']:.4f}, {r_m['macro_f1_ci95_high']:.4f}]) | "
            f"`{r_m['accuracy']:.4f}` | `{r_m['balanced_accuracy']:.4f}` | "
            f"`{r_m['weighted_f1']:.4f}` | `{r_m['top_3_accuracy']:.4f}` | "
            f"`{r_m['without_other']['macro_f1']:.4f}` |"
        ),
        (
            f"| **Majority Floor Baseline (Strict)** | "
            f"`{d_m['macro_f1']:.4f}` ([{d_m['macro_f1_ci95_low']:.4f}, {d_m['macro_f1_ci95_high']:.4f}]) | "
            f"`{d_m['accuracy']:.4f}` | `{d_m['balanced_accuracy']:.4f}` | "
            f"`{d_m['weighted_f1']:.4f}` | `{d_m['top_3_accuracy']:.4f}` | "
            f"`{d_m['without_other']['macro_f1']:.4f}` |"
        ),
        "",
        f"- **Chain-Memorisation Gap (Standard - Strict):** `+{gap['macro_f1_gap_pts']:.2f}` Macro-F1 points (`+{gap['accuracy_gap_pts']:.2f}` accuracy points).",
        "",
        "## Library & Runtime Versions",
        f"- Python: `{sys.version.split()[0]}` ({platform.platform()})",
        f"- scikit-learn: `{sklearn.__version__}`",
        f"- pandas: `{pd.__version__}`",
        f"- numpy: `{np.__version__}`",
        f"- joblib: `{joblib.__version__}`",
        "",
        "## Intended Use, Limitations & Biases",
        "- Predicts the **first-listed primary cuisine** across 15 major categories plus `"
        + OTHER_CLASS_LABEL
        + "`. Multi-cuisine venues list multiple labels where ordering can be arbitrary.",
        "- Top-3 candidates indicate competing primary-cuisine hypotheses, not three separate dishes guaranteed on a venue's menu.",
        "- Strongest on self-describing names (`Bakery`, `Ice Cream`, `Pizza`, `Cafe`); weakest on `Desserts` (`0.0800` F1) and `Italian` (`0.2338` F1).",
        "- Training data is **90.6% India-based**; Macro-F1 across present classes drops from `0.4577` (India) to `0.2347` (non-India). Not validated for international production use.",
    ]
    out_card = Path(card_path)
    out_card.parent.mkdir(parents=True, exist_ok=True)
    out_card.write_text("\n".join(card_lines) + "\n", encoding="utf-8")
    return out_card


def train_and_package_model(
    data_path: str | Path = DEFAULT_RAW_DATA_PATH,
    metrics_dir: str | Path = Path("reports/metrics"),
    model_path: str | Path = DEFAULT_MODEL_PATH,
    card_path: str | Path = DEFAULT_MODEL_CARD_PATH,
    metadata_path: str | Path = DEFAULT_MODEL_METADATA_PATH,
) -> dict[str, Any]:
    """Fit winning strict-train pipeline, save joblib artifact, metadata JSON, and model card."""
    # Lazy import keeps training dependencies (e.g., lightgbm) out of inference runtime.
    from cuisine_clf.data import build_splits_and_targets
    from cuisine_clf.modeling import build_pipeline_from_selection

    metrics_path = Path(metrics_dir)
    with (metrics_path / "model_selection_summary.json").open("r", encoding="utf-8") as fh:
        selection_summary = json.load(fh)
    with (metrics_path / "final_test_metrics.json").open("r", encoding="utf-8") as fh:
        final_metrics = json.load(fh)

    df, _ = load_raw_dataset(data_path)
    bundle = build_splits_and_targets(df)

    pipeline = build_pipeline_from_selection(selection_summary)
    X_strict_tr = bundle.X.iloc[bundle.strict_train_idx]
    y_strict_tr = bundle.y_16.iloc[bundle.strict_train_idx]
    pipeline.fit(X_strict_tr, y_strict_tr)

    out_model = Path(model_path)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_model, compress=3)

    classes = [str(c) for c in pipeline.classes_]
    write_model_metadata(
        model_path=out_model,
        metadata_path=metadata_path,
        data_path=data_path,
        classes=classes,
        selection_summary=selection_summary,
        final_metrics=final_metrics,
    )
    generate_model_card(
        model_path=out_model,
        card_path=card_path,
        data_path=data_path,
        classes=classes,
        selection_summary=selection_summary,
        final_metrics=final_metrics,
    )

    handmade_preds = predict_top_k(HAND_MADE_EXAMPLES, model=pipeline, top_k=3)
    with (metrics_path / "handmade_5_demo_predictions.json").open("w", encoding="utf-8") as fh:
        json.dump(handmade_preds, fh, indent=2)

    unlabelled_in = bundle.unlabelled_df.drop(columns=["Cuisines"], errors="ignore")
    unlabelled_preds = predict_top_k(unlabelled_in, model=pipeline, top_k=3)
    unlabelled_rows: list[dict[str, Any]] = []
    for idx, pred in enumerate(unlabelled_preds):
        row = bundle.unlabelled_df.iloc[idx]
        unlabelled_rows.append(
            {
                "Restaurant ID": int(row["Restaurant ID"]),
                "Restaurant Name": pred["restaurant_name"],
                "City": pred["city"],
                "Country Code": int(row["Country Code"]),
                "unverified_top1": pred["top_k"][0]["cuisine"],
                "unverified_top1_prob": pred["top_k"][0]["probability"],
                "unverified_top2": pred["top_k"][1]["cuisine"],
                "unverified_top2_prob": pred["top_k"][1]["probability"],
                "unverified_top3": pred["top_k"][2]["cuisine"],
                "unverified_top3_prob": pred["top_k"][2]["probability"],
                "verification_status": "UNVERIFIED (ground-truth Cuisines is NaN)",
            }
        )
    unlabelled_df_out = pd.DataFrame(unlabelled_rows)
    unlabelled_df_out.to_csv(metrics_path / "unlabelled_9_demo_predictions.csv", index=False)

    return {
        "model_path": str(out_model),
        "model_card_path": str(card_path),
        "model_metadata_path": str(metadata_path),
        "n_classes": len(classes),
        "handmade_predictions": handmade_preds,
        "unlabelled_demo_count": len(unlabelled_df_out),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Package model or run top-3 cuisine predictions.")
    parser.add_argument("--package", action="store_true", help="Fit, save joblib, and write model card.")
    parser.add_argument("--demo", action="store_true", help="Run top-3 prediction on 5 hand-made records.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    if args.package:
        out = train_and_package_model(model_path=args.model_path)
        print(json.dumps(out, indent=2))
    elif args.demo or not args.package:
        preds = predict_top_k(HAND_MADE_EXAMPLES, model_path=args.model_path, top_k=3)
        print(json.dumps(preds, indent=2))


if __name__ == "__main__":
    main()
