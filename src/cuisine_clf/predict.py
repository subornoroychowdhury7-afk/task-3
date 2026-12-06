"""Model packaging, model card generation, and top-3 inference API."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn

from cuisine_clf import __version__ as PACKAGE_VERSION
from cuisine_clf.data import (
    DEFAULT_RAW_DATA_PATH,
    OTHER_CLASS_LABEL,
    build_splits_and_targets,
    compute_file_sha256,
    load_raw_dataset,
)
from cuisine_clf.modeling import build_pipeline_from_selection

DEFAULT_MODEL_PATH = Path("models/cuisine_classifier.joblib")
DEFAULT_MODEL_CARD_PATH = Path("models/model_card.md")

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


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    """Reload a packaged scikit-learn cuisine classification Pipeline."""
    return joblib.load(Path(model_path))


def _coerce_records_to_df(
    records: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    if isinstance(records, pd.DataFrame):
        return records.copy()
    if isinstance(records, Mapping):
        return pd.DataFrame([dict(records)])
    return pd.DataFrame([dict(item) for item in records])


def predict_top_k(
    records: pd.DataFrame | Mapping[str, Any] | Sequence[Mapping[str, Any]],
    model: Any | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Predict the top-K cuisine classes and calibrated probabilities for raw restaurant records."""
    df_in = _coerce_records_to_df(records)
    if df_in.empty:
        return []

    clf = model if model is not None else load_model(model_path)
    proba_matrix = clf.predict_proba(df_in)
    classes = np.asarray(clf.classes_)
    k = min(top_k, len(classes))

    results: list[dict[str, Any]] = []
    for row_idx in range(len(df_in)):
        probs = proba_matrix[row_idx]
        top_indices = np.argsort(probs)[::-1][:k]
        top_items = [
            {
                "rank": rank,
                "cuisine": str(classes[cls_idx]),
                "probability": round(float(probs[cls_idx]), 4),
            }
            for rank, cls_idx in enumerate(top_indices, start=1)
        ]
        name_val = df_in.iloc[row_idx].get("Restaurant Name", "")
        results.append(
            {
                "restaurant_name": "" if pd.isna(name_val) else str(name_val),
                "city": str(df_in.iloc[row_idx].get("City", "")),
                "predicted_cuisine": top_items[0]["cuisine"],
                "top_k": top_items,
            }
        )
    return results


def generate_model_card(
    model_path: str | Path,
    card_path: str | Path,
    data_path: str | Path,
    classes: list[str],
    selection_summary: dict[str, Any],
    final_metrics: dict[str, Any],
) -> Path:
    """Write models/model_card.md from verified data fingerprints, versions, and metrics."""
    import joblib as _joblib
    import lightgbm as _lgb
    import matplotlib as _mpl
    import pandas as _pd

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
        f"- pandas: `{_pd.__version__}`",
        f"- numpy: `{np.__version__}`",
        f"- lightgbm: `{_lgb.__version__}`",
        f"- joblib: `{_joblib.__version__}`",
        f"- matplotlib: `{_mpl.__version__}`",
        "",
        "## Intended Use, Limitations & Biases",
        "- Predicts the **first-listed primary cuisine** across 15 major categories plus `"
        + OTHER_CLASS_LABEL
        + "`. Multi-cuisine venues list multiple labels where ordering can be arbitrary.",
        "- Strongest on self-describing names (`Bakery`, `Ice Cream`, `Pizza`, `Cafe`); weakest on `Desserts` (`0.0800` F1) and `Italian` (`0.2338` F1).",
        "- Training data is **90.6% India-based**; Macro-F1 across present classes drops from `0.4577` (India) to `0.2347` (non-India).",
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
) -> dict[str, Any]:
    """Fit winning strict-train pipeline, save joblib artifact, write model card, and run demos."""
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
    generate_model_card(
        model_path=out_model,
        card_path=card_path,
        data_path=data_path,
        classes=classes,
        selection_summary=selection_summary,
        final_metrics=final_metrics,
    )

    # Demonstrate inference on 5 hand-made examples.
    handmade_preds = predict_top_k(HAND_MADE_EXAMPLES, model=pipeline, top_k=3)
    with (metrics_path / "handmade_5_demo_predictions.json").open("w", encoding="utf-8") as fh:
        json.dump(handmade_preds, fh, indent=2)

    # Clearly labelled unverified demo on the 9 excluded US rows lacking Cuisines.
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
