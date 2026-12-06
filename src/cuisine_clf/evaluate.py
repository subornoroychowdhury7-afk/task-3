"""Final held-out evaluation, bootstrap CIs, slice/bias diagnostics, and interpretability."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import matplotlib
    import matplotlib.pyplot as plt

    if matplotlib.get_backend().lower() != "module://matplotlib_inline.backend_inline":
        matplotlib.use("Agg", force=False)
except ImportError:  # pragma: no cover - plotting only needed for evaluation figures
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.pipeline import Pipeline

from cuisine_clf.data import (
    COUNTRY_CODE_NAMES,
    DEFAULT_RAW_DATA_PATH,
    OKABE_ITO,
    OTHER_CLASS_LABEL,
    RANDOM_STATE,
    SplitDatasetBundle,
    build_splits_and_targets,
    load_raw_dataset,
)
from cuisine_clf.features import FeatureSetMode, build_feature_preprocessor
from cuisine_clf.modeling import build_estimator, build_pipeline_from_selection


def bootstrap_macro_f1_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    n_bootstrap: int = 1000,
    random_state: int = RANDOM_STATE,
) -> tuple[float, float]:
    """Compute a 95% percentile bootstrap confidence interval for Macro-F1."""
    rng = np.random.default_rng(random_state)
    n = len(y_true)
    scores = np.empty(n_bootstrap, dtype="float64")
    for idx in range(n_bootstrap):
        sample_idx = rng.integers(0, n, size=n)
        scores[idx] = f1_score(
            y_true[sample_idx],
            y_pred[sample_idx],
            labels=labels,
            average="macro",
            zero_division=0,
        )
    low, high = np.percentile(scores, [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)


def compute_full_test_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    classes: np.ndarray,
    n_bootstrap: int = 1000,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Compute aggregate classification metrics, 95% bootstrap CI, and without-Other scores."""
    y_true_arr = np.asarray(y_true)
    labels_all = list(classes)
    ci_low, ci_high = bootstrap_macro_f1_ci(
        y_true_arr,
        y_pred,
        labels=labels_all,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )

    metrics: dict[str, Any] = {
        "n_test": int(len(y_true_arr)),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true_arr, y_pred)), 4),
        "macro_precision": round(
            float(precision_score(y_true_arr, y_pred, labels=labels_all, average="macro", zero_division=0)),
            4,
        ),
        "macro_recall": round(
            float(recall_score(y_true_arr, y_pred, labels=labels_all, average="macro", zero_division=0)),
            4,
        ),
        "macro_f1": round(
            float(f1_score(y_true_arr, y_pred, labels=labels_all, average="macro", zero_division=0)),
            4,
        ),
        "macro_f1_ci95_low": ci_low,
        "macro_f1_ci95_high": ci_high,
        "n_bootstrap": int(n_bootstrap),
        "weighted_precision": round(
            float(precision_score(y_true_arr, y_pred, labels=labels_all, average="weighted", zero_division=0)),
            4,
        ),
        "weighted_recall": round(
            float(recall_score(y_true_arr, y_pred, labels=labels_all, average="weighted", zero_division=0)),
            4,
        ),
        "weighted_f1": round(
            float(f1_score(y_true_arr, y_pred, labels=labels_all, average="weighted", zero_division=0)),
            4,
        ),
        "top_3_accuracy": (
            round(float(top_k_accuracy_score(y_true_arr, y_proba, k=3, labels=classes)), 4)
            if y_proba is not None and len(classes) >= 3
            else None
        ),
    }

    named_mask = y_true_arr != OTHER_CLASS_LABEL
    named_labels = [lbl for lbl in labels_all if lbl != OTHER_CLASS_LABEL]
    ci_named_low, ci_named_high = bootstrap_macro_f1_ci(
        y_true_arr[named_mask],
        y_pred[named_mask],
        labels=named_labels,
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )
    metrics["without_other"] = {
        "n_test": int(named_mask.sum()),
        "accuracy": round(float(accuracy_score(y_true_arr[named_mask], y_pred[named_mask])), 4),
        "macro_f1": round(
            float(
                f1_score(
                    y_true_arr[named_mask],
                    y_pred[named_mask],
                    labels=named_labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            4,
        ),
        "macro_f1_ci95_low": ci_named_low,
        "macro_f1_ci95_high": ci_named_high,
    }
    return metrics


def build_per_cuisine_report(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
) -> pd.DataFrame:
    """Return a clean per-cuisine precision/recall/F1/support DataFrame."""
    report_dict = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    rows: list[dict[str, Any]] = []
    for cls in labels:
        stats = report_dict[cls]
        rows.append(
            {
                "cuisine": cls,
                "precision": round(float(stats["precision"]), 4),
                "recall": round(float(stats["recall"]), 4),
                "f1_score": round(float(stats["f1-score"]), 4),
                "support": int(stats["support"]),
            }
        )
    return pd.DataFrame(rows).sort_values("f1_score", ascending=False).reset_index(drop=True)


def extract_top_confused_pairs(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    top_n: int = 10,
) -> pd.DataFrame:
    """Compute the top N off-diagonal (true -> predicted) confusion pairs."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_totals = cm.sum(axis=1)
    pairs: list[dict[str, Any]] = []
    for i, true_cls in enumerate(labels):
        for j, pred_cls in enumerate(labels):
            if i == j or cm[i, j] == 0:
                continue
            pairs.append(
                {
                    "true_cuisine": true_cls,
                    "predicted_cuisine": pred_cls,
                    "count": int(cm[i, j]),
                    "pct_of_true_class": round(100.0 * float(cm[i, j]) / max(int(row_totals[i]), 1), 2),
                }
            )
    return (
        pd.DataFrame(pairs)
        .sort_values(["count", "pct_of_true_class"], ascending=[False, False])
        .head(top_n)
        .reset_index(drop=True)
    )


def evaluate_no_location_model(
    bundle: SplitDatasetBundle,
    selection_summary: dict[str, Any],
) -> dict[str, Any]:
    """Train the winning model configuration WITHOUT geographic features to measure geo reliance."""
    fam = str(selection_summary["selected_model_family"])
    best_params = dict(selection_summary["selected_best_params"])

    # Keep structured non-location columns + Restaurant Name TF-IDF, dropping Country/City/Lat/Lon/Locality.
    # Reuse the tuned TF-IDF parameters and classifier parameters from selection_summary.
    preprocessor = build_feature_preprocessor(
        feature_set="full",
        include_locality=False,
        scale_numeric=True,
        tfidf_analyzer=best_params.get("features__preprocess__name_tfidf__analyzer", "char"),
        tfidf_min_df=int(best_params.get("features__preprocess__name_tfidf__min_df", 2)),
        tfidf_max_features=int(best_params.get("features__preprocess__name_tfidf__max_features", 10000)),
    )
    # Remove location transformers cleanly from ColumnTransformer.
    col_tx = preprocessor.named_steps["preprocess"]
    col_tx.transformers = [
        item for item in col_tx.transformers
        if item[0] not in {"geo_coords", "geo_flag", "country_ohe", "city_ohe", "locality_freq"}
    ]

    clf_kwargs = {
        k.replace("clf__", ""): v
        for k, v in best_params.items()
        if k.startswith("clf__")
    }
    clf = build_estimator(model_family=fam, **clf_kwargs)
    pipe = Pipeline([("features", preprocessor), ("clf", clf)])

    X_tr = bundle.X.iloc[bundle.strict_train_idx]
    y_tr = bundle.y_16.iloc[bundle.strict_train_idx]
    X_te = bundle.X.iloc[bundle.strict_test_idx]
    y_te = bundle.y_16.iloc[bundle.strict_test_idx]

    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_te)
    proba = pipe.predict_proba(X_te)
    return compute_full_test_metrics(y_te, preds, proba, pipe.classes_, n_bootstrap=1000)


def compute_slice_and_bias_analysis(
    bundle: SplitDatasetBundle,
    strict_preds: np.ndarray,
    strict_metrics: dict[str, Any],
    standard_metrics: dict[str, Any],
    no_location_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Quantify geographic, multi-cuisine ambiguity, Other-bucket, and chain-leakage biases."""
    X_te = bundle.X.iloc[bundle.strict_test_idx].reset_index(drop=True)
    y_te = bundle.y_16.iloc[bundle.strict_test_idx].reset_index(drop=True)
    raw_cuisines_te = bundle.raw_cuisines.iloc[bundle.strict_test_idx].reset_index(drop=True)

    def _slice_stats(mask: pd.Series, label_name: str) -> dict[str, Any]:
        y_s = y_te.loc[mask].to_numpy()
        p_s = strict_preds[mask.to_numpy()]
        present = sorted(set(y_s))
        return {
            "slice": label_name,
            "n_rows": int(mask.sum()),
            "pct_of_test": round(100.0 * float(mask.mean()), 2),
            "n_true_classes_present": len(present),
            "accuracy": round(float(accuracy_score(y_s, p_s)), 4),
            "macro_f1_present_classes": round(
                float(f1_score(y_s, p_s, labels=present, average="macro", zero_division=0)),
                4,
            ),
        }

    # 1. India vs Non-India slice.
    is_india = X_te["Country Code"] == 1
    geo_slices = [
        _slice_stats(is_india, "India (Country Code 1)"),
        _slice_stats(~is_india, "Non-India (14 Countries)"),
    ]

    # Top cities slice (top 5 cities by test volume + remaining).
    top_cities = X_te["City"].value_counts().head(5).index.tolist()
    city_slices = [_slice_stats(X_te["City"] == c, f"City: {c}") for c in top_cities]
    city_slices.append(_slice_stats(~X_te["City"].isin(top_cities), "All Other Cities"))

    # 2. Multi-cuisine label ambiguity slice (computed strictly post-hoc on test rows).
    cuisine_lists = raw_cuisines_te.astype(str).str.split(",").apply(
        lambda items: [item.strip() for item in items if item.strip()]
    )
    cuisine_counts = cuisine_lists.str.len()
    single_mask = cuisine_counts == 1
    multi_mask = cuisine_counts >= 2
    ambiguity_slices = [
        _slice_stats(single_mask, "Single-cuisine restaurants (1 label)"),
        _slice_stats(multi_mask, "Multi-cuisine restaurants (2+ labels)"),
    ]

    # Check how often the predicted named cuisine is among ANY listed cuisine of that restaurant.
    vocab_set = set(bundle.frozen_vocab_15)
    any_listed_hits: list[bool] = []
    for pred, listed in zip(strict_preds, cuisine_lists):
        mapped_listed = {c if c in vocab_set else OTHER_CLASS_LABEL for c in listed}
        any_listed_hits.append(pred in mapped_listed)
    any_listed_rate_all = round(float(np.mean(any_listed_hits)), 4)
    any_listed_rate_multi = round(float(np.mean(np.array(any_listed_hits)[multi_mask.to_numpy()])), 4)

    # 3. Chain-memorisation gap between Standard and Strict test splits.
    leakage_gap = {
        "strict_accuracy": strict_metrics["accuracy"],
        "standard_accuracy": standard_metrics["accuracy"],
        "accuracy_gap_pts": round((standard_metrics["accuracy"] - strict_metrics["accuracy"]) * 100.0, 2),
        "strict_macro_f1": strict_metrics["macro_f1"],
        "standard_macro_f1": standard_metrics["macro_f1"],
        "macro_f1_gap_pts": round((standard_metrics["macro_f1"] - strict_metrics["macro_f1"]) * 100.0, 2),
    }

    # 4. Geographic feature reliance (Full vs No-Location on Strict Test).
    geo_reliance = {
        "full_accuracy": strict_metrics["accuracy"],
        "no_location_accuracy": no_location_metrics["accuracy"],
        "accuracy_drop_pts": round((strict_metrics["accuracy"] - no_location_metrics["accuracy"]) * 100.0, 2),
        "full_macro_f1": strict_metrics["macro_f1"],
        "no_location_macro_f1": no_location_metrics["macro_f1"],
        "macro_f1_drop_pts": round((strict_metrics["macro_f1"] - no_location_metrics["macro_f1"]) * 100.0, 2),
    }

    return {
        "india_vs_non_india": geo_slices,
        "top_cities": city_slices,
        "single_vs_multi_cuisine": ambiguity_slices,
        "any_listed_cuisine_match_rate": {
            "overall": any_listed_rate_all,
            "multi_cuisine_only": any_listed_rate_multi,
        },
        "chain_memorisation_gap": leakage_gap,
        "location_ablation_on_test": geo_reliance,
    }


def compute_grouped_permutation_importance(
    fitted_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    baseline_macro_f1: float,
    n_repeats: int = 10,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Measure Macro-F1 drop when permuting each logical raw feature family together."""
    feature_families: dict[str, list[str]] = {
        "Name Text (Restaurant Name)": ["Restaurant Name"],
        "Location (Country, City, Locality, Lat/Lon)": [
            "Country Code",
            "City",
            "Locality",
            "Latitude",
            "Longitude",
        ],
        "Price & Country-Rel Cost": ["Price range", "Average Cost for two"],
        "Rating & Popularity (Rating, Votes)": ["Aggregate rating", "Votes"],
        "Service Flags (Booking, Delivery)": ["Has Table booking", "Has Online delivery"],
    }

    rng = np.random.default_rng(random_state)
    labels = list(fitted_pipeline.classes_)
    rows: list[dict[str, Any]] = []

    for family_name, cols in feature_families.items():
        drops = np.empty(n_repeats, dtype="float64")
        for rep in range(n_repeats):
            X_perm = X_test.copy()
            perm_idx = rng.permutation(len(X_perm))
            for col in cols:
                if col in X_perm.columns:
                    X_perm[col] = X_perm[col].iloc[perm_idx].to_numpy()
            preds = fitted_pipeline.predict(X_perm)
            perm_f1 = f1_score(
                y_test, preds, labels=labels, average="macro", zero_division=0
            )
            drops[rep] = baseline_macro_f1 - float(perm_f1)
        rows.append(
            {
                "feature_family": family_name,
                "n_raw_columns": len(cols),
                "macro_f1_drop_mean": round(float(drops.mean()), 4),
                "macro_f1_drop_std": round(float(drops.std(ddof=1)), 4),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("macro_f1_drop_mean", ascending=False)
        .reset_index(drop=True)
    )


def extract_top_ngrams_per_cuisine(
    fitted_lr_pipeline: Pipeline,
    top_n: int = 8,
) -> pd.DataFrame:
    """Extract top positive character n-grams per cuisine from a fitted Logistic Regression pipeline."""
    clf = fitted_lr_pipeline.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return pd.DataFrame()

    col_tx = fitted_lr_pipeline.named_steps["features"].named_steps["preprocess"]
    feature_names = col_tx.get_feature_names_out()
    tfidf_mask = np.array([str(name).startswith("name_tfidf__") for name in feature_names])
    tfidf_terms = np.array([str(name).replace("name_tfidf__", "", 1) for name in feature_names[tfidf_mask]])

    rows: list[dict[str, Any]] = []
    for cls_idx, cls_name in enumerate(clf.classes_):
        weights = clf.coef_[cls_idx, tfidf_mask]
        top_idx = np.argsort(weights)[::-1][:top_n]
        for rank, feat_idx in enumerate(top_idx, start=1):
            rows.append(
                {
                    "cuisine": str(cls_name),
                    "rank": rank,
                    "ngram": repr(str(tfidf_terms[feat_idx])),
                    "coef_weight": round(float(weights[feat_idx]), 4),
                }
            )
    return pd.DataFrame(rows)


def plot_model_comparison_and_leakage_gap(
    cv_comparison_df: pd.DataFrame,
    feature_ablation_df: pd.DataFrame,
    strict_metrics: dict[str, Any],
    standard_metrics: dict[str, Any],
    selected_family: str,
    output_path: Path,
) -> Path:
    """Plot 3-panel summary of CV weighting comparison, feature ablation, and leakage gap."""
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4))

    # Panel A: CV Model & Weighting Comparison.
    ax0 = axes[0]
    sub0 = cv_comparison_df.sort_values("cv_macro_f1_mean", ascending=True)
    colors0 = [
        OKABE_ITO["slate"] if fam == "dummy"
        else (OKABE_ITO["blue"] if w != "None" else OKABE_ITO["orange"])
        for fam, w in zip(sub0["model_family"], sub0["class_weight"])
    ]
    bars0 = ax0.barh(sub0["model"], sub0["cv_macro_f1_mean"], color=colors0, height=0.65)
    for bar, val in zip(bars0, sub0["cv_macro_f1_mean"]):
        ax0.text(val + 0.008, bar.get_y() + bar.get_height() / 2.0, f"{val:.3f}", va="center", fontsize=8.8)
    ax0.set_xlim(0, 0.52)
    ax0.set_xlabel("Strict Grouped CV Macro-F1", fontsize=10, fontweight="bold")
    ax0.set_title("A. Baselines & Class Weighting (CV)", fontsize=11.5, fontweight="bold", pad=10)
    ax0.tick_params(axis="y", labelsize=8.5)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Feature Ablation for Winner.
    ax1 = axes[1]
    sub1 = feature_ablation_df.loc[feature_ablation_df["model_family"] == selected_family].copy()
    label_map = {
        "structured": "Structured Only",
        "structured_location": "+ Location",
        "full": "+ Name TF-IDF (Full)",
    }
    sub1["stage"] = sub1["feature_set"].map(label_map)
    x_pos = np.arange(len(sub1))
    width = 0.36
    b1 = ax1.bar(x_pos - width / 2, sub1["cv_macro_f1_mean"], width, label="Macro-F1", color=OKABE_ITO["blue"])
    b2 = ax1.bar(x_pos + width / 2, sub1["cv_accuracy_mean"], width, label="Accuracy", color=OKABE_ITO["green"])
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(sub1["stage"], fontsize=9)
    ax1.set_ylim(0, 0.62)
    ax1.set_ylabel("Strict Grouped CV Score", fontsize=10, fontweight="bold")
    ax1.set_title("B. Feature Family Ablation", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=8.8, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Standard vs Strict Chain-Leakage Gap on Held-Out Test.
    ax2 = axes[2]
    metric_names = ["Macro-F1", "Accuracy", "Top-3 Accuracy"]
    strict_vals = [
        strict_metrics["macro_f1"],
        strict_metrics["accuracy"],
        strict_metrics["top_3_accuracy"],
    ]
    std_vals = [
        standard_metrics["macro_f1"],
        standard_metrics["accuracy"],
        standard_metrics["top_3_accuracy"],
    ]
    x2 = np.arange(len(metric_names))
    bs1 = ax2.bar(x2 - width / 2, strict_vals, width, label="Strict (No Shared Chains)", color=OKABE_ITO["vermilion"])
    bs2 = ax2.bar(x2 + width / 2, std_vals, width, label="Standard (Random 80/20)", color=OKABE_ITO["sky"])
    for bars in (bs1, bs2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metric_names, fontsize=9.2)
    ax2.set_ylim(0, 0.98)
    ax2.set_ylabel("Held-Out Test Score", fontsize=10, fontweight="bold")
    ax2.set_title("C. Chain-Memorisation Leakage Gap", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Model Selection, Incremental Feature Signal, and Chain-Split Leakage Impact",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    output_path: Path,
) -> Path:
    """Plot row-normalised 16x16 confusion matrix with colour-blind-safe colormap."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype("float64") / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(11.5, 9.6))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="cividis", vmin=0.0, vmax=0.85)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    cbar.set_label("Row-Normalised Recall Proportion", fontsize=10, fontweight="bold")

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Cuisine", fontsize=11, fontweight="bold")
    ax.set_ylabel("True First-Listed Cuisine", fontsize=11, fontweight="bold")
    ax.set_title(
        "Row-Normalised Confusion Matrix — Strict Held-Out Test Set (n = 1,908)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    thresh = 0.45
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm_norm[i, j]
            if val >= 0.03 or i == j:
                txt_color = "black" if val > thresh else "white"
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=7.5,
                    fontweight="bold" if i == j else "normal",
                )

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_per_cuisine_f1_vs_support(
    per_cuisine_df: pd.DataFrame,
    macro_f1: float,
    output_path: Path,
) -> Path:
    """Plot per-cuisine F1 scores sorted descending alongside test-set class support."""
    sub = per_cuisine_df.sort_values("f1_score", ascending=True).reset_index(drop=True)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.5, 6.2), gridspec_kw={"width_ratios": [1.4, 1.0]})

    colors = [
        OKABE_ITO["slate"] if c == OTHER_CLASS_LABEL
        else (OKABE_ITO["blue"] if f >= macro_f1 else OKABE_ITO["vermilion"])
        for c, f in zip(sub["cuisine"], sub["f1_score"])
    ]
    bars0 = ax0.barh(sub["cuisine"], sub["f1_score"], color=colors, height=0.7)
    ax0.axvline(macro_f1, color=OKABE_ITO["dark"], linestyle="--", linewidth=1.3, label=f"Macro-F1 ({macro_f1:.3f})")
    for bar, (_, row) in zip(bars0, sub.iterrows()):
        ax0.text(
            row["f1_score"] + 0.012,
            bar.get_y() + bar.get_height() / 2.0,
            f"{row['f1_score']:.3f} (n={int(row['support'])})",
            va="center",
            fontsize=8.6,
        )
    ax0.set_xlim(0, 0.92)
    ax0.set_xlabel("F1 Score (Strict Test)", fontsize=10.5, fontweight="bold")
    ax0.set_ylabel("Cuisine Class", fontsize=10.5, fontweight="bold")
    ax0.set_title("A. Per-Cuisine F1 Score (Best vs. Worst)", fontsize=12, fontweight="bold", pad=10)
    ax0.legend(loc="lower right", fontsize=9, frameon=True)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: F1 vs Test Support scatter with clean integer log ticks and non-overlapping labels.
    from matplotlib.ticker import NullFormatter, ScalarFormatter

    offsets_pts: dict[str, tuple[int, int, str]] = {
        "Ice Cream": (-6, 8, "right"),
        "Pizza": (8, 8, "left"),
        "Bakery": (0, 8, "center"),
        "Cafe": (0, -14, "center"),
        "Mithai": (0, 8, "center"),
        "North Indian": (-6, -15, "right"),
        "South Indian": (7, 7, "left"),
        "American": (8, -4, "left"),
        "Street Food": (-7, -11, "right"),
        "Fast Food": (0, -14, "center"),
        "Chinese": (8, 6, "left"),
        "Other": (0, 8, "center"),
        "Continental": (8, 5, "left"),
        "Mughlai": (-7, 6, "right"),
        "Italian": (8, -5, "left"),
        "Desserts": (8, 4, "left"),
    }

    for _, row in sub.iterrows():
        cname = str(row["cuisine"])
        is_other = cname == OTHER_CLASS_LABEL
        col = OKABE_ITO["slate"] if is_other else OKABE_ITO["blue"]
        ax1.scatter(
            row["support"],
            row["f1_score"],
            s=75,
            color=col,
            alpha=0.9,
            edgecolors="white",
            linewidth=0.8,
            zorder=3,
        )
        dx, dy, ha = offsets_pts.get(cname, (0, 7, "center"))
        ax1.annotate(
            cname,
            xy=(row["support"], row["f1_score"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            ha=ha,
            va="center",
        )
    ax1.axhline(macro_f1, color=OKABE_ITO["dark"], linestyle="--", linewidth=1.1, alpha=0.7)
    ax1.set_xscale("log")
    ax1.set_xticks([30, 50, 100, 200, 300, 600])
    ax1.xaxis.set_major_formatter(ScalarFormatter())
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlim(24, 780)
    ax1.set_ylim(0.04, 0.85)
    ax1.set_xlabel("Strict Test Support (log scale)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("F1 Score", fontsize=10.5, fontweight="bold")
    ax1.set_title("B. F1 Score vs. Class Support", fontsize=12, fontweight="bold", pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(
        "Cuisine-Level Generalisation on Unseen Restaurants (Strict Test Set)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_bias_and_slice_analysis(
    bias_summary: dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot quantified bias slices: geography, multi-cuisine ambiguity, and location ablation."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: India vs Non-India & Top Cities Accuracy vs. Macro-F1.
    ax0 = axes[0]
    geo_items = bias_summary["india_vs_non_india"] + bias_summary["top_cities"][:4]
    labels0 = [
        f"{item['slice'].replace('City: ', '').replace(' (Country Code 1)', '').replace(' (14 Countries)', '')}\n(n={item['n_rows']})"
        for item in geo_items
    ][::-1]
    accs0 = [item["accuracy"] for item in geo_items][::-1]
    f1s0 = [item["macro_f1_present_classes"] for item in geo_items][::-1]
    y0 = np.arange(len(labels0))
    h0 = 0.36
    b_acc = ax0.barh(y0 + h0 / 2, accs0, height=h0, color=OKABE_ITO["sky"], label="Accuracy")
    b_f1 = ax0.barh(y0 - h0 / 2, f1s0, height=h0, color=OKABE_ITO["blue"], label="Macro-F1 (present)")
    for bars in (b_acc, b_f1):
        for bar in bars:
            val = bar.get_width()
            ax0.text(val + 0.012, bar.get_y() + bar.get_height() / 2.0, f"{val:.2f}", va="center", fontsize=7.8)
    ax0.set_yticks(y0)
    ax0.set_yticklabels(labels0, fontsize=8.5)
    ax0.set_xlim(0, 0.82)
    ax0.set_xlabel("Score on Strict Test Slice", fontsize=10, fontweight="bold")
    ax0.set_title("A. Geographic Bias (India vs. Non-India & Cities)", fontsize=11.2, fontweight="bold", pad=10)
    ax0.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Single-cuisine vs Multi-cuisine ambiguity + Any-listed hit rate.
    ax1 = axes[1]
    amb = bias_summary["single_vs_multi_cuisine"]
    hit = bias_summary["any_listed_cuisine_match_rate"]
    labels1 = ["Single-Cuisine\n(First=Exact)", "Multi-Cuisine\n(First=Exact)", "Multi-Cuisine\n(Any Listed Match)"]
    vals1 = [amb[0]["accuracy"], amb[1]["accuracy"], hit["multi_cuisine_only"]]
    cols1 = [OKABE_ITO["green"], OKABE_ITO["orange"], OKABE_ITO["blue"]]
    bars1 = ax1.bar(labels1, vals1, color=cols1, width=0.55)
    for bar, v in zip(bars1, vals1):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax1.set_ylim(0, 0.85)
    ax1.set_ylabel("Accuracy / Hit Rate", fontsize=10, fontweight="bold")
    ax1.set_title("B. Multi-Cuisine Label Ambiguity", fontsize=11.2, fontweight="bold", pad=10)
    ax1.tick_params(axis="x", labelsize=8.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: Removing Location Features on Strict Test.
    ax2 = axes[2]
    loc = bias_summary["location_ablation_on_test"]
    x2 = np.arange(2)
    w = 0.34
    b_full = ax2.bar(x2 - w / 2, [loc["full_macro_f1"], loc["full_accuracy"]], w, label="Full Model", color=OKABE_ITO["blue"])
    b_noloc = ax2.bar(x2 + w / 2, [loc["no_location_macro_f1"], loc["no_location_accuracy"]], w, label="Without Location", color=OKABE_ITO["vermilion"])
    for bars in (b_full, b_noloc):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Macro-F1", "Accuracy"], fontsize=9.8)
    ax2.set_ylim(0, 0.65)
    ax2.set_ylabel("Strict Test Score", fontsize=10, fontweight="bold")
    ax2.set_title("C. Reliance on Geographic Features", fontsize=11.2, fontweight="bold", pad=10)
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Quantified Model Challenges and Dataset Biases (Strict Test Set)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_interpretability_importance_and_ngrams(
    perm_df: pd.DataFrame,
    ngrams_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot grouped permutation importance alongside top character n-grams for sample cuisines."""
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15.5, 5.6), gridspec_kw={"width_ratios": [1.0, 1.25]})

    sub0 = perm_df.sort_values("macro_f1_drop_mean", ascending=True)
    bars0 = ax0.barh(
        sub0["feature_family"],
        sub0["macro_f1_drop_mean"],
        xerr=sub0["macro_f1_drop_std"],
        color=OKABE_ITO["blue"],
        height=0.58,
        capsize=4,
    )
    max_drop = float(sub0["macro_f1_drop_mean"].max())
    for bar, (_, row) in zip(bars0, sub0.iterrows()):
        ax0.text(
            max(row["macro_f1_drop_mean"], 0.0) + max(row["macro_f1_drop_std"], 0.0) + max_drop * 0.03,
            bar.get_y() + bar.get_height() / 2.0,
            f"{row['macro_f1_drop_mean']:.4f}",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    ax0.set_xlim(min(0.0, float(sub0["macro_f1_drop_mean"].min()) - 0.02), max_drop * 1.28)
    ax0.set_xlabel("Mean Macro-F1 Drop When Permuted (10 Repeats)", fontsize=10, fontweight="bold")
    ax0.set_title("A. Grouped Permutation Importance (Strict Test)", fontsize=11.8, fontweight="bold", pad=10)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: Top 3 positive char n-grams for 6 diverse cuisines.
    focus_cuisines = ["Pizza", "Bakery", "Cafe", "Mithai", "South Indian", "Chinese"]
    sub1 = ngrams_df.loc[
        (ngrams_df["cuisine"].isin(focus_cuisines)) & (ngrams_df["rank"] <= 3)
    ].copy()
    sub1["label"] = sub1["cuisine"] + " : " + sub1["ngram"]
    sub1 = sub1.sort_values(["cuisine", "coef_weight"], ascending=[False, True])
    palette_map = {
        "Pizza": OKABE_ITO["vermilion"],
        "Bakery": OKABE_ITO["orange"],
        "Cafe": OKABE_ITO["green"],
        "Mithai": OKABE_ITO["purple"],
        "South Indian": OKABE_ITO["sky"],
        "Chinese": OKABE_ITO["blue"],
    }
    colors1 = [palette_map.get(c, OKABE_ITO["slate"]) for c in sub1["cuisine"]]
    bars1 = ax1.barh(sub1["label"], sub1["coef_weight"], color=colors1, height=0.7)
    max_w = float(sub1["coef_weight"].max())
    for bar, val in zip(bars1, sub1["coef_weight"]):
        ax1.text(val + max_w * 0.02, bar.get_y() + bar.get_height() / 2.0, f"+{val:.2f}", va="center", fontsize=8.2)
    ax1.set_xlim(0, max_w * 1.18)
    ax1.set_xlabel("Logistic Regression Log-Odds Weight", fontsize=10, fontweight="bold")
    ax1.set_title("B. Top Character N-Grams Driving Predictions", fontsize=11.8, fontweight="bold", pad=10)
    ax1.tick_params(axis="y", labelsize=8.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Model Interpretability: What Signals Drive Cuisine Predictions?",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_phase5_evaluation(
    data_path: str | Path = DEFAULT_RAW_DATA_PATH,
    metrics_dir: str | Path = Path("reports/metrics"),
    figures_dir: str | Path = Path("reports/figures"),
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    """Evaluate final model once on Strict & Standard test sets, run diagnostics & plots."""
    metrics_path = Path(metrics_dir)
    figures_path = Path(figures_dir)
    metrics_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    with (metrics_path / "model_selection_summary.json").open("r", encoding="utf-8") as fh:
        selection_summary = json.load(fh)
    cv_comparison_df = pd.read_csv(metrics_path / "cv_model_comparison.csv")
    feature_ablation_df = pd.read_csv(metrics_path / "cv_feature_ablation.csv")

    df, _ = load_raw_dataset(data_path)
    bundle = build_splits_and_targets(df)

    # 1. Strict Headline Protocol (fit once on strict_train, evaluate once on strict_test).
    strict_pipe = build_pipeline_from_selection(selection_summary)
    X_strict_tr = bundle.X.iloc[bundle.strict_train_idx]
    y_strict_tr = bundle.y_16.iloc[bundle.strict_train_idx]
    X_strict_te = bundle.X.iloc[bundle.strict_test_idx]
    y_strict_te = bundle.y_16.iloc[bundle.strict_test_idx]

    strict_pipe.fit(X_strict_tr, y_strict_tr)
    strict_preds = strict_pipe.predict(X_strict_te)
    strict_proba = strict_pipe.predict_proba(X_strict_te)
    strict_metrics = compute_full_test_metrics(
        y_strict_te, strict_preds, strict_proba, strict_pipe.classes_, n_bootstrap=n_bootstrap
    )

    dummy_strict = DummyClassifier(strategy="most_frequent").fit(X_strict_tr, y_strict_tr)
    dummy_strict_preds = dummy_strict.predict(X_strict_te)
    dummy_strict_metrics = compute_full_test_metrics(
        y_strict_te,
        dummy_strict_preds,
        dummy_strict.predict_proba(X_strict_te),
        dummy_strict.classes_,
        n_bootstrap=n_bootstrap,
    )

    # 2. Standard Comparison Protocol (identical chosen settings on random 80/20 split).
    std_pipe = build_pipeline_from_selection(selection_summary)
    X_std_tr = bundle.X.iloc[bundle.standard_train_idx]
    y_std_tr = bundle.y_16.iloc[bundle.standard_train_idx]
    X_std_te = bundle.X.iloc[bundle.standard_test_idx]
    y_std_te = bundle.y_16.iloc[bundle.standard_test_idx]

    std_pipe.fit(X_std_tr, y_std_tr)
    std_preds = std_pipe.predict(X_std_te)
    std_proba = std_pipe.predict_proba(X_std_te)
    std_metrics = compute_full_test_metrics(
        y_std_te, std_preds, std_proba, std_pipe.classes_, n_bootstrap=n_bootstrap
    )

    dummy_std = DummyClassifier(strategy="most_frequent").fit(X_std_tr, y_std_tr)
    dummy_std_metrics = compute_full_test_metrics(
        y_std_te,
        dummy_std.predict(X_std_te),
        dummy_std.predict_proba(X_std_te),
        dummy_std.classes_,
        n_bootstrap=n_bootstrap,
    )

    # 3. Per-cuisine reports & confusion pairs.
    ordered_labels = [*bundle.frozen_vocab_15, OTHER_CLASS_LABEL]
    per_cuisine_strict_df = build_per_cuisine_report(y_strict_te, strict_preds, ordered_labels)
    per_cuisine_std_df = build_per_cuisine_report(y_std_te, std_preds, ordered_labels)
    per_cuisine_strict_df.to_csv(metrics_path / "per_cuisine_report_strict.csv", index=False)
    per_cuisine_std_df.to_csv(metrics_path / "per_cuisine_report_standard.csv", index=False)

    confused_df = extract_top_confused_pairs(y_strict_te, strict_preds, ordered_labels, top_n=10)
    confused_df.to_csv(metrics_path / "top_confused_pairs_strict.csv", index=False)

    # 4. No-location ablation & bias/slice diagnostics.
    no_location_metrics = evaluate_no_location_model(bundle, selection_summary)
    bias_summary = compute_slice_and_bias_analysis(
        bundle=bundle,
        strict_preds=strict_preds,
        strict_metrics=strict_metrics,
        standard_metrics=std_metrics,
        no_location_metrics=no_location_metrics,
    )
    bias_summary["best_cuisines_strict"] = per_cuisine_strict_df.head(5).to_dict(orient="records")
    bias_summary["worst_cuisines_strict"] = per_cuisine_strict_df.tail(5).iloc[::-1].to_dict(orient="records")

    with (metrics_path / "bias_and_error_analysis.json").open("w", encoding="utf-8") as fh:
        json.dump(bias_summary, fh, indent=2)

    # 5. Interpretability: grouped permutation importance + top LR n-grams.
    perm_df = compute_grouped_permutation_importance(
        fitted_pipeline=strict_pipe,
        X_test=X_strict_te,
        y_test=y_strict_te,
        baseline_macro_f1=float(strict_metrics["macro_f1"]),
        n_repeats=10,
    )
    perm_df.to_csv(metrics_path / "grouped_permutation_importance.csv", index=False)

    ngrams_df = extract_top_ngrams_per_cuisine(strict_pipe, top_n=8)
    ngrams_df.to_csv(metrics_path / "top_ngrams_per_cuisine.csv", index=False)

    # 6. Persist unified final_test_metrics.json.
    final_metrics = {
        "selected_model_family": selection_summary["selected_model_family"],
        "selected_best_params": selection_summary["selected_best_params"],
        "strict_protocol": {
            "final_model": strict_metrics,
            "dummy_majority_baseline": dummy_strict_metrics,
            "no_location_ablation": no_location_metrics,
        },
        "standard_protocol": {
            "final_model": std_metrics,
            "dummy_majority_baseline": dummy_std_metrics,
        },
        "leakage_gap": bias_summary["chain_memorisation_gap"],
    }
    with (metrics_path / "final_test_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(final_metrics, fh, indent=2)

    # 7. Generate publication figures (>= 200 DPI, colour-blind-safe).
    plot_model_comparison_and_leakage_gap(
        cv_comparison_df=cv_comparison_df,
        feature_ablation_df=feature_ablation_df,
        strict_metrics=strict_metrics,
        standard_metrics=std_metrics,
        selected_family=str(selection_summary["selected_model_family"]),
        output_path=figures_path / "fig03_model_comparison_and_leakage_gap.png",
    )
    plot_confusion_matrix(
        y_true=y_strict_te,
        y_pred=strict_preds,
        labels=ordered_labels,
        output_path=figures_path / "fig04_confusion_matrix_strict.png",
    )
    plot_per_cuisine_f1_vs_support(
        per_cuisine_df=per_cuisine_strict_df,
        macro_f1=float(strict_metrics["macro_f1"]),
        output_path=figures_path / "fig05_per_cuisine_f1_vs_support.png",
    )
    plot_bias_and_slice_analysis(
        bias_summary=bias_summary,
        output_path=figures_path / "fig06_bias_and_slice_analysis.png",
    )
    plot_interpretability_importance_and_ngrams(
        perm_df=perm_df,
        ngrams_df=ngrams_df,
        output_path=figures_path / "fig07_interpretability_importance_and_ngrams.png",
    )

    return final_metrics


if __name__ == "__main__":
    summary = run_phase5_evaluation()
    print(json.dumps(summary, indent=2))
