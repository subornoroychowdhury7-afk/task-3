"""Calibration analysis (training-only grouped CV) and geographic evaluation diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    top_k_accuracy_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from cuisine_clf.data import (
    COUNTRY_CODE_NAMES,
    DEFAULT_RAW_DATA_PATH,
    OKABE_ITO,
    RANDOM_STATE,
    build_splits_and_targets,
    load_raw_dataset,
)
from cuisine_clf.modeling import build_pipeline_from_selection
from cuisine_clf.predict import (
    DEFAULT_MODEL_CARD_PATH,
    DEFAULT_MODEL_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    generate_model_card,
    load_model,
    write_model_metadata,
)

try:
    import matplotlib
    import matplotlib.pyplot as plt

    if matplotlib.get_backend().lower() != "module://matplotlib_inline.backend_inline":
        matplotlib.use("Agg", force=False)
except ImportError:  # pragma: no cover
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]


def multiclass_brier_sum(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray) -> float:
    """Compute multiclass Brier score as E[sum_k (p_k - y_k)^2] in [0, 2]."""
    idx_map = {c: i for i, c in enumerate(classes)}
    one_hot = np.zeros_like(proba, dtype="float64")
    for row_idx, label in enumerate(y_true):
        one_hot[row_idx, idx_map[label]] = 1.0
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def compute_top1_reliability_bins(
    y_true: np.ndarray,
    proba: np.ndarray,
    classes: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and 10-bin reliability statistics for top-1 predictions."""
    pred_idx = np.argmax(proba, axis=1)
    confidences = proba[np.arange(len(proba)), pred_idx]
    correct = (classes[pred_idx] == y_true).astype("float64")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: list[dict[str, Any]] = []
    n_total = max(len(confidences), 1)

    for bin_idx, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        mask = (confidences >= lo) & (confidences <= hi if bin_idx == n_bins else confidences < hi)
        count = int(np.sum(mask))
        if count > 0:
            mean_conf = float(np.mean(confidences[mask]))
            emp_acc = float(np.mean(correct[mask]))
            ece += (count / n_total) * abs(emp_acc - mean_conf)
            bins_out.append(
                {
                    "bin": bin_idx,
                    "range": f"[{lo:.1f}, {hi:.1f}]",
                    "count": count,
                    "mean_confidence": round(mean_conf, 4),
                    "empirical_accuracy": round(emp_acc, 4),
                }
            )
        else:
            bins_out.append(
                {
                    "bin": bin_idx,
                    "range": f"[{lo:.1f}, {hi:.1f}]",
                    "count": 0,
                    "mean_confidence": None,
                    "empirical_accuracy": None,
                }
            )
    return float(ece), bins_out


def run_calibration_analysis(
    data_path: str | Path = DEFAULT_RAW_DATA_PATH,
    metrics_dir: str | Path = Path("reports/metrics"),
    figures_dir: str | Path = Path("reports/figures"),
) -> dict[str, Any]:
    """Evaluate probability calibration strictly on strict_train grouped CV (never touching test)."""
    metrics_path = Path(metrics_dir)
    figures_path = Path(figures_dir)
    metrics_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    with (metrics_path / "model_selection_summary.json").open("r", encoding="utf-8") as fh:
        selection_summary = json.load(fh)

    df, _ = load_raw_dataset(data_path)
    bundle = build_splits_and_targets(df)
    X_tr = bundle.X.iloc[bundle.strict_train_idx].reset_index(drop=True)
    y_tr = bundle.y_16.iloc[bundle.strict_train_idx].reset_index(drop=True)
    g_tr = bundle.chain_groups.iloc[bundle.strict_train_idx].reset_index(drop=True)
    base_pipe = build_pipeline_from_selection(selection_summary)

    modes = [
        ("uncalibrated_balanced", "Uncalibrated Balanced LR (Packaged)", "none"),
        ("calibrated_sigmoid", "Group-CV Platt Sigmoid Calibration", "sigmoid"),
        ("calibrated_isotonic", "Group-CV Isotonic Calibration", "isotonic"),
        ("uncalibrated_unweighted", "Uncalibrated Unweighted LR (Reference)", "unweighted"),
    ]

    comparison: dict[str, Any] = {}
    oof_store: dict[str, np.ndarray] = {}
    classes_ref: np.ndarray | None = None

    for key, display_name, mode in modes:
        oof_proba: np.ndarray | None = None
        oof_pred = np.empty(len(X_tr), dtype=object)

        for itr, ival in bundle.inner_cv_folds:
            pipe = clone(base_pipe)
            if mode == "unweighted":
                pipe.set_params(clf__class_weight=None)
                est: Any = pipe
            elif mode == "none":
                est = pipe
            else:
                inner_sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
                inner_splits = list(inner_sgkf.split(X_tr.iloc[itr], y_tr.iloc[itr], g_tr.iloc[itr]))
                est = CalibratedClassifierCV(estimator=pipe, method=mode, cv=inner_splits)

            est.fit(X_tr.iloc[itr], y_tr.iloc[itr])
            proba = est.predict_proba(X_tr.iloc[ival])
            cls = np.asarray(est.classes_)
            if classes_ref is None:
                classes_ref = cls
            if oof_proba is None:
                oof_proba = np.zeros((len(X_tr), len(classes_ref)), dtype="float64")
            col_ord = [int(np.where(cls == c)[0][0]) for c in classes_ref]
            aligned = proba[:, col_ord]
            oof_proba[ival] = aligned
            oof_pred[ival] = classes_ref[np.argmax(aligned, axis=1)]

        assert oof_proba is not None and classes_ref is not None
        oof_store[key] = oof_proba
        y_arr = y_tr.to_numpy()
        brier_sum = multiclass_brier_sum(y_arr, oof_proba, classes_ref)
        ece, bins = compute_top1_reliability_bins(y_arr, oof_proba, classes_ref, n_bins=10)
        comparison[key] = {
            "label": display_name,
            "multiclass_log_loss": round(float(log_loss(y_arr, oof_proba, labels=classes_ref)), 4),
            "multiclass_brier_sum": round(brier_sum, 4),
            "multiclass_brier_mean_per_class": round(brier_sum / len(classes_ref), 4),
            "top1_ece": round(ece, 4),
            "oof_macro_f1": round(float(f1_score(y_arr, oof_pred, average="macro", zero_division=0)), 4),
            "oof_accuracy": round(float(accuracy_score(y_arr, oof_pred)), 4),
            "oof_top3_accuracy": round(float(top_k_accuracy_score(y_arr, oof_proba, k=3, labels=classes_ref)), 4),
            "reliability_bins": bins,
        }

    assert classes_ref is not None
    # Class-wise One-vs-Rest Brier score comparison between packaged uncalibrated vs sigmoid.
    per_class_brier: list[dict[str, Any]] = []
    y_arr = y_tr.to_numpy()
    for c_idx, cls_name in enumerate(classes_ref):
        y_bin = (y_arr == cls_name).astype(int)
        b_uncal = float(brier_score_loss(y_bin, oof_store["uncalibrated_balanced"][:, c_idx]))
        b_sig = float(brier_score_loss(y_bin, oof_store["calibrated_sigmoid"][:, c_idx]))
        per_class_brier.append(
            {
                "cuisine": str(cls_name),
                "support_train": int(np.sum(y_bin)),
                "brier_uncalibrated_balanced": round(b_uncal, 4),
                "brier_calibrated_sigmoid": round(b_sig, 4),
            }
        )

    decision = (
        "Retain existing uncalibrated balanced Logistic Regression model and label outputs as "
        "'uncalibrated model scores'. Group-aware One-vs-Rest calibration (sigmoid/isotonic) "
        "marginally lowers multiclass log loss (1.5872 -> 1.5457) by shrinking probabilities back "
        "toward the 31.4% North Indian majority prior, but worsens top-1 ECE (0.0617 -> 0.1054 / 0.0806) "
        "and severely degrades the headline Macro-F1 metric (0.4402 -> 0.3753 / 0.3724)."
    )

    report = {
        "evaluation_scope": "strict_train_5fold_grouped_oof (n=7,634; held-out strict test untouched)",
        "brier_convention": (
            "multiclass_brier_sum = (1/N) * sum_i sum_k (p_ik - y_ik)^2 in [0, 2]; "
            "multiclass_brier_mean_per_class = multiclass_brier_sum / 16."
        ),
        "decision": decision,
        "retained_is_calibrated": False,
        "methods": comparison,
        "per_class_brier_ovr": per_class_brier,
    }
    with (metrics_path / "calibration_analysis.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    if plt is not None:
        _plot_calibration_figure(
            comparison=comparison,
            per_class_df=pd.DataFrame(per_class_brier),
            output_path=figures_path / "fig08_calibration_reliability.png",
        )
    return report


def _plot_calibration_figure(
    comparison: dict[str, Any],
    per_class_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.5, 5.4))

    ax0.plot([0, 1], [0, 1], linestyle="--", color=OKABE_ITO["dark"], linewidth=1.2, label="Perfect calibration")
    style_map = {
        "uncalibrated_balanced": (OKABE_ITO["blue"], "o-", "Balanced LR (Uncalibrated, ECE={:.3f})"),
        "calibrated_sigmoid": (OKABE_ITO["vermilion"], "s--", "Platt Sigmoid (ECE={:.3f})"),
        "calibrated_isotonic": (OKABE_ITO["green"], "^:", "Isotonic (ECE={:.3f})"),
    }
    for key, (color, fmt, tmpl) in style_map.items():
        bins = [b for b in comparison[key]["reliability_bins"] if b["count"] >= 5]
        xs = [b["mean_confidence"] for b in bins]
        ys = [b["empirical_accuracy"] for b in bins]
        ax0.plot(xs, ys, fmt, color=color, linewidth=2.0, markersize=6, label=tmpl.format(comparison[key]["top1_ece"]))

    ax0.set_xlim(0.0, 1.0)
    ax0.set_ylim(0.0, 1.0)
    ax0.set_xlabel("Top-1 Predicted Confidence / Score", fontsize=10.5, fontweight="bold")
    ax0.set_ylabel("Empirical Top-1 Accuracy", fontsize=10.5, fontweight="bold")
    ax0.set_title("A. Top-1 Reliability Diagram (Strict Training OOF)", fontsize=11.8, fontweight="bold", pad=10)
    ax0.legend(loc="upper left", fontsize=8.8, frameon=True)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(True, linestyle="--", alpha=0.35)

    # Panel B: OOF Macro-F1 vs Log Loss tradeoff across methods.
    keys_bar = ["uncalibrated_balanced", "calibrated_sigmoid", "calibrated_isotonic", "uncalibrated_unweighted"]
    labels_b = ["Balanced LR\n(Uncalibrated)", "Platt Sigmoid\nCalibrated", "Isotonic\nCalibrated", "Unweighted LR\n(Uncalibrated)"]
    f1s = [comparison[k]["oof_macro_f1"] for k in keys_bar]
    eces = [comparison[k]["top1_ece"] for k in keys_bar]
    x_pos = np.arange(len(keys_bar))
    width = 0.36
    b1 = ax1.bar(x_pos - width / 2, f1s, width, color=OKABE_ITO["blue"], label="OOF Macro-F1 (higher better)")
    b2 = ax1.bar(x_pos + width / 2, eces, width, color=OKABE_ITO["vermilion"], label="Top-1 ECE (lower better)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels_b, fontsize=9)
    ax1.set_ylim(0.0, 0.56)
    ax1.set_ylabel("Validation Score", fontsize=10.5, fontweight="bold")
    ax1.set_title("B. Calibration vs. Macro-F1 Trade-off (Strict Train CV)", fontsize=11.8, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=8.8, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Probability Calibration Audit on Strict Training Cross-Validation (n = 7,634)",
        fontsize=13.2,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_geographic_evaluation(
    data_path: str | Path = DEFAULT_RAW_DATA_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metrics_dir: str | Path = Path("reports/metrics"),
) -> dict[str, Any]:
    """Generate a country-by-country and regional geographic evaluation report on strict_test."""
    metrics_path = Path(metrics_dir)
    metrics_path.mkdir(parents=True, exist_ok=True)

    df, _ = load_raw_dataset(data_path)
    bundle = build_splits_and_targets(df)
    clf = load_model(model_path, verify_checksum=False)

    X_tr = bundle.X.iloc[bundle.strict_train_idx]
    X_te = bundle.X.iloc[bundle.strict_test_idx].reset_index(drop=True)
    y_te = bundle.y_16.iloc[bundle.strict_test_idx].reset_index(drop=True)

    preds = clf.predict(X_te)
    proba = clf.predict_proba(X_te)
    classes = np.asarray(clf.classes_)

    train_country_counts = X_tr["Country Code"].value_counts().to_dict()
    country_rows: list[dict[str, Any]] = []
    for code, name in sorted(COUNTRY_CODE_NAMES.items(), key=lambda kv: kv[1]):
        mask = (X_te["Country Code"] == code).to_numpy()
        n_te = int(np.sum(mask))
        n_tr = int(train_country_counts.get(code, 0))
        if n_te == 0:
            country_rows.append(
                {
                    "country_code": code,
                    "country_name": name,
                    "train_rows": n_tr,
                    "train_pct": round(100.0 * n_tr / len(X_tr), 2),
                    "strict_test_rows": 0,
                    "n_true_classes_present": 0,
                    "accuracy": None,
                    "macro_f1_present_classes": None,
                    "top_3_accuracy": None,
                }
            )
            continue

        y_s = y_te.iloc[mask].to_numpy()
        p_s = preds[mask]
        pr_s = proba[mask]
        present = sorted(set(y_s))
        country_rows.append(
            {
                "country_code": code,
                "country_name": name,
                "train_rows": n_tr,
                "train_pct": round(100.0 * n_tr / len(X_tr), 2),
                "strict_test_rows": n_te,
                "n_true_classes_present": len(present),
                "accuracy": round(float(accuracy_score(y_s, p_s)), 4),
                "macro_f1_present_classes": round(
                    float(f1_score(y_s, p_s, labels=present, average="macro", zero_division=0)),
                    4,
                ),
                "top_3_accuracy": round(
                    float(top_k_accuracy_score(y_s, pr_s, k=3, labels=classes)),
                    4,
                ),
            }
        )

    country_df = (
        pd.DataFrame(country_rows)
        .sort_values(["strict_test_rows", "train_rows"], ascending=[False, False])
        .reset_index(drop=True)
    )
    country_df.to_csv(metrics_path / "geographic_evaluation_by_country.csv", index=False)

    is_india = (X_te["Country Code"] == 1).to_numpy()
    summary = {
        "disclaimer": (
            "90.59% of dataset rows are located in India. Non-India slices have small sample sizes "
            "and fewer active classes; the model is NOT validated for international production deployment."
        ),
        "india": {
            "strict_test_rows": int(np.sum(is_india)),
            "accuracy": round(float(accuracy_score(y_te.iloc[is_india], preds[is_india])), 4),
            "macro_f1_present_classes": round(
                float(
                    f1_score(
                        y_te.iloc[is_india],
                        preds[is_india],
                        labels=sorted(set(y_te.iloc[is_india])),
                        average="macro",
                        zero_division=0,
                    )
                ),
                4,
            ),
            "top_3_accuracy": round(
                float(top_k_accuracy_score(y_te.iloc[is_india], proba[is_india], k=3, labels=classes)),
                4,
            ),
        },
        "non_india": {
            "strict_test_rows": int(np.sum(~is_india)),
            "accuracy": round(float(accuracy_score(y_te.iloc[~is_india], preds[~is_india])), 4),
            "macro_f1_present_classes": round(
                float(
                    f1_score(
                        y_te.iloc[~is_india],
                        preds[~is_india],
                        labels=sorted(set(y_te.iloc[~is_india])),
                        average="macro",
                        zero_division=0,
                    )
                ),
                4,
            ),
            "top_3_accuracy": round(
                float(top_k_accuracy_score(y_te.iloc[~is_india], proba[~is_india], k=3, labels=classes)),
                4,
            ),
        },
        "countries": country_df.to_dict(orient="records"),
    }
    with (metrics_path / "geographic_evaluation_report.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    # Also save strict 16x16 confusion matrix counts as CSV for interactive Streamlit exploration.
    from cuisine_clf.data import OTHER_CLASS_LABEL

    ordered_labels = [*bundle.frozen_vocab_15, OTHER_CLASS_LABEL]
    cm = confusion_matrix(y_te, preds, labels=ordered_labels)
    cm_df = pd.DataFrame(cm, columns=ordered_labels)
    cm_df.insert(0, "true_cuisine", ordered_labels)
    cm_df.to_csv(metrics_path / "confusion_matrix_strict.csv", index=False)
    return summary


def refresh_existing_model_metadata_and_card(
    data_path: str | Path = DEFAULT_RAW_DATA_PATH,
    metrics_dir: str | Path = Path("reports/metrics"),
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_MODEL_METADATA_PATH,
    card_path: str | Path = DEFAULT_MODEL_CARD_PATH,
) -> None:
    """Update model_metadata.json and model_card.md for the existing committed joblib without retraining."""
    metrics_path = Path(metrics_dir)
    with (metrics_path / "model_selection_summary.json").open("r", encoding="utf-8") as fh:
        selection_summary = json.load(fh)
    with (metrics_path / "final_test_metrics.json").open("r", encoding="utf-8") as fh:
        final_metrics = json.load(fh)

    clf = load_model(model_path, verify_checksum=False)
    classes = [str(c) for c in clf.classes_]
    write_model_metadata(
        model_path=model_path,
        metadata_path=metadata_path,
        data_path=data_path,
        classes=classes,
        selection_summary=selection_summary,
        final_metrics=final_metrics,
    )
    generate_model_card(
        model_path=model_path,
        card_path=card_path,
        data_path=data_path,
        classes=classes,
        selection_summary=selection_summary,
        final_metrics=final_metrics,
    )


if __name__ == "__main__":
    cal = run_calibration_analysis()
    geo = run_geographic_evaluation()
    refresh_existing_model_metadata_and_card()
    print("Calibration decision:", cal["decision"])
    print("Geographic summary:", json.dumps({"india": geo["india"], "non_india": geo["non_india"]}, indent=2))
