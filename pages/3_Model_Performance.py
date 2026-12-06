"""Page 3: Offline Model Performance, Baselines, Ablations & Calibration Audit."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.app_helpers import (
    APP_NAME,
    CALIBRATION_DISCLAIMER,
    apply_custom_css,
    load_all_offline_reports,
    render_sidebar_status,
)
from utils.model_loader import get_cached_model
from utils.visualization import (
    plot_cv_model_comparison,
    plot_feature_ablation,
    plot_protocol_comparison,
    plot_reliability_diagram,
)

st.set_page_config(
    page_title=f"Model Performance | {APP_NAME}",
    page_icon="📊",
    layout="wide",
)

apply_custom_css()
model_bundle = get_cached_model()
render_sidebar_status(model_bundle)

st.title("Model Performance & Benchmark Evaluation")
st.caption(
    "All metrics shown below are loaded directly from verified offline artifacts in `reports/metrics/`."
)

reports = load_all_offline_reports()
final = reports["final_metrics"]
strict_m = final["strict_protocol"]["final_model"]
std_m = final["standard_protocol"]["final_model"]
dummy_m = final["strict_protocol"]["dummy_majority_baseline"]
no_loc_m = final["strict_protocol"]["no_location_ablation"]
gap = final["leakage_gap"]
sel = reports["model_selection"]
cal = reports["calibration_analysis"]

st.subheader("Headline Held-Out Test Metrics (Strict Unseen-Chain Protocol, n = 1,908)")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Macro-F1 (Primary)", f"{strict_m['macro_f1']:.4f}", f"CI [{strict_m['macro_f1_ci95_low']:.3f}, {strict_m['macro_f1_ci95_high']:.3f}]")
c2.metric("Accuracy", f"{strict_m['accuracy']:.4f}", f"vs {dummy_m['accuracy']:.4f} floor")
c3.metric("Balanced Accuracy", f"{strict_m['balanced_accuracy']:.4f}")
c4.metric("Weighted F1", f"{strict_m['weighted_f1']:.4f}")
c5.metric("Top-3 Accuracy", f"{strict_m['top_3_accuracy']:.4f}")

st.info(
    "**Why Macro-F1 is our primary metric:** `North Indian` accounts for 31.36% of labelled restaurants. "
    "A dummy classifier predicting `North Indian` for every venue scores **0.3139** accuracy while getting **0.0299** Macro-F1. "
    "Macro-F1 weights all 16 classes equally, preventing high-frequency classes from masking minority-class collapse. "
    f"Excluding the catch-all `Other` bucket, strict Macro-F1 rises to **{strict_m['without_other']['macro_f1']:.4f}** "
    f"(Accuracy **{strict_m['without_other']['accuracy']:.4f}**)."
)

st.subheader("Strict Protocol vs. Random Split & Majority Baseline")
protocol_df = pd.DataFrame(
    [
        {
            "Evaluation Protocol": "Strict Dummy (Majority Floor, n=1,908)",
            "Macro-F1": dummy_m["macro_f1"],
            "Macro-F1 95% CI": f"[{dummy_m['macro_f1_ci95_low']:.4f}, {dummy_m['macro_f1_ci95_high']:.4f}]",
            "Accuracy": dummy_m["accuracy"],
            "Balanced Acc": dummy_m["balanced_accuracy"],
            "Weighted F1": dummy_m["weighted_f1"],
            "Macro Precision": dummy_m["macro_precision"],
            "Macro Recall": dummy_m["macro_recall"],
            "Top-3 Acc": dummy_m["top_3_accuracy"],
        },
        {
            "Evaluation Protocol": "Strict Unseen-Chain (Headline, n=1,908)",
            "Macro-F1": strict_m["macro_f1"],
            "Macro-F1 95% CI": f"[{strict_m['macro_f1_ci95_low']:.4f}, {strict_m['macro_f1_ci95_high']:.4f}]",
            "Accuracy": strict_m["accuracy"],
            "Balanced Acc": strict_m["balanced_accuracy"],
            "Weighted F1": strict_m["weighted_f1"],
            "Macro Precision": strict_m["macro_precision"],
            "Macro Recall": strict_m["macro_recall"],
            "Top-3 Acc": strict_m["top_3_accuracy"],
        },
        {
            "Evaluation Protocol": "Strict — No Location Features (n=1,908)",
            "Macro-F1": no_loc_m["macro_f1"],
            "Macro-F1 95% CI": f"[{no_loc_m['macro_f1_ci95_low']:.4f}, {no_loc_m['macro_f1_ci95_high']:.4f}]",
            "Accuracy": no_loc_m["accuracy"],
            "Balanced Acc": no_loc_m["balanced_accuracy"],
            "Weighted F1": no_loc_m["weighted_f1"],
            "Macro Precision": no_loc_m["macro_precision"],
            "Macro Recall": no_loc_m["macro_recall"],
            "Top-3 Acc": no_loc_m["top_3_accuracy"],
        },
        {
            "Evaluation Protocol": "Standard Random 80/20 (Chain-Leaked, n=1,909)",
            "Macro-F1": std_m["macro_f1"],
            "Macro-F1 95% CI": f"[{std_m['macro_f1_ci95_low']:.4f}, {std_m['macro_f1_ci95_high']:.4f}]",
            "Accuracy": std_m["accuracy"],
            "Balanced Acc": std_m["balanced_accuracy"],
            "Weighted F1": std_m["weighted_f1"],
            "Macro Precision": std_m["macro_precision"],
            "Macro Recall": std_m["macro_recall"],
            "Top-3 Acc": std_m["top_3_accuracy"],
        },
    ]
)
st.dataframe(protocol_df, hide_index=True, width="stretch")
st.plotly_chart(plot_protocol_comparison(final), width="stretch")
st.warning(
    f"Chain-memorisation inflation (Standard Random - Strict): **+{gap['macro_f1_gap_pts']:.2f} Macro-F1 points** "
    f"and **+{gap['accuracy_gap_pts']:.2f} accuracy points**, with non-overlapping 95% confidence intervals."
)

st.divider()
st.subheader("Strict 5-Fold Grouped Cross-Validation & Model Selection (n = 7,634)")
col_left, col_right = st.columns(2)
with col_left:
    st.plotly_chart(plot_cv_model_comparison(reports["cv_comparison"]), width="stretch")
with col_right:
    st.plotly_chart(
        plot_feature_ablation(reports["cv_feature_ablation"], model_family=sel["selected_model_family"]),
        width="stretch",
    )

st.markdown("#### Tuned Candidate Summary (Strict Grouped CV)")
cand_rows = []
for fam, vals in sel["candidates"].items():
    cand_rows.append(
        {
            "Model Family": fam,
            "CV Macro-F1": f"{vals['cv_macro_f1_mean']:.4f} ± {vals['cv_macro_f1_std']:.4f}",
            "CV Accuracy": vals["cv_accuracy_mean"],
            "CV Balanced Acc": vals["cv_balanced_acc_mean"],
            "OOF Macro-F1 (Excl. Other)": vals["oof_macro_f1_without_other"],
            "Selected": "Selected (Winner & Simplest)" if fam == sel["selected_model_family"] else "Candidate",
        }
    )
st.dataframe(pd.DataFrame(cand_rows), hide_index=True, width="stretch")

st.markdown("#### Target Vocabulary Granularity Sensitivity (Strict Grouped CV)")
st.dataframe(reports["cv_vocab_sensitivity"], hide_index=True, width="stretch")

st.divider()
st.subheader("Probability Calibration Audit (Strict Training 5-Fold OOF Only)")
st.caption(CALIBRATION_DISCLAIMER)

cal_cols = st.columns([1.2, 1.0])
with cal_cols[0]:
    st.plotly_chart(plot_reliability_diagram(cal), width="stretch")
with cal_cols[1]:
    cal_rows = []
    for key in ("uncalibrated_balanced", "calibrated_sigmoid", "calibrated_isotonic", "uncalibrated_unweighted"):
        m = cal["methods"][key]
        cal_rows.append(
            {
                "Variant": m["label"],
                "OOF Macro-F1": m["oof_macro_f1"],
                "Log Loss": m["multiclass_log_loss"],
                "Brier Sum [0,2]": m["multiclass_brier_sum"],
                "Brier Mean/Class": m["multiclass_brier_mean_per_class"],
                "Top-1 ECE": m["top1_ece"],
                "Top-3 Acc": m["oof_top3_accuracy"],
            }
        )
    st.dataframe(pd.DataFrame(cal_rows), hide_index=True, width="stretch")
    st.caption(cal["brier_convention"])
