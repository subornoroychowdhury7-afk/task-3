"""Page 4: Per-Cuisine Error Analysis, Geographic Bias & Interpretability Insights."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.app_helpers import (
    APP_NAME,
    GEOGRAPHIC_DISCLAIMER,
    apply_custom_css,
    load_all_offline_reports,
    render_sidebar_status,
)
from utils.model_loader import get_cached_model
from utils.visualization import (
    plot_bias_slices,
    plot_confusion_heatmap,
    plot_per_cuisine_metrics,
    plot_permutation_importance,
)

st.set_page_config(
    page_title=f"Model Insights & Biases | {APP_NAME}",
    page_icon="🔍",
    layout="wide",
)

apply_custom_css()
model_bundle = get_cached_model()
render_sidebar_status(model_bundle)

st.title("Model Insights, Confusion & Bias Diagnostics")
st.caption("Per-cuisine performance, confusion patterns, geographic disparities, multi-cuisine ambiguity, and feature signals.")

reports = load_all_offline_reports()
final = reports["final_metrics"]
strict_m = final["strict_protocol"]["final_model"]
bias = reports["bias_analysis"]
geo = reports["geographic_report"]
splits = reports["split_summary"]

st.subheader("1. Per-Cuisine Performance (Strict Held-Out Test Set)")
per_cuisine = reports["per_cuisine_strict"]
st.plotly_chart(
    plot_per_cuisine_metrics(per_cuisine, macro_f1=float(strict_m["macro_f1"])),
    width="stretch",
)

b_col, w_col = st.columns(2)
with b_col:
    st.markdown("#### Strongest Cuisines (Self-Describing Venue Names)")
    st.dataframe(pd.DataFrame(bias["best_cuisines_strict"]), hide_index=True, width="stretch")
with w_col:
    st.markdown("#### Weakest Cuisines (Overlapping Menus / Small Support)")
    st.dataframe(pd.DataFrame(bias["worst_cuisines_strict"]), hide_index=True, width="stretch")

st.divider()
st.subheader("2. Confusion Matrix & Most Frequently Confused Cuisines")
st.plotly_chart(plot_confusion_heatmap(reports["confusion_matrix"]), width="stretch")

st.markdown("#### Top 10 Off-Diagonal Confusion Pairs (Strict Test Set)")
st.dataframe(reports["top_confused"], hide_index=True, width="stretch")
st.markdown(
    "- `North Indian -> Chinese` (68 rows, 11.35%) and `Chinese -> North Indian` (30 rows, 17.54%) stem from multi-cuisine Indian menus.\n"
    "- `Desserts` (F1 `0.0800`) loses 37% of its test rows to `Bakery`, while `Mughlai` loses 44% to `North Indian`."
)

st.divider()
st.subheader("3. Geographic Skew, Multi-Cuisine Ambiguity & Chain Leakage")
st.warning(GEOGRAPHIC_DISCLAIMER, icon="🌍")

st.plotly_chart(plot_bias_slices(bias), width="stretch")

col_amb, col_leak = st.columns(2)
with col_amb:
    amb = bias["single_vs_multi_cuisine"]
    hit = bias["any_listed_cuisine_match_rate"]
    st.markdown("#### Multi-Cuisine Ambiguity Slice")
    st.write(
        f"- **Single-cuisine restaurants (`n={amb[0]['n_rows']}`):** Accuracy **{amb[0]['accuracy']:.4f}**, Macro-F1 **{amb[0]['macro_f1_present_classes']:.4f}**.\n"
        f"- **Multi-cuisine restaurants (`n={amb[1]['n_rows']}`):** Accuracy drops to **{amb[1]['accuracy']:.4f}** (Macro-F1 **{amb[1]['macro_f1_present_classes']:.4f}**).\n"
        f"- **Any-listed cuisine match:** **{hit['overall'] * 100:.2f}%** overall (**{hit['multi_cuisine_only'] * 100:.2f}%** on multi-cuisine venues) match at least one cuisine in the full menu string."
    )
with col_leak:
    std_s = splits["standard_split"]
    gap = bias["chain_memorisation_gap"]
    st.markdown("#### Chain-Memorisation Leakage Gap")
    st.write(
        f"- **Standard random split:** **{std_s['test_rows_sharing_chain_with_train']}/{std_s['test_rows']} ({std_s['test_pct_sharing_chain_with_train']:.2f}%)** "
        f"test rows share a chain key with training; naive name lookup gets **{std_s['chain_name_lookup_accuracy_on_leaked'] * 100:.2f}%** on those rows.\n"
        f"- **Observed metric inflation:** **+{gap['macro_f1_gap_pts']:.2f} Macro-F1 points** (`{gap['strict_macro_f1']:.4f}` strict vs `{gap['standard_macro_f1']:.4f}` standard)."
    )

with st.expander("View Country-by-Country Strict Test Geographic Report"):
    st.dataframe(reports["geo_by_country"], hide_index=True, width="stretch")

st.divider()
st.subheader("4. Interpretability: Feature Family Importance & Learned Character N-Grams")
st.plotly_chart(plot_permutation_importance(reports["perm_importance"]), width="stretch")

ngrams_df = reports["top_ngrams"]
selected_cuisine = st.selectbox(
    "Inspect Top Positive Character N-Grams Learned by Logistic Regression",
    sorted(ngrams_df["cuisine"].unique().tolist()),
    index=sorted(ngrams_df["cuisine"].unique().tolist()).index("Pizza"),
)
sub_ng = ngrams_df.loc[ngrams_df["cuisine"] == selected_cuisine].copy()
st.dataframe(sub_ng, hide_index=True, width="stretch")
st.caption(
    "Log-odds weights reflect statistical association in the strict training split rather than causal rules. "
    "Notice brand substrings (e.g., 'kfc'/'subw' for American, 'iani'/'bins' for Ice Cream) also carry signal, "
    "reinforcing why chain-grouped testing is critical."
)
