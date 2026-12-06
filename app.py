"""CuisineIQ — AI Restaurant Cuisine Intelligence (Streamlit Home Page)."""

from __future__ import annotations

import streamlit as st

from utils.app_helpers import (
    APP_NAME,
    APP_TAGLINE,
    CALIBRATION_DISCLAIMER,
    GEOGRAPHIC_DISCLAIMER,
    MULTICUISINE_DISCLAIMER,
    apply_custom_css,
    load_json_report,
    render_sidebar_status,
)
from utils.model_loader import get_cached_model

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_css()
model_bundle = get_cached_model()
render_sidebar_status(model_bundle)

st.markdown(
    f"""
    <div class="cuisineiq-hero">
        <h1>{APP_NAME}</h1>
        <p>{APP_TAGLINE}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not model_bundle.ok:
    st.error(
        f"Packaged model failed verification: {model_bundle.error_message}\n\n"
        "Prediction features are disabled until the verified model artifact is restored."
    )
elif model_bundle.dependency_warnings:
    st.warning(" | ".join(model_bundle.dependency_warnings))

st.markdown(
    """
    **CuisineIQ** is an end-to-end machine learning inference and diagnostics application built for
    **Cognifyz Technologies Machine Learning Internship — Task 3**. It predicts a restaurant's **primary
    (first-listed) cuisine** from public directory attributes—its name, city, relative price tier,
    rating, and booking/delivery options—without reading menu items.
    """
)

# Load verified offline benchmark figures dynamically from reports/metrics/.
try:
    final_metrics = load_json_report("final_test_metrics.json")
    audit_summary = load_json_report("audit_summary.json")
    strict_m = final_metrics["strict_protocol"]["final_model"]
    dummy_m = final_metrics["strict_protocol"]["dummy_majority_baseline"]
    n_labelled = int(audit_summary["missing_values"]["labelled_rows"])
    n_total = int(audit_summary["shape"]["rows"])
    n_classes = len(model_bundle.classes) if model_bundle.ok else 16
except Exception as exc:
    st.error(f"Unable to load offline evaluation metrics: {exc}")
    st.stop()

st.subheader("Offline Evaluation Benchmarks (Strict Unseen-Chain Test Set)")
st.caption(
    "These metrics reflect offline evaluation on 1,908 unseen-chain test restaurants—not live production monitoring."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Strict Macro-F1 (Headline)",
    f"{strict_m['macro_f1']:.4f}",
    delta=f"Floor: {dummy_m['macro_f1']:.4f}",
    help="95% bootstrap CI: [{:.4f}, {:.4f}]".format(
        strict_m["macro_f1_ci95_low"], strict_m["macro_f1_ci95_high"]
    ),
)
c2.metric(
    "Strict Accuracy",
    f"{strict_m['accuracy'] * 100:.2f}%",
    delta=f"vs {dummy_m['accuracy'] * 100:.2f}% majority floor",
)
c3.metric(
    "Strict Top-3 Accuracy",
    f"{strict_m['top_3_accuracy'] * 100:.2f}%",
    delta="Primary class in top 3",
)
c4.metric(
    "Supported Cuisine Classes",
    f"{n_classes}",
    delta=f"{n_labelled:,} / {n_total:,} labelled rows",
)

st.divider()
st.subheader("Explore CuisineIQ")

nav1, nav2, nav3 = st.columns(3)
with nav1:
    st.markdown("#### 1. Individual Prediction")
    st.write("Enter a restaurant's details to inspect top-3 primary-cuisine predictions, scores, and bias warnings.")
    st.page_link("pages/1_Individual_Prediction.py", label="Open Individual Prediction", icon="🔮", width="stretch")

with nav2:
    st.markdown("#### 2. Batch CSV Scoring")
    st.write("Upload a multi-restaurant CSV for validated batch scoring and export predictions or failure logs.")
    st.page_link("pages/2_Batch_Prediction.py", label="Open Batch Prediction", icon="📄", width="stretch")

with nav3:
    st.markdown("#### 3. Performance & Bias Audits")
    st.write("Review strict vs. random split leakage, calibration checks, confusion pairs, and geographic skew.")
    st.page_link("pages/3_Model_Performance.py", label="Open Model Performance", icon="📊", width="stretch")

st.divider()
st.subheader("Target Definition & Model Scope")
st.info(MULTICUISINE_DISCLAIMER, icon="ℹ️")
col_a, col_b = st.columns(2)
with col_a:
    st.warning(GEOGRAPHIC_DISCLAIMER, icon="🌍")
with col_b:
    st.caption(CALIBRATION_DISCLAIMER)

with st.expander("View All 16 Supported Target Classes & Dataset Summary"):
    classes_list = model_bundle.classes if model_bundle.ok else []
    if classes_list:
        st.write(", ".join(f"`{c}`" for c in classes_list))
    st.markdown(
        f"- **Dataset:** {n_total:,} total records across {audit_summary['geography_audit']['n_countries']} countries "
        f"({audit_summary['geography_audit']['india_pct_all']}% India); 9 unlabelled US rows excluded from evaluation.\n"
        f"- **Target convention:** First-listed cuisine from `Cuisines`; Top-15 strict-training cuisines retained + `Other`.\n"
        f"- **Model:** Balanced Multinomial Logistic Regression (`C=8.0`) with character n-grams `(2, 4)`, country-relative cost, and location encoding."
    )
