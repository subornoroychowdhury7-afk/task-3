"""Page 5: Project Documentation, Architecture, Methodology & Security."""

from __future__ import annotations

import streamlit as st

from utils.app_helpers import (
    APP_NAME,
    CALIBRATION_DISCLAIMER,
    GEOGRAPHIC_DISCLAIMER,
    LIVE_APP_URL,
    MULTICUISINE_DISCLAIMER,
    REPO_URL,
    apply_custom_css,
    load_json_report,
    render_sidebar_status,
)
from utils.model_loader import get_cached_model

st.set_page_config(
    page_title=f"About Project | {APP_NAME}",
    page_icon="📘",
    layout="wide",
)

apply_custom_css()
model_bundle = get_cached_model()
render_sidebar_status(model_bundle)

st.title("About CuisineIQ & Engineering Methodology")
st.caption("Cognifyz Technologies Machine Learning Internship — Task 3: Cuisine Classification")

audit = load_json_report("audit_summary.json")
splits = load_json_report("split_summary.json")
cal = load_json_report("calibration_analysis.json")

st.subheader("1. Project Objective & Credit")
st.markdown(
    f"""
    Built for the **Cognifyz Technologies Machine Learning Internship (Task 3: Cuisine Classification)**,
    this application predicts a restaurant's primary cuisine from directory metadata and exposes all
    evaluation benchmarks, bias audits, and packaging checks transparently.

    - **Live Streamlit App:** [{LIVE_APP_URL}]({LIVE_APP_URL})
    - **GitHub Repository:** [{REPO_URL}]({REPO_URL})
    - **Automated CI Workflow:** [Task 3 CI (`ci.yml`)]({REPO_URL}/actions/workflows/ci.yml)
    - **Inference Entrypoint:** `app.py` (calling `cuisine_clf.predict` and `utils.model_loader`)
    """
)

st.subheader("2. Dataset Profile & Cleaning")
st.markdown(
    f"""
    - **Raw Records:** `{audit['shape']['rows']:,}` restaurants x `{audit['shape']['columns']}` columns (`data/raw/Dataset.csv`, SHA-256 verified).
    - **Excluded Unlabelled Rows:** `{audit['missing_values']['unlabelled_rows']}` US restaurants with `Cuisines = NaN` are excluded from evaluation (`{audit['missing_values']['labelled_rows']:,}` labelled rows).
    - **Disguised Missingness Cleaned:** `{audit['disguised_missing_values']['zero_aggregate_rating']:,}` zero-coded `"Not rated"` ratings, `{audit['disguised_missing_values']['zero_lat_and_lon']}` zero-coordinate rows (`{audit['disguised_missing_values']['zero_lat_or_lon']}` partial/full zero coordinates), and `{audit['disguised_missing_values']['zero_cost_all']}` zero-cost rows converted to `NaN` with explicit binary indicator flags.
    - **Cross-Border Cost Normalisation:** Raw local currency strings are dropped (`Country Code 162` Philippines was mislabelled as `"Botswana Pula(P)"`, and `"Dollar($)"` spanned four countries). Costs are divided by training-only country medians and transformed via `log1p`.
    """
)

st.subheader("3. Model Architecture & Feature Engineering")
st.markdown(
    """
    - **Winner:** Balanced Multinomial Logistic Regression (`C=8.0`, `class_weight="balanced"`) inside a single picklable scikit-learn `Pipeline`.
    - **Features Kept & Engineered:** `Restaurant Name` character n-grams `(2, 4)` (`TfidfVectorizer`, `max_features=10,000`, `min_df=2`), `Country Code` & rare-grouped `City` one-hot encoding (`min_frequency=25`), `Price range`, country-relative `log1p` cost, `log1p(Votes)`, `Aggregate rating`, `Latitude`, `Longitude`, and binary flags (`geo_missing`, `is_rated`, `cost_missing`, `Has Table booking`, `Has Online delivery`).
    - **Columns Dropped:** `Restaurant ID`, `Address`, `Locality Verbose`, `Currency`, `Switch to order menu`, `Is delivering now`, `Rating color`, `Rating text` (plus `Locality` dropped after strict-CV ablation).
    """
)

st.subheader("4. Leakage Protection & Evaluation Integrity")
st.markdown(
    f"""
    - **Frozen Target Vocabulary:** Top-15 first-listed cuisines derived solely from `strict_train` (`{splits['strict_split']['train_rows']:,}` rows) plus `"Other"` = `16` classes, frozen identically across CV, strict test (`{splits['strict_split']['test_rows']:,}` rows), and standard split.
    - **Chain-Grouped Split Proxy:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` groups normalised restaurant names with trailing `" - branch"` and `"(branch)"` suffixes stripped (`{splits['strict_split']['shared_chain_groups']}` shared chain keys between strict train and test).
    - **Proxy Caveat:** Name normalisation is an approximate proxy for parent-brand identity, not a corporate ownership registry; distinct wording variants (e.g., `"Pizza Hut"` vs. `"Pizza Hut Delivery"`) stay separate to avoid merging unrelated restaurants.
    """
)

st.subheader("5. Limitations & Future Improvements")
st.warning(MULTICUISINE_DISCLAIMER)
st.warning(GEOGRAPHIC_DISCLAIMER)
st.info(CALIBRATION_DISCLAIMER)
st.markdown(
    """
    **Planned Future Enhancements:**
    1. Deploy an independent **multi-label classifier** (`OneVsRestClassifier`, already prototyped offline at `0.5686` micro-F1) alongside the primary-cuisine model.
    2. Expand non-India training coverage beyond `9.41%` of rows before any international rollout.
    3. Incorporate menu item descriptions or dish tags where venue names carry no culinary signal.
    """
)

st.subheader("6. Model Security & Integrity")
st.markdown(
    f"""
    - **Trusted Artifact Only:** The Streamlit runtime never accepts or deserializes user-uploaded `.joblib` or `.pkl` files.
    - **SHA-256 Verification:** Before calling `joblib.load`, `utils.model_loader` verifies the SHA-256 digest of `models/cuisine_classifier.joblib` against `models/model_metadata.json`.
    - **Integrity vs. Authenticity:** SHA-256 detects accidental file corruption or unexpected modification relative to committed metadata, though it is not an asymmetric cryptographic signature.
    - **Active Artifact Checksum:** `{model_bundle.actual_sha256 if model_bundle.ok else 'Unavailable'}`
    """
)

st.subheader("7. Technology Stack")
st.markdown(
    """
    - **Core ML & Inference:** Python `3.12`, `scikit-learn`, `pandas`, `numpy`, `scipy`, `joblib`
    - **Web App & Visualization:** `streamlit`, `plotly`
    - **Offline Training / QA / Deck:** `lightgbm`, `xgboost`, `matplotlib`, `seaborn`, `pytest`, `jupyter`, `python-pptx`
    """
)
