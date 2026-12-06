"""Page 2: Batch CSV Restaurant Cuisine Prediction."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.app_helpers import (
    APP_NAME,
    CALIBRATION_DISCLAIMER,
    GEOGRAPHIC_DISCLAIMER,
    MULTICUISINE_DISCLAIMER,
    apply_custom_css,
    render_sidebar_status,
)
from cuisine_clf.predict import InputValidationError, predict_top_k  # noqa: E402
from utils.input_validation import (
    MAX_CSV_ROWS,
    MAX_CSV_UPLOAD_BYTES,
    get_sample_batch_csv_bytes,
    validate_uploaded_csv,
)
from utils.model_loader import get_cached_model
from utils.visualization import plot_batch_cuisine_distribution

st.set_page_config(
    page_title=f"Batch Prediction | {APP_NAME}",
    page_icon="📄",
    layout="wide",
)

apply_custom_css()
model_bundle = get_cached_model()
render_sidebar_status(model_bundle)

st.title("Batch CSV Prediction")
st.caption(
    "Upload a CSV file containing multiple restaurants for validated batch scoring. "
    "Uploads are processed transiently in memory and are not stored or sent externally."
)

if not model_bundle.ok:
    st.error(
        f"Batch prediction unavailable: {model_bundle.error_message}\n\n"
        "Please restore the verified model artifact before uploading files."
    )
    st.stop()

st.info(MULTICUISINE_DISCLAIMER, icon="ℹ️")

col_info, col_dl = st.columns([2.2, 1.0])
with col_info:
    st.markdown(
        f"- **Upload limits:** Max `{MAX_CSV_UPLOAD_BYTES // (1024 * 1024)} MB`, max `{MAX_CSV_ROWS:,}` rows per CSV.\n"
        "- **Supported columns:** At least one feature column (`Restaurant Name`, `Country Code`, `City`, `Locality`, "
        "`Longitude`, `Latitude`, `Average Cost for two`, `Price range`, `Aggregate rating`, `Votes`, "
        "`Has Table booking`, `Has Online delivery`). Optional `Restaurant ID` is preserved if present."
    )
with col_dl:
    st.download_button(
        label="Download Sample Input CSV",
        data=get_sample_batch_csv_bytes(),
        file_name="cuisineiq_sample_batch.csv",
        mime="text/csv",
        width="stretch",
    )

uploaded_file = st.file_uploader("Upload Restaurant CSV", type=["csv"])

if uploaded_file is None:
    st.stop()

raw_bytes = uploaded_file.getvalue()
val_res = validate_uploaded_csv(raw_bytes=raw_bytes, filename=uploaded_file.name)

if not val_res.ok:
    st.error(f"Upload validation error: {val_res.fatal_error}")
    st.stop()

assert val_res.valid_df is not None and val_res.failed_df is not None
n_total = val_res.total_rows
n_valid = len(val_res.valid_df)
n_failed = len(val_res.failed_df)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Records", f"{n_total:,}")
k2.metric("Successful Predictions", f"{n_valid:,}")
k3.metric("Failed / Rejected Rows", f"{n_failed:,}")
k4.metric("CSV Encoding", val_res.encoding_used.upper())

if val_res.missing_optional_columns:
    st.caption(
        "Missing optional columns imputed using training defaults: "
        + ", ".join(f"`{c}`" for c in val_res.missing_optional_columns)
    )

if n_valid > 0:
    try:
        preds = predict_top_k(val_res.valid_df, model=model_bundle.model, top_k=3)
    except InputValidationError as exc:
        st.error(f"Batch validation error: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Batch scoring encountered an error: {exc}")
        st.stop()

    out_rows = []
    for row_num, rec_id, pred in zip(
        val_res.valid_row_numbers or [],
        val_res.valid_identifiers or [],
        preds,
    ):
        top_k = pred["top_k"]
        out_rows.append(
            {
                "row_number": row_num,
                "record_id": rec_id,
                "restaurant_name": pred["restaurant_name"],
                "city": pred["city"],
                "predicted_cuisine": pred["predicted_cuisine"],
                "top1_uncalibrated_score": top_k[0]["score"],
                "top2_cuisine": top_k[1]["cuisine"] if len(top_k) > 1 else "",
                "top2_uncalibrated_score": top_k[1]["score"] if len(top_k) > 1 else None,
                "top3_cuisine": top_k[2]["cuisine"] if len(top_k) > 2 else "",
                "top3_uncalibrated_score": top_k[2]["score"] if len(top_k) > 2 else None,
                "warnings": " | ".join(pred["warnings"]),
            }
        )
    preds_df = pd.DataFrame(out_rows)

    st.caption(CALIBRATION_DISCLAIMER)
    if preds_df["warnings"].str.contains("Underrepresented geography", na=False).any():
        st.warning(GEOGRAPHIC_DISCLAIMER, icon="🌍")

    st.plotly_chart(plot_batch_cuisine_distribution(preds_df), width="stretch")

    st.subheader("Successful Predictions (Top-3 Primary-Cuisine Candidates)")
    st.dataframe(preds_df, hide_index=True, width="stretch")

    st.download_button(
        label="Download Successful Predictions CSV",
        data=preds_df.to_csv(index=False).encode("utf-8"),
        file_name="cuisineiq_batch_predictions.csv",
        mime="text/csv",
        type="primary",
    )
else:
    st.warning("No valid rows remained after row-level validation.")

if n_failed > 0:
    st.divider()
    st.subheader("Validation Failures")
    st.dataframe(val_res.failed_df, hide_index=True, width="stretch")
    st.download_button(
        label="Download Validation Failures CSV",
        data=val_res.failed_df.to_csv(index=False).encode("utf-8"),
        file_name="cuisineiq_validation_failures.csv",
        mime="text/csv",
    )
