"""Page 1: Interactive Single-Restaurant Cuisine Prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from utils.app_helpers import (
    APP_NAME,
    CALIBRATION_DISCLAIMER,
    MULTICUISINE_DISCLAIMER,
    apply_custom_css,
    get_country_options,
    render_sidebar_status,
)
from cuisine_clf.predict import HAND_MADE_EXAMPLES, InputValidationError, predict_top_k  # noqa: E402
from utils.input_validation import validate_single_restaurant_inputs
from utils.model_loader import get_cached_model
from utils.visualization import plot_top_k_scores

st.set_page_config(
    page_title=f"Individual Prediction | {APP_NAME}",
    page_icon="🔮",
    layout="wide",
)

apply_custom_css()
model_bundle = get_cached_model()
render_sidebar_status(model_bundle)

st.title("Individual Restaurant Prediction")
st.caption("Predict the most likely primary (first-listed) cuisine for a single restaurant listing.")

if not model_bundle.ok:
    st.error(
        f"Prediction unavailable: {model_bundle.error_message}\n\n"
        "Please restore the verified model artifact before running inference."
    )
    st.stop()

st.info(MULTICUISINE_DISCLAIMER, icon="ℹ️")

# Optional preset loader so reviewers can test realistic examples immediately.
preset_names = ["Custom Entry", *[ex["Restaurant Name"] for ex in HAND_MADE_EXAMPLES]]
selected_preset = st.selectbox("Quick Sample Preset (optional)", preset_names, index=0)

defaults: dict[str, Any] = {
    "Restaurant Name": "Tandoor Spice Kitchen",
    "Country Code": 1,
    "City": "New Delhi",
    "Locality": "Connaught Place",
    "Longitude": "77.2197",
    "Latitude": "28.6328",
    "Average Cost for two": "900",
    "Price range": 2,
    "Aggregate rating": "4.1",
    "Votes": "140",
    "Has Table booking": "No",
    "Has Online delivery": "Yes",
}
if selected_preset != "Custom Entry":
    match = next(ex for ex in HAND_MADE_EXAMPLES if ex["Restaurant Name"] == selected_preset)
    defaults = {
        "Restaurant Name": match["Restaurant Name"],
        "Country Code": match["Country Code"],
        "City": match["City"],
        "Locality": match["Locality"],
        "Longitude": str(match["Longitude"]),
        "Latitude": str(match["Latitude"]),
        "Average Cost for two": str(match["Average Cost for two"]),
        "Price range": int(match["Price range"]),
        "Aggregate rating": str(match["Aggregate rating"]),
        "Votes": str(match["Votes"]),
        "Has Table booking": match["Has Table booking"],
        "Has Online delivery": match["Has Online delivery"],
    }

country_options = get_country_options()
country_labels = [lbl for _, lbl in country_options]
country_codes = [code for code, _ in country_options]
default_country_idx = (
    country_codes.index(defaults["Country Code"])
    if defaults["Country Code"] in country_codes
    else len(country_codes) - 1
)

price_choices = ["Not specified", "1 (Budget)", "2 (Moderate)", "3 (Upscale)", "4 (Fine Dining)"]
default_price_idx = int(defaults["Price range"]) if defaults["Price range"] in (1, 2, 3, 4) else 0

with st.form("single_restaurant_form"):
    st.subheader("Restaurant Details")
    col1, col2 = st.columns(2)

    with col1:
        restaurant_name = st.text_input(
            "Restaurant Name (leave blank to test missing-name handling)",
            value=str(defaults["Restaurant Name"]),
            max_chars=120,
        )
        country_label = st.selectbox("Country", country_labels, index=default_country_idx)
        city = st.text_input("City (optional)", value=str(defaults["City"]), max_chars=80)
        locality = st.text_input("Locality / Neighbourhood (optional)", value=str(defaults["Locality"]), max_chars=120)
        latitude_str = st.text_input(
            "Latitude (-90 to 90, optional)",
            value=str(defaults["Latitude"]),
            help="Leave blank if coordinates are unknown; 0 is treated as missing.",
        )
        longitude_str = st.text_input(
            "Longitude (-180 to 180, optional)",
            value=str(defaults["Longitude"]),
            help="Leave blank if coordinates are unknown; 0 is treated as missing.",
        )

    with col2:
        cost_str = st.text_input(
            "Average Cost for Two (local currency, optional)",
            value=str(defaults["Average Cost for two"]),
            help="Normalised relative to country median inside the pipeline; leave blank if unknown.",
        )
        price_label = st.selectbox("Price Range", price_choices, index=default_price_idx)
        rating_str = st.text_input(
            "Aggregate Rating (0.0 to 5.0, optional; 0 = Not rated)",
            value=str(defaults["Aggregate rating"]),
        )
        votes_str = st.text_input("Review Votes (>= 0, optional)", value=str(defaults["Votes"]))
        has_booking = st.selectbox(
            "Has Table Booking",
            ["Yes", "No", "Unknown"],
            index=0 if defaults["Has Table booking"] == "Yes" else 1,
        )
        has_delivery = st.selectbox(
            "Has Online Delivery",
            ["Yes", "No", "Unknown"],
            index=0 if defaults["Has Online delivery"] == "Yes" else 1,
        )

    top_k = st.slider("Number of Top Candidate Primary Cuisines (Top-K)", min_value=1, max_value=5, value=3)
    submitted = st.form_submit_button("Predict Primary Cuisine", type="primary", width="stretch")


def _extract_matching_name_clues(model: Any, raw_name: str, predicted_cuisine: str, top_n: int = 5) -> list[tuple[str, float]]:
    """Inspect active TF-IDF n-grams in the submitted name and their weights for the predicted class."""
    text = raw_name.strip()
    if not text or not hasattr(model, "named_steps"):
        return []
    try:
        preprocess = model.named_steps["features"].named_steps["preprocess"]
        clf = model.named_steps["clf"]
        tfidf = preprocess.named_transformers_["name_tfidf"]
        vec = tfidf.transform([text])
        if vec.nnz == 0:
            return []
        feature_names = preprocess.get_feature_names_out()
        tfidf_offset = int(np.where(np.char.startswith(feature_names.astype(str), "name_tfidf__"))[0][0])
        cls_idx = int(np.where(clf.classes_ == predicted_cuisine)[0][0])
        terms = tfidf.get_feature_names_out()
        clues: list[tuple[str, float]] = []
        for col_idx, val in zip(vec.indices, vec.data):
            weight = float(clf.coef_[cls_idx, tfidf_offset + int(col_idx)]) * float(val)
            if weight > 0:
                clues.append((repr(str(terms[int(col_idx)])), round(weight, 3)))
        clues.sort(key=lambda item: -item[1])
        return clues[:top_n]
    except Exception:
        return []


if submitted:
    selected_country_code = country_codes[country_labels.index(country_label)]
    price_val: int | None = None if price_label == "Not specified" else int(price_label.split()[0])

    clean_record, val_errors = validate_single_restaurant_inputs(
        restaurant_name=restaurant_name,
        country_code=selected_country_code,
        city=city,
        locality=locality,
        longitude=longitude_str.strip() or None,
        latitude=latitude_str.strip() or None,
        average_cost_for_two=cost_str.strip() or None,
        price_range=price_val,
        aggregate_rating=rating_str.strip() or None,
        votes=votes_str.strip() or None,
        has_table_booking="Unknown" if has_booking == "Unknown" else has_booking,
        has_online_delivery="Unknown" if has_delivery == "Unknown" else has_delivery,
    )

    if val_errors:
        for err in val_errors:
            st.error(err)
        st.stop()

    assert clean_record is not None
    try:
        predictions = predict_top_k(clean_record, model=model_bundle.model, top_k=top_k)
    except InputValidationError as exc:
        st.error(f"Input validation failed: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Prediction failed safely without crashing: {exc}")
        st.stop()

    res = predictions[0]
    top_items = res["top_k"]
    top1 = top_items[0]

    st.divider()
    st.subheader("Prediction Results")

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Primary Cuisine", top1["cuisine"])
    m2.metric("Top-1 Uncalibrated Model Score", f"{top1['score'] * 100:.1f}%")
    margin = top1["score"] - top_items[1]["score"] if len(top_items) > 1 else top1["score"]
    m3.metric("Top-1 vs. Top-2 Margin", f"{margin * 100:.1f} pts")

    st.caption(CALIBRATION_DISCLAIMER)

    if res["warnings"]:
        for warn_msg in res["warnings"]:
            st.warning(warn_msg, icon="⚠️")

    left_col, right_col = st.columns([1.35, 1.0])
    with left_col:
        fig = plot_top_k_scores(top_items)
        st.plotly_chart(fig, width="stretch")

    with right_col:
        st.markdown("#### Ranked Primary-Cuisine Candidates")
        rank_df = pd.DataFrame(
            [
                {
                    "Rank": item["rank"],
                    "Primary Cuisine Candidate": item["cuisine"],
                    "Uncalibrated Score": f"{item['score']:.4f} ({item['score'] * 100:.1f}%)",
                }
                for item in top_items
            ]
        )
        st.dataframe(rank_df, hide_index=True, width="stretch")

        st.markdown("#### Grounded Prediction Notes")
        clues = _extract_matching_name_clues(
            model=model_bundle.model,
            raw_name=res["restaurant_name"],
            predicted_cuisine=top1["cuisine"],
        )
        if clues:
            clue_str = ", ".join(f"{term} (+{w:.3f})" for term, w in clues)
            st.write(
                f"Positive linear name character patterns matching `{top1['cuisine']}` "
                f"(TF-IDF contribution in log-odds space): {clue_str}."
            )
        else:
            st.write(
                "No strong positive character n-grams fired for the top class; prediction leaned on "
                "country/city priors, price tier, and baseline intercepts."
            )
        st.caption(
            "Note: Linear feature contributions reflect statistical correlation in historical Zomato listings, "
            "not causal culinary rules, and do not guarantee a restaurant's actual menu."
        )
