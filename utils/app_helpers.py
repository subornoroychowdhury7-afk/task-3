"""Shared paths, metrics loading, domain metadata, and Streamlit layout helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cuisine_clf.data import COUNTRY_CODE_NAMES  # noqa: E402

METRICS_DIR = ROOT_DIR / "reports" / "metrics"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
MODELS_DIR = ROOT_DIR / "models"
REPO_URL = "https://github.com/subornoroychowdhury7-afk/task-3"
LIVE_APP_URL = "https://task003.streamlit.app/"

APP_NAME = "CuisineIQ — AI Restaurant Cuisine Intelligence"
APP_TAGLINE = "Intelligent Cuisine Prediction Powered by Machine Learning"

MULTICUISINE_DISCLAIMER = (
    "Primary-Cuisine Target Scope: This classifier predicts the single **first-listed primary cuisine** "
    "(across 15 major categories + Other). Only 35.6% of dataset restaurants list a single cuisine; "
    "Top-3 outputs represent the three most likely primary-cuisine classes, not three separate menu items served."
)

CALIBRATION_DISCLAIMER = (
    "Score Calibration Notice: Output values are **uncalibrated balanced-class Logistic Regression scores** "
    "(is_calibrated = false). Group-aware CV Platt/isotonic calibration degraded headline Macro-F1 "
    "(0.4402 -> 0.3753 / 0.3724) and top-1 ECE (0.0617 -> 0.1054 / 0.0806), so the uncalibrated balanced model was retained."
)

GEOGRAPHIC_DISCLAIMER = (
    "Geographic Scope Warning: 90.59% of training listings are located in India. Offline strict-test "
    "Macro-F1 across present classes drops from 0.4577 (India) to 0.2347 (Non-India). This system is an "
    "internship evaluation prototype and is not validated for international production deployment."
)


def get_country_options() -> list[tuple[int | None, str]]:
    """Return sorted (Country Code, display label) pairs plus an Unknown/Unlisted option."""
    india_first = [(1, "1 — India")]
    others = [
        (code, f"{code} — {name}")
        for code, name in sorted(COUNTRY_CODE_NAMES.items(), key=lambda kv: kv[1])
        if code != 1
    ]
    return [*india_first, *others, (None, "Other / Unlisted Country")]


def load_json_report(filename: str) -> dict[str, Any]:
    """Load a JSON report from reports/metrics/ cleanly."""
    path = METRICS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Required metrics artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv_report(filename: str) -> pd.DataFrame:
    """Load a CSV report from reports/metrics/ cleanly."""
    path = METRICS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Required metrics CSV missing: {path}")
    return pd.read_csv(path)


def load_all_offline_reports() -> dict[str, Any]:
    """Load offline evaluation artifacts used across the Streamlit performance and insight pages."""
    return {
        "audit_summary": load_json_report("audit_summary.json"),
        "split_summary": load_json_report("split_summary.json"),
        "model_selection": load_json_report("model_selection_summary.json"),
        "final_metrics": load_json_report("final_test_metrics.json"),
        "bias_analysis": load_json_report("bias_and_error_analysis.json"),
        "calibration_analysis": load_json_report("calibration_analysis.json"),
        "geographic_report": load_json_report("geographic_evaluation_report.json"),
        "cv_comparison": load_csv_report("cv_model_comparison.csv"),
        "cv_feature_ablation": load_csv_report("cv_feature_ablation.csv"),
        "cv_vocab_sensitivity": load_csv_report("cv_vocab_sensitivity.csv"),
        "per_cuisine_strict": load_csv_report("per_cuisine_report_strict.csv"),
        "per_cuisine_standard": load_csv_report("per_cuisine_report_standard.csv"),
        "top_confused": load_csv_report("top_confused_pairs_strict.csv"),
        "perm_importance": load_csv_report("grouped_permutation_importance.csv"),
        "top_ngrams": load_csv_report("top_ngrams_per_cuisine.csv"),
        "geo_by_country": load_csv_report("geographic_evaluation_by_country.csv"),
        "confusion_matrix": load_csv_report("confusion_matrix_strict.csv"),
    }


def apply_custom_css() -> None:
    """Apply subtle, clean enterprise styling inside Streamlit."""
    import streamlit as st

    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0072B2;
            padding: 0.85rem 1rem;
            border-radius: 0.5rem;
        }
        .cuisineiq-hero {
            background: linear-gradient(135deg, #0F2942 0%, #0072B2 100%);
            color: #FFFFFF;
            padding: 1.75rem 2rem;
            border-radius: 0.75rem;
            margin-bottom: 1.25rem;
        }
        .cuisineiq-hero h1 {
            color: #FFFFFF;
            margin: 0 0 0.4rem 0;
            font-size: 2rem;
        }
        .cuisineiq-hero p {
            color: #E2E8F0;
            margin: 0;
            font-size: 1.05rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_status(model_bundle: Any | None = None) -> None:
    """Display compact artifact verification and methodology notice in the Streamlit sidebar."""
    import streamlit as st

    with st.sidebar:
        st.markdown("### CuisineIQ")
        st.caption(APP_TAGLINE)
        st.divider()
        if model_bundle is not None and model_bundle.ok:
            st.success(
                f"Model verified (`SHA-256: {model_bundle.checksum_short}...`)",
                icon="✅",
            )
            st.caption(
                f"Classes: {len(model_bundle.classes)} | "
                "Target: First-listed cuisine | Scores: Uncalibrated"
            )
        elif model_bundle is not None:
            st.error("Model artifact unavailable", icon="🚨")
        st.divider()
        st.caption(
            "Cognifyz Technologies ML Internship — Task 3\n\n"
            f"[Live Streamlit App]({LIVE_APP_URL}) · [GitHub Repository]({REPO_URL})"
        )
