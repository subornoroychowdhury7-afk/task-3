"""Automated Streamlit AppTest suite verifying all CuisineIQ pages and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from utils import model_loader
from utils.input_validation import get_sample_batch_csv_bytes

ROOT = Path(__file__).resolve().parents[1]


def test_home_page_loads_with_metrics_and_no_exceptions() -> None:
    """Home page loads cleanly, displays strict offline metrics, and throws no errors."""
    st.cache_resource.clear()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    metric_labels = [m.label for m in at.metric]
    assert "Strict Macro-F1 (Headline)" in metric_labels
    assert "Strict Top-3 Accuracy" in metric_labels


def test_individual_prediction_page_valid_and_invalid_submission() -> None:
    """Individual prediction renders predictions for valid input and shows clean errors on invalid input."""
    st.cache_resource.clear()
    at = AppTest.from_file(str(ROOT / "pages/1_Individual_Prediction.py"), default_timeout=30)
    at.run()
    assert not at.exception

    # Submit default valid restaurant form.
    at.button[0].click()
    at.run()
    assert not at.exception
    assert any("Predicted Primary Cuisine" in m.label for m in at.metric)

    # Enter invalid latitude -> should display controlled validation error without exception.
    lat_widget = next(ti for ti in at.text_input if "Latitude" in ti.label)
    lat_widget.set_value("999.0")
    at.button[0].click()
    at.run()
    assert not at.exception
    assert len(at.error) >= 1


def test_batch_page_renders_and_download_button_present() -> None:
    """Batch prediction page renders upload controls and sample download cleanly."""
    st.cache_resource.clear()
    at = AppTest.from_file(str(ROOT / "pages/2_Batch_Prediction.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.get("file_uploader")) == 1
    assert len(at.get("download_button")) >= 1
    sample_bytes = get_sample_batch_csv_bytes()
    assert b"Tandoor Haveli" in sample_bytes


def test_performance_insights_and_about_pages_load_cleanly() -> None:
    """Performance, Insights, and About pages render all offline reports with zero exceptions."""
    st.cache_resource.clear()
    for page_rel in (
        "pages/3_Model_Performance.py",
        "pages/4_Model_Insights.py",
        "pages/5_About_Project.py",
    ):
        at = AppTest.from_file(str(ROOT / page_rel), default_timeout=30)
        at.run()
        assert not at.exception, f"Exception on {page_rel}: {at.exception}"


def test_missing_model_artifact_produces_controlled_error_in_ui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing model artifact displays controlled st.error messages on Home & Prediction pages."""
    st.cache_resource.clear()
    monkeypatch.setattr(model_loader, "DEFAULT_ARTIFACT_PATH", tmp_path / "missing.joblib")

    at_home = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at_home.run()
    assert not at_home.exception
    assert len(at_home.error) >= 1

    st.cache_resource.clear()
    at_pred = AppTest.from_file(str(ROOT / "pages/1_Individual_Prediction.py"), default_timeout=30)
    at_pred.run()
    assert not at_pred.exception
    assert len(at_pred.error) >= 1
    st.cache_resource.clear()
