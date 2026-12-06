"""Tests for ML inference input validation, unknown categories, calibration metadata, and artifact security."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cuisine_clf.predict import (
    DEFAULT_MODEL_PATH,
    HAND_MADE_EXAMPLES,
    InputValidationError,
    ModelIntegrityError,
    load_model,
    predict_top_k,
)
from utils.model_loader import DEFAULT_METADATA_PATH, verify_and_load_model


def test_predict_top_k_valid_individual_and_batch() -> None:
    """Valid individual dict and batch list produce finite uncalibrated top-K outputs."""
    clf = load_model()
    single = predict_top_k(HAND_MADE_EXAMPLES[0], model=clf, top_k=3)
    assert len(single) == 1
    assert single[0]["score_type"] == "uncalibrated_model_score"
    assert single[0]["is_calibrated"] is False
    assert single[0]["target_scope"] == "primary_first_listed_cuisine"
    assert len(single[0]["top_k"]) == 3
    scores = [item["score"] for item in single[0]["top_k"]]
    assert all(np.isfinite(s) and 0.0 <= s <= 1.0 for s in scores)
    assert scores == sorted(scores, reverse=True)

    batch = predict_top_k(HAND_MADE_EXAMPLES, model=clf, top_k=5)
    assert len(batch) == 5
    assert all(len(res["top_k"]) == 5 for res in batch)


@pytest.mark.parametrize("bad_k", [0, -1, -5, True, False, 2.5, "3", None])
def test_predict_top_k_rejects_invalid_top_k(bad_k: object) -> None:
    """Invalid top_k values fail cleanly with InputValidationError."""
    with pytest.raises(InputValidationError, match="top_k"):
        predict_top_k(HAND_MADE_EXAMPLES[0], top_k=bad_k)  # type: ignore[arg-type]


def test_predict_top_k_empty_and_malformed_inputs() -> None:
    """Empty sequences/DataFrames return []; malformed inputs raise InputValidationError."""
    clf = load_model()
    assert predict_top_k([], model=clf) == []
    assert predict_top_k(pd.DataFrame(), model=clf) == []

    for bad_input in [None, {}, "Pizza Place", [123], {"unrelated_column": 42}]:
        with pytest.raises(InputValidationError):
            predict_top_k(bad_input, model=clf)  # type: ignore[arg-type]

    with pytest.raises(InputValidationError, match="invalid numeric value"):
        predict_top_k({"Restaurant Name": "Test", "Votes": "not_a_number"}, model=clf)

    with pytest.raises(InputValidationError, match="Latitude"):
        predict_top_k({"Restaurant Name": "Test", "Latitude": 120.0}, model=clf)

    with pytest.raises(InputValidationError, match="Aggregate rating"):
        predict_top_k({"Restaurant Name": "Test", "Aggregate rating": 6.5}, model=clf)


def test_unknown_categories_missing_fields_nan_and_infinity_handling() -> None:
    """Unseen cities/localities/countries, blank names, zeros, NaN, and +-inf do not crash inference."""
    clf = load_model()
    tricky_rows = [
        {
            "Restaurant Name": "",
            "Country Code": 9999,
            "City": "NeverSeenCity",
            "Locality": "NeverSeenLocality",
            "Longitude": 0.0,
            "Latitude": 0.0,
            "Average Cost for two": np.nan,
            "Price range": np.nan,
            "Aggregate rating": 0.0,
            "Votes": np.inf,
            "Has Table booking": None,
            "Has Online delivery": "Unknown",
        },
        {
            "Restaurant Name": None,
            "Country Code": None,
            "City": np.nan,
            "Locality": None,
            "Longitude": -np.inf,
            "Latitude": np.nan,
            "Average Cost for two": 0.0,
            "Price range": 2,
            "Aggregate rating": np.nan,
            "Votes": np.nan,
        },
    ]
    preds = predict_top_k(tricky_rows, model=clf, top_k=3)
    assert len(preds) == 2
    assert preds[0]["city"] == "NeverSeenCity"
    assert preds[1]["city"] == ""
    for res in preds:
        assert len(res["top_k"]) == 3
        assert all(np.isfinite(item["score"]) for item in res["top_k"])
        assert any("Empty restaurant name" in w for w in res["warnings"])
        assert any("Underrepresented geography" in w for w in res["warnings"])
        assert any("Non-finite numeric" in w for w in res["warnings"])


def test_model_loader_checksum_verification_and_missing_artifact(tmp_path: Path) -> None:
    """Model loader verifies SHA-256 checksum, validates 16 classes, and rejects tampered/missing files."""
    bundle = verify_and_load_model()
    assert bundle.ok is True
    assert bundle.checksum_verified is True
    assert len(bundle.classes) == 16
    assert bundle.model is not None

    # Missing model file produces controlled error bundle instead of crashing.
    missing = verify_and_load_model(
        model_path=tmp_path / "does_not_exist.joblib",
        metadata_path=DEFAULT_METADATA_PATH,
    )
    assert missing.ok is False
    assert "missing" in missing.error_message.lower()

    # Tampered model artifact fails SHA-256 verification before joblib.load.
    tampered_file = tmp_path / "cuisine_classifier.joblib"
    tampered_file.write_bytes(b"corrupted pickle payload")
    tampered_meta = tmp_path / "model_metadata.json"
    meta_data = json.loads(DEFAULT_METADATA_PATH.read_text(encoding="utf-8"))
    tampered_meta.write_text(json.dumps(meta_data), encoding="utf-8")

    tampered_bundle = verify_and_load_model(model_path=tampered_file, metadata_path=tampered_meta)
    assert tampered_bundle.ok is False
    assert "checksum mismatch" in tampered_bundle.error_message.lower()

    with pytest.raises(ModelIntegrityError, match="Checksum mismatch"):
        load_model(model_path=tampered_file, verify_checksum=True, metadata_path=tampered_meta)
