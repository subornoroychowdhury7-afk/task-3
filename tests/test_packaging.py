"""Tests for packaged joblib model reload, inference API, and metric reproduction."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score

from cuisine_clf.data import DEFAULT_RAW_DATA_PATH, build_splits_and_targets, load_raw_dataset
from cuisine_clf.predict import (
    DEFAULT_MODEL_PATH,
    HAND_MADE_EXAMPLES,
    load_model,
    predict_top_k,
)


def test_saved_model_reloads_in_fresh_process_and_reproduces_metrics() -> None:
    """Reloading models/cuisine_classifier.joblib in a fresh Python process reproduces strict test metrics."""
    if not DEFAULT_MODEL_PATH.exists() or not DEFAULT_RAW_DATA_PATH.exists():
        pytest.skip("Packaged model or dataset not present")

    with Path("reports/metrics/final_test_metrics.json").open("r", encoding="utf-8") as fh:
        expected = json.load(fh)["strict_protocol"]["final_model"]

    script = (
        "import json; "
        "from sklearn.metrics import accuracy_score, f1_score; "
        "from cuisine_clf.data import load_raw_dataset, build_splits_and_targets; "
        "from cuisine_clf.predict import load_model; "
        "df, _ = load_raw_dataset(); "
        "b = build_splits_and_targets(df); "
        "clf = load_model(); "
        "X_te = b.X.iloc[b.strict_test_idx]; "
        "y_te = b.y_16.iloc[b.strict_test_idx]; "
        "preds = clf.predict(X_te); "
        "print(json.dumps({'accuracy': round(float(accuracy_score(y_te, preds)), 4), "
        "'macro_f1': round(float(f1_score(y_te, preds, labels=list(clf.classes_), average='macro', zero_division=0)), 4)}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    reproduced = json.loads(proc.stdout.strip())
    assert reproduced["accuracy"] == expected["accuracy"]
    assert reproduced["macro_f1"] == expected["macro_f1"]


def test_predict_top_k_on_raw_handmade_and_partial_rows() -> None:
    """predict_top_k accepts raw dicts and returns 3 ordered probabilities per restaurant."""
    if not DEFAULT_MODEL_PATH.exists():
        pytest.skip("Packaged model not present")

    clf = load_model()
    preds = predict_top_k(HAND_MADE_EXAMPLES, model=clf, top_k=3)
    assert len(preds) == 5
    for item in preds:
        assert len(item["top_k"]) == 3
        probs = [entry["probability"] for entry in item["top_k"]]
        assert probs == sorted(probs, reverse=True)
        assert all(0.0 <= p <= 1.0 for p in probs)

    # Also test a minimal raw record with missing optional fields and disguised zeros.
    minimal = predict_top_k(
        {
            "Restaurant Name": "Royal Biryani House",
            "Country Code": 1,
            "City": "UnseenCity",
            "Average Cost for two": 0,
            "Aggregate rating": 0.0,
        },
        model=clf,
        top_k=3,
    )
    assert len(minimal) == 1
    assert len(minimal[0]["top_k"]) == 3
