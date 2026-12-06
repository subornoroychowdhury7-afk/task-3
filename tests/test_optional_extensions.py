"""Tests for optional Phase 9 extensions (multi-label stretch and guarded PyTorch MLP)."""

from __future__ import annotations

import sys

import pytest

from cuisine_clf.data import DEFAULT_RAW_DATA_PATH, build_splits_and_targets, load_raw_dataset
from cuisine_clf.optional_extensions import run_multilabel_stretch, run_optional_pytorch_mlp


def test_multilabel_stretch_runs_on_strict_split() -> None:
    """OneVsRest multi-label classifier produces valid bounded metrics on strict test."""
    if not DEFAULT_RAW_DATA_PATH.exists():
        pytest.skip("Raw dataset not present")
    df, _ = load_raw_dataset(DEFAULT_RAW_DATA_PATH)
    bundle = build_splits_and_targets(df)
    res = run_multilabel_stretch(bundle, top_k=20)
    assert res["n_labels"] == 20
    assert 0.0 < res["micro_f1"] < 1.0
    assert 0.0 < res["macro_f1"] < 1.0
    assert 0.0 < res["hamming_loss"] < 1.0
    assert 0.0 < res["jaccard_samples"] < 1.0


def test_pytorch_mlp_handles_missing_torch_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarded MLP returns available=False cleanly when PyTorch is unavailable."""
    if not DEFAULT_RAW_DATA_PATH.exists():
        pytest.skip("Raw dataset not present")
    monkeypatch.setitem(sys.modules, "torch", None)
    df, _ = load_raw_dataset(DEFAULT_RAW_DATA_PATH)
    bundle = build_splits_and_targets(df)
    res = run_optional_pytorch_mlp(bundle)
    assert res["available"] is False
    assert "reason" in res
