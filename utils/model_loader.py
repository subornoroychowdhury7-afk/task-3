"""Secure, checksum-verified model artifact loader with dependency checks."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from utils.app_helpers import MODELS_DIR  # ensures src/ is on sys.path
from cuisine_clf.data import compute_file_sha256
from cuisine_clf.predict import ModelIntegrityError, load_model

DEFAULT_ARTIFACT_PATH = MODELS_DIR / "cuisine_classifier.joblib"
DEFAULT_METADATA_PATH = MODELS_DIR / "model_metadata.json"


@dataclass(frozen=True)
class LoadedModelBundle:
    """Result container for safe model loading and compatibility diagnostics."""

    ok: bool
    model: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    classes: list[str] = field(default_factory=list)
    checksum_verified: bool = False
    actual_sha256: str = ""
    checksum_short: str = ""
    dependency_warnings: list[str] = field(default_factory=list)
    error_message: str = ""


def _major_minor(version_str: str) -> tuple[str, ...]:
    parts = str(version_str).split(".")
    return tuple(parts[:2])


def check_runtime_compatibility(metadata: dict[str, Any]) -> list[str]:
    """Compare active runtime library versions against build metadata versions."""
    build_versions = metadata.get("build_versions", {})
    warnings: list[str] = []
    checks = {
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "joblib": joblib.__version__,
    }
    for lib_key, active_ver in checks.items():
        expected_ver = build_versions.get(lib_key)
        if expected_ver and _major_minor(active_ver) != _major_minor(expected_ver):
            warnings.append(
                f"{lib_key} version mismatch: artifact built with {expected_ver}, runtime has {active_ver}."
            )
    return warnings


def verify_and_load_model(
    model_path: str | Path = DEFAULT_ARTIFACT_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
) -> LoadedModelBundle:
    """Verify artifact existence and SHA-256 checksum before deserializing the trusted model.

    Security notes:
    - Only loads the committed trusted repository artifact (never user uploads).
    - SHA-256 verification confirms file integrity against accidental corruption or tampering
      relative to `models/model_metadata.json`, though it is not a cryptographic signature.
    """
    art_path = Path(model_path)
    meta_path = Path(metadata_path)

    if not meta_path.exists():
        return LoadedModelBundle(
            ok=False,
            error_message=f"Model metadata file is missing: {meta_path.name}. Cannot verify artifact integrity.",
        )

    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return LoadedModelBundle(
            ok=False,
            error_message=f"Failed to parse model metadata JSON ({meta_path.name}): {exc}",
        )

    expected_sha = str(metadata.get("artifact_sha256", "")).strip()
    if not expected_sha:
        return LoadedModelBundle(
            ok=False,
            metadata=metadata,
            error_message="Model metadata is missing 'artifact_sha256'; refusing unverified deserialization.",
        )

    if not art_path.exists():
        return LoadedModelBundle(
            ok=False,
            metadata=metadata,
            error_message=(
                f"Trained model artifact missing at '{art_path.name}'. "
                "Verify models/cuisine_classifier.joblib is committed."
            ),
        )

    actual_sha = compute_file_sha256(art_path)
    dep_warnings = check_runtime_compatibility(metadata)

    try:
        clf = load_model(
            model_path=art_path,
            verify_checksum=True,
            expected_sha256=expected_sha,
            metadata_path=meta_path,
        )
    except (FileNotFoundError, ModelIntegrityError) as exc:
        return LoadedModelBundle(
            ok=False,
            metadata=metadata,
            actual_sha256=actual_sha,
            checksum_short=actual_sha[:10],
            dependency_warnings=dep_warnings,
            error_message=str(exc),
        )
    except Exception as exc:
        return LoadedModelBundle(
            ok=False,
            metadata=metadata,
            actual_sha256=actual_sha,
            checksum_short=actual_sha[:10],
            dependency_warnings=dep_warnings,
            error_message=f"Unexpected error loading packaged model: {exc}",
        )

    expected_classes = metadata.get("classes", [])
    actual_classes = [str(c) for c in getattr(clf, "classes_", [])]
    if expected_classes and actual_classes != expected_classes:
        return LoadedModelBundle(
            ok=False,
            metadata=metadata,
            actual_sha256=actual_sha,
            checksum_short=actual_sha[:10],
            error_message="Loaded model classes do not match frozen class vocabulary in metadata.",
        )

    return LoadedModelBundle(
        ok=True,
        model=clf,
        metadata=metadata,
        classes=actual_classes,
        checksum_verified=True,
        actual_sha256=actual_sha,
        checksum_short=actual_sha[:10],
        dependency_warnings=dep_warnings,
    )


def get_cached_model(
    model_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> LoadedModelBundle:
    """Load and cache the verified model artifact across Streamlit sessions."""
    import streamlit as st

    resolved_model = Path(model_path or DEFAULT_ARTIFACT_PATH).resolve()
    resolved_meta = Path(metadata_path or DEFAULT_METADATA_PATH).resolve()

    @st.cache_resource(show_spinner="Verifying and loading CuisineIQ model...")
    def _cached_loader(m_path: str, md_path: str) -> LoadedModelBundle:
        return verify_and_load_model(model_path=m_path, metadata_path=md_path)

    return _cached_loader(str(resolved_model), str(resolved_meta))
