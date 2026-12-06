"""Tests for chain group normalisation, frozen target vocabularies, and leakage-safe splits."""

from __future__ import annotations

import pandas as pd
import pytest

from cuisine_clf.data import (
    DEFAULT_RAW_DATA_PATH,
    assert_no_leakage,
    build_chain_group_key,
    build_splits_and_targets,
    load_raw_dataset,
)


def test_build_chain_group_key_strips_branch_suffixes() -> None:
    """Trailing ' - branch' and '(branch)' qualifiers collapse into one chain key."""
    assert build_chain_group_key("Cafe Coffee Day - Connaught Place") == "cafe coffee day"
    assert build_chain_group_key("Cafe Coffee Day (MG Road)") == "cafe coffee day"
    assert build_chain_group_key("Subway - Sector 18 (Food Court)") == "subway"
    assert build_chain_group_key("DePalma's Italian Cafe - East Side") == "depalmas italian cafe"
    assert build_chain_group_key("Domino's   Pizza!") == "dominos pizza"
    # Hyphenated brand without surrounding spaces must stay intact.
    assert build_chain_group_key("Baskin-Robbins") == "baskinrobbins"
    assert build_chain_group_key(None) == "__unknown__"


def test_build_chain_group_key_variations_and_non_merging() -> None:
    """Verify case, spacing, branch variants, parent-brand caveats, and unrelated names."""
    import numpy as np

    # Case differences and leading/trailing spaces collapse identically.
    assert build_chain_group_key("  SUBWAY  ") == build_chain_group_key("subway")
    assert build_chain_group_key("McDonald's") == build_chain_group_key("  mcdonalds ")

    # Diverse branch dash / parentheses suffixes resolve to shared base name.
    assert build_chain_group_key("Moti Mahal Delux") == build_chain_group_key("Moti Mahal Delux - Kebab Trail")
    assert build_chain_group_key("Zaffran (Downtown)") == build_chain_group_key("Zaffran - The Bristol Hotel")
    assert build_chain_group_key("Citrus Cafe – Airport") == "citrus cafe"

    # Missing names map safely to '__unknown__'.
    assert build_chain_group_key(np.nan) == "__unknown__"
    assert build_chain_group_key("   ") == "__unknown__"
    assert build_chain_group_key("") == "__unknown__"

    # Documented proxy limitation: distinct parent-brand wording does not aggressively merge,
    # nor should unrelated names sharing a generic word collide.
    assert build_chain_group_key("Pizza Hut") != build_chain_group_key("Pizza Hut Delivery")
    assert build_chain_group_key("Cafe Mocha") != build_chain_group_key("Cafe Latte")
    assert build_chain_group_key("Spice Garden") != build_chain_group_key("Spice Route")


def test_splits_are_disjoint_and_chain_leak_free() -> None:
    """Strict split and inner CV folds share zero chain group keys and preserve all 16 classes."""
    if not DEFAULT_RAW_DATA_PATH.exists():
        pytest.skip("Raw dataset CSV not present")

    df, _ = load_raw_dataset(DEFAULT_RAW_DATA_PATH)
    bundle = build_splits_and_targets(df)

    # Re-run explicit assertions.
    assert_no_leakage(
        X=bundle.X,
        chain_groups=bundle.chain_groups,
        strict_train_idx=bundle.strict_train_idx,
        strict_test_idx=bundle.strict_test_idx,
        standard_train_idx=bundle.standard_train_idx,
        standard_test_idx=bundle.standard_test_idx,
        inner_cv_folds=bundle.inner_cv_folds,
    )

    assert len(bundle.X) == 9542
    assert len(bundle.unlabelled_df) == 9
    assert len(bundle.frozen_vocab_10) == 10
    assert len(bundle.frozen_vocab_15) == 15
    assert len(bundle.frozen_vocab_20) == 20
    assert bundle.y_16.nunique() == 16

    # Raw Restaurant Name stays untouched in X while chain key stays out of X.
    assert "Restaurant Name" in bundle.X.columns
    assert "chain_group_key" not in bundle.X.columns
    assert "Cuisines" not in bundle.X.columns

    # Strict test and every inner validation fold contain all 16 frozen classes.
    assert bundle.y_16.iloc[bundle.strict_test_idx].nunique() == 16
    y_train = bundle.y_16.iloc[bundle.strict_train_idx].reset_index(drop=True)
    for _, ival in bundle.inner_cv_folds:
        assert y_train.iloc[ival].nunique() == 16
