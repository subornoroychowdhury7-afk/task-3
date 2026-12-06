"""Tests for custom preprocessing transformers, disguised missing values, and edge cases."""

from __future__ import annotations

import io
import joblib
import numpy as np
import pandas as pd

from cuisine_clf.features import (
    CountryRelativeCostTransformer,
    LocalityFrequencyEncoder,
    RestaurantRawCleaner,
    build_feature_preprocessor,
)


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Restaurant ID": 1,
                "Restaurant Name": "Cafe Mocha",
                "Country Code": 1,
                "City": "New Delhi",
                "Address": "12 Main St",
                "Locality": "Connaught Place",
                "Locality Verbose": "Connaught Place, New Delhi",
                "Longitude": 77.21,
                "Latitude": 28.63,
                "Average Cost for two": 500,
                "Currency": "Indian Rupees(Rs.)",
                "Has Table booking": "Yes",
                "Has Online delivery": "No",
                "Is delivering now": "No",
                "Switch to order menu": "No",
                "Price range": 2,
                "Aggregate rating": 4.2,
                "Rating color": "Green",
                "Rating text": "Very Good",
                "Votes": 120,
            },
            {
                "Restaurant ID": 2,
                "Restaurant Name": "Spice Hub",
                "Country Code": 1,
                "City": "New Delhi",
                "Address": "34 Side Rd",
                "Locality": "Connaught Place",
                "Locality Verbose": "Connaught Place, New Delhi",
                "Longitude": 0.0,
                "Latitude": 0.0,
                "Average Cost for two": 0,
                "Currency": "Indian Rupees(Rs.)",
                "Has Table booking": "No",
                "Has Online delivery": "Yes",
                "Is delivering now": "No",
                "Switch to order menu": "No",
                "Price range": 1,
                "Aggregate rating": 0.0,
                "Rating color": "White",
                "Rating text": "Not rated",
                "Votes": 0,
            },
            {
                "Restaurant ID": 3,
                "Restaurant Name": "Burger Spot",
                "Country Code": 216,
                "City": "Austin",
                "Address": "50 Congress Ave",
                "Locality": "Downtown",
                "Locality Verbose": "Downtown, Austin",
                "Longitude": -97.74,
                "Latitude": 30.26,
                "Average Cost for two": 40,
                "Currency": "Dollar($)",
                "Has Table booking": "No",
                "Has Online delivery": "No",
                "Is delivering now": "No",
                "Switch to order menu": "No",
                "Price range": 2,
                "Aggregate rating": 3.8,
                "Rating color": "Yellow",
                "Rating text": "Good",
                "Votes": 45,
            },
        ]
    )


def test_raw_cleaner_converts_disguised_zeros_and_sets_flags() -> None:
    """Zero geo, zero rating, and zero cost become NaN with explicit binary flags."""
    df = _sample_df()
    cleaned = RestaurantRawCleaner().fit_transform(df)

    # Row 1 (index 1) had 0 coords, 0 rating, and 0 cost.
    assert np.isnan(cleaned.loc[1, "Latitude"])
    assert np.isnan(cleaned.loc[1, "Longitude"])
    assert cleaned.loc[1, "geo_missing"] == 1.0
    assert cleaned.loc[0, "geo_missing"] == 0.0

    assert np.isnan(cleaned.loc[1, "Aggregate rating"])
    assert cleaned.loc[1, "is_rated"] == 0.0
    assert cleaned.loc[0, "is_rated"] == 1.0

    assert np.isnan(cleaned.loc[1, "Average Cost for two"])
    assert cleaned.loc[1, "cost_missing"] == 1.0
    assert cleaned.loc[0, "cost_missing"] == 0.0

    assert cleaned.loc[0, "Has Table booking"] == 1.0
    assert cleaned.loc[1, "Has Online delivery"] == 1.0
    assert cleaned.loc[0, "Country Code"] == "1"
    # Dropped columns must not survive cleaning.
    for col in ("Restaurant ID", "Address", "Currency", "Rating text"):
        assert col not in cleaned.columns


def test_country_relative_cost_and_locality_unseen_handling() -> None:
    """Unseen country falls back to global median; unseen locality gets zero frequency."""
    train = pd.DataFrame(
        {
            "Average Cost for two": [500.0, 1000.0, 40.0],
            "Country Code": ["1", "1", "216"],
            "Locality": ["CP", "CP", "Downtown"],
        }
    )
    test = pd.DataFrame(
        {
            "Average Cost for two": [750.0, 100.0, np.nan],
            "Country Code": ["1", "999", "216"],
            "Locality": ["CP", "NeverSeenBefore", None],
        }
    )

    cost_tx = CountryRelativeCostTransformer().fit(train[["Average Cost for two", "Country Code"]])
    cost_out = cost_tx.transform(test[["Average Cost for two", "Country Code"]])
    assert np.isclose(cost_out[0, 0], np.log1p(750.0 / 750.0))
    # Country 999 is unseen -> global median of [500, 1000, 40] is 500.
    assert np.isclose(cost_out[1, 0], np.log1p(100.0 / 500.0))
    assert np.isnan(cost_out[2, 0])

    loc_tx = LocalityFrequencyEncoder().fit(train[["Locality"]])
    loc_out = loc_tx.transform(test[["Locality"]])
    assert np.isclose(loc_out[0, 0], 2.0 / 3.0)
    assert loc_out[1, 0] == 0.0
    assert loc_out[2, 0] == 0.0


def test_full_preprocessor_handles_unseen_city_nan_and_joblib_roundtrip() -> None:
    """Full pipeline handles NaNs, unseen cities/countries, zero inputs, and joblib roundtrip."""
    train_df = _sample_df()
    pre = build_feature_preprocessor(
        feature_set="full",
        include_locality=True,
        city_min_frequency=1,
        country_min_frequency=1,
        tfidf_min_df=1,
    )
    X_tr = pre.fit_transform(train_df)
    assert X_tr.shape[0] == 3

    unseen_row = pd.DataFrame(
        [
            {
                "Restaurant Name": None,
                "Country Code": 999,
                "City": "Atlantis",
                "Locality": "UnknownZone",
                "Longitude": 0.0,
                "Latitude": np.nan,
                "Average Cost for two": 0.0,
                "Has Table booking": "No",
                "Has Online delivery": None,
                "Price range": np.nan,
                "Aggregate rating": 0.0,
                "Votes": np.nan,
            }
        ]
    )

    buf = io.BytesIO()
    joblib.dump(pre, buf)
    buf.seek(0)
    reloaded = joblib.load(buf)

    X_unseen = reloaded.transform(unseen_row)
    assert X_unseen.shape == (1, X_tr.shape[1])
    arr = X_unseen.toarray() if hasattr(X_unseen, "toarray") else np.asarray(X_unseen)
    assert np.all(np.isfinite(arr))
