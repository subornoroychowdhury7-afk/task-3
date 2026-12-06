"""Tests for Streamlit batch CSV validation, limits, malformed files, and mixed rows."""

from __future__ import annotations

import pandas as pd

from utils.input_validation import (
    get_sample_batch_csv_bytes,
    validate_single_restaurant_inputs,
    validate_uploaded_csv,
)


def test_valid_sample_csv_passes_validation() -> None:
    """Canonical sample CSV validates cleanly with 0 failed rows and preserves IDs."""
    raw = get_sample_batch_csv_bytes()
    res = validate_uploaded_csv(raw, filename="sample.csv")
    assert res.ok is True
    assert res.total_rows == 3
    assert res.valid_df is not None and len(res.valid_df) == 3
    assert res.failed_df is not None and len(res.failed_df) == 0
    assert res.valid_identifiers == ["9001", "9002", "9003"]


def test_empty_malformed_wrong_ext_and_missing_columns_csv() -> None:
    """Empty files, non-CSV names, invalid extensions, missing feature columns, and 0 rows fail gracefully."""
    assert not validate_uploaded_csv(b"", filename="empty.csv").ok
    assert not validate_uploaded_csv(b"a,b\n1,2\n", filename="data.xlsx").ok
    assert not validate_uploaded_csv(b"Restaurant Name,City\n", filename="headers_only.csv").ok
    assert not validate_uploaded_csv(b"foo,bar\n1,2\n", filename="wrong_cols.csv").ok


def test_oversized_csv_rejected() -> None:
    """CSV uploads exceeding byte cap or row limit are rejected safely."""
    res_bytes = validate_uploaded_csv(b"a" * 200, filename="big.csv", max_bytes=100)
    assert not res_bytes.ok
    assert "limit" in res_bytes.fatal_error.lower()

    df_many = pd.DataFrame({"Restaurant Name": [f"Rest {i}" for i in range(15)]})
    res_rows = validate_uploaded_csv(
        df_many.to_csv(index=False).encode("utf-8"),
        filename="many.csv",
        max_rows=10,
    )
    assert not res_rows.ok
    assert "exceeding" in res_rows.fatal_error.lower()


def test_mixed_valid_and_invalid_rows_do_not_crash_batch() -> None:
    """Malformed numeric types, out-of-range coordinates, and inf rows are isolated per row."""
    csv_text = (
        "Restaurant ID,Restaurant Name,City,Country Code,Latitude,Aggregate rating,Votes\n"
        "101,Spice Curry House,New Delhi,1,28.6,4.2,120\n"
        "102,Bad Latitude Spot,New Delhi,1,999.0,4.0,50\n"
        "103,Bad Votes Spot,Mumbai,1,19.1,4.0,abc\n"
        "104,Inf Votes Spot,Pune,1,18.5,3.8,inf\n"
        "105,Valid Cafe,,216,,,\n"
    )
    res = validate_uploaded_csv(csv_text.encode("utf-8"), filename="mixed.csv")
    assert res.ok is True
    assert res.total_rows == 5
    assert res.valid_df is not None and len(res.valid_df) == 2
    assert res.failed_df is not None and len(res.failed_df) == 3
    assert res.valid_identifiers == ["101", "105"]
    assert list(res.failed_df["record_id"]) == ["102", "103", "104"]


def test_interactive_single_form_validation_rejects_bad_ranges() -> None:
    """Single-form validator rejects infinities and out-of-range fields cleanly."""
    clean, errs = validate_single_restaurant_inputs(
        restaurant_name="Good Bakery",
        country_code=1,
        city="New Delhi",
        locality="",
        longitude=None,
        latitude=None,
        average_cost_for_two="500",
        price_range=2,
        aggregate_rating="4.2",
        votes="50",
        has_table_booking="No",
        has_online_delivery="Yes",
    )
    assert not errs and clean is not None

    bad_clean, bad_errs = validate_single_restaurant_inputs(
        restaurant_name="Bad Geo",
        country_code=1,
        city="Delhi",
        locality="",
        longitude=float("inf"),
        latitude="28.6",
        average_cost_for_two="500",
        price_range=2,
        aggregate_rating="4.2",
        votes="50",
        has_table_booking="No",
        has_online_delivery="Yes",
    )
    assert bad_clean is None and bad_errs
