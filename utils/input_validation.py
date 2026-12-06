"""Input validation for individual Streamlit form submissions and batch CSV uploads."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from utils.app_helpers import ROOT_DIR  # ensures src/ is on sys.path
from cuisine_clf.features import RAW_FEATURE_COLUMNS
from cuisine_clf.predict import (
    InputValidationError,
    validate_and_prepare_records,
)

MAX_CSV_UPLOAD_BYTES = 2 * 1024 * 1024  # 2 MB limit for Streamlit Cloud safety
MAX_CSV_ROWS = 2000


@dataclass(frozen=True)
class BatchValidationResult:
    """Structured result from validating an uploaded restaurant CSV file."""

    ok: bool
    fatal_error: str = ""
    encoding_used: str = ""
    total_rows: int = 0
    valid_df: pd.DataFrame | None = None
    valid_row_numbers: list[int] | None = None
    valid_identifiers: list[str] | None = None
    failed_df: pd.DataFrame | None = None
    missing_optional_columns: list[str] | None = None


def validate_single_restaurant_inputs(
    restaurant_name: str,
    country_code: int | str | None,
    city: str,
    locality: str,
    longitude: float | str | None,
    latitude: float | str | None,
    average_cost_for_two: float | str | None,
    price_range: int | str | None,
    aggregate_rating: float | str | None,
    votes: int | float | str | None,
    has_table_booking: str,
    has_online_delivery: str,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate interactive form values through the canonical inference validator.

    Returns:
        (validated_record_dict, error_messages)
    """
    errors: list[str] = []
    record: dict[str, Any] = {
        "Restaurant Name": restaurant_name if restaurant_name is not None else "",
        "Country Code": country_code,
        "City": city.strip() if isinstance(city, str) and city.strip() else None,
        "Locality": locality.strip() if isinstance(locality, str) and locality.strip() else None,
        "Longitude": longitude,
        "Latitude": latitude,
        "Average Cost for two": average_cost_for_two,
        "Price range": price_range,
        "Aggregate rating": aggregate_rating,
        "Votes": votes,
        "Has Table booking": has_table_booking,
        "Has Online delivery": has_online_delivery,
    }

    # Check non-finite floats explicitly in interactive UI rather than silently coercing.
    for col in ("Latitude", "Longitude", "Average Cost for two", "Price range", "Aggregate rating", "Votes"):
        val = record[col]
        if isinstance(val, (float, int, np.floating, np.integer)) and not np.isfinite(float(val)):
            errors.append(f"'{col}' must be a finite number (or left blank).")

    if errors:
        return None, errors

    try:
        validated_df, _ = validate_and_prepare_records(record)
    except InputValidationError as exc:
        return None, [str(exc)]

    clean_row = validated_df.iloc[0].to_dict()
    return clean_row, []


def _decode_csv_bytes(raw_bytes: bytes) -> tuple[pd.DataFrame, str]:
    last_err: Exception | None = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
            return df, enc
        except UnicodeDecodeError as err:
            last_err = err
        except pd.errors.EmptyDataError as err:
            raise InputValidationError("Uploaded CSV file contains no data or headers.") from err
        except pd.errors.ParserError as err:
            raise InputValidationError(f"Malformed CSV format: {err}") from err
    raise InputValidationError(f"Unable to decode CSV using utf-8 or latin-1: {last_err}")


def validate_uploaded_csv(
    raw_bytes: bytes,
    filename: str = "upload.csv",
    max_bytes: int = MAX_CSV_UPLOAD_BYTES,
    max_rows: int = MAX_CSV_ROWS,
) -> BatchValidationResult:
    """Validate an uploaded CSV safely row-by-row without altering the original file."""
    if not filename.lower().endswith(".csv"):
        return BatchValidationResult(ok=False, fatal_error="Please upload a '.csv' file.")

    if not raw_bytes:
        return BatchValidationResult(ok=False, fatal_error="Uploaded file is empty (0 bytes).")

    if len(raw_bytes) > max_bytes:
        mb_limit = max_bytes / (1024 * 1024)
        return BatchValidationResult(
            ok=False,
            fatal_error=f"File size ({len(raw_bytes) / (1024 * 1024):.2f} MB) exceeds the {mb_limit:.1f} MB upload limit.",
        )

    try:
        df_raw, encoding_used = _decode_csv_bytes(raw_bytes)
    except InputValidationError as exc:
        return BatchValidationResult(ok=False, fatal_error=str(exc))

    if df_raw.empty:
        return BatchValidationResult(
            ok=False,
            fatal_error="CSV has headers but 0 restaurant rows.",
            encoding_used=encoding_used,
        )

    if len(df_raw) > max_rows:
        return BatchValidationResult(
            ok=False,
            fatal_error=f"CSV contains {len(df_raw):,} rows, exceeding the batch limit of {max_rows:,} rows.",
            encoding_used=encoding_used,
        )

    # Check schema compatibility: at least one core feature column must exist.
    recognized = [c for c in RAW_FEATURE_COLUMNS if c in df_raw.columns]
    if not recognized:
        return BatchValidationResult(
            ok=False,
            fatal_error=(
                "CSV does not contain any recognised restaurant columns. Expected one or more of: "
                + ", ".join(RAW_FEATURE_COLUMNS)
            ),
            encoding_used=encoding_used,
        )

    missing_optional = [c for c in RAW_FEATURE_COLUMNS if c not in df_raw.columns]

    valid_rows: list[pd.Series] = []
    valid_row_nums: list[int] = []
    valid_ids: list[str] = []
    failed_records: list[dict[str, Any]] = []

    has_id_col = "Restaurant ID" in df_raw.columns
    for idx in range(len(df_raw)):
        row_num = idx + 1
        row_df = df_raw.iloc[[idx]]
        rec_id = str(df_raw.iloc[idx]["Restaurant ID"]) if has_id_col else str(row_num)
        raw_name = df_raw.iloc[idx].get("Restaurant Name", "")
        name_display = "" if pd.isna(raw_name) else str(raw_name)

        # Explicitly reject non-finite (+/-inf, string 'inf') entries per row in strict batch validation.
        row_inf_cols = []
        for num_col in ("Latitude", "Longitude", "Average Cost for two", "Price range", "Aggregate rating", "Votes"):
            if num_col in row_df.columns:
                val = row_df[num_col].iloc[0]
                if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
                    continue
                try:
                    if not np.isfinite(float(val)):
                        row_inf_cols.append(num_col)
                except (TypeError, ValueError):
                    pass

        if row_inf_cols:
            failed_records.append(
                {
                    "row_number": row_num,
                    "record_id": rec_id,
                    "restaurant_name": name_display,
                    "error": f"Non-finite numeric value (+/-inf) in: {', '.join(row_inf_cols)}",
                }
            )
            continue

        try:
            validated_one, _ = validate_and_prepare_records(row_df)
            valid_rows.append(validated_one.iloc[0])
            valid_row_numbers_append = row_num
            valid_row_nums.append(valid_row_numbers_append)
            valid_ids.append(rec_id)
        except InputValidationError as exc:
            failed_records.append(
                {
                    "row_number": row_num,
                    "record_id": rec_id,
                    "restaurant_name": name_display,
                    "error": str(exc),
                }
            )

    valid_df = pd.DataFrame(valid_rows).reset_index(drop=True) if valid_rows else pd.DataFrame(columns=list(RAW_FEATURE_COLUMNS))
    failed_df = (
        pd.DataFrame(failed_records)
        if failed_records
        else pd.DataFrame(columns=["row_number", "record_id", "restaurant_name", "error"])
    )

    return BatchValidationResult(
        ok=True,
        encoding_used=encoding_used,
        total_rows=len(df_raw),
        valid_df=valid_df,
        valid_row_numbers=valid_row_nums,
        valid_identifiers=valid_ids,
        failed_df=failed_df,
        missing_optional_columns=missing_optional,
    )


def get_sample_batch_csv_bytes() -> bytes:
    """Generate a clean sample CSV matching the raw dataset schema for user testing."""
    sample_df = pd.DataFrame(
        [
            {
                "Restaurant ID": 9001,
                "Restaurant Name": "Tandoor Haveli",
                "Country Code": 1,
                "City": "New Delhi",
                "Locality": "Connaught Place",
                "Longitude": 77.2197,
                "Latitude": 28.6328,
                "Average Cost for two": 1200,
                "Has Table booking": "Yes",
                "Has Online delivery": "Yes",
                "Price range": 3,
                "Aggregate rating": 4.3,
                "Votes": 410,
            },
            {
                "Restaurant ID": 9002,
                "Restaurant Name": "Golden Dragon Wok",
                "Country Code": 1,
                "City": "Bangalore",
                "Locality": "Indiranagar",
                "Longitude": 77.6408,
                "Latitude": 12.9784,
                "Average Cost for two": 800,
                "Has Table booking": "No",
                "Has Online delivery": "Yes",
                "Price range": 2,
                "Aggregate rating": 4.0,
                "Votes": 185,
            },
            {
                "Restaurant ID": 9003,
                "Restaurant Name": "Sugar & Crumb Bakery",
                "Country Code": 1,
                "City": "Gurgaon",
                "Locality": "DLF Phase 4",
                "Longitude": 77.0816,
                "Latitude": 28.4673,
                "Average Cost for two": 450,
                "Has Table booking": "No",
                "Has Online delivery": "Yes",
                "Price range": 1,
                "Aggregate rating": 4.1,
                "Votes": 95,
            },
        ]
    )
    return sample_df.to_csv(index=False).encode("utf-8")
