"""Custom scikit-learn transformers and preprocessing pipelines for Cuisine Classification."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DROPPED_COLUMNS: tuple[str, ...] = (
    "Restaurant ID",
    "Address",
    "Locality Verbose",
    "Currency",
    "Switch to order menu",
    "Is delivering now",
    "Rating color",
    "Rating text",
)

RAW_FEATURE_COLUMNS: tuple[str, ...] = (
    "Restaurant Name",
    "Country Code",
    "City",
    "Locality",
    "Longitude",
    "Latitude",
    "Average Cost for two",
    "Has Table booking",
    "Has Online delivery",
    "Price range",
    "Aggregate rating",
    "Votes",
)

FeatureSetMode = Literal["structured", "structured_location", "full"]


def _normalise_country_code(series: pd.Series) -> pd.Series:
    """Convert Country Code values consistently into categorical strings ('1', '216', 'Unknown')."""
    out: list[str] = []
    for val in series.tolist():
        if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
            out.append("Unknown")
            continue
        text = str(val).strip()
        if not text or text.lower() in {"nan", "none", "unknown"}:
            out.append("Unknown")
            continue
        try:
            num = float(text)
            if np.isfinite(num) and num.is_integer():
                out.append(str(int(num)))
            else:
                out.append(text)
        except ValueError:
            out.append(text)
    return pd.Series(out, index=series.index, dtype="object")


def _encode_yes_no(series: pd.Series) -> pd.Series:
    """Map 'Yes'/'No' flags (or 1/0 booleans) to float 1.0/0.0 with NaN for unexpected values."""
    mapped: list[float] = []
    for val in series.tolist():
        if val is None or pd.isna(val):
            mapped.append(np.nan)
        elif isinstance(val, (bool, np.bool_)):
            mapped.append(1.0 if val else 0.0)
        elif isinstance(val, (int, float, np.integer, np.floating)):
            if val == 1:
                mapped.append(1.0)
            elif val == 0:
                mapped.append(0.0)
            else:
                mapped.append(np.nan)
        else:
            norm = str(val).strip().lower()
            if norm in {"yes", "y", "true", "1"}:
                mapped.append(1.0)
            elif norm in {"no", "n", "false", "0"}:
                mapped.append(0.0)
            else:
                mapped.append(np.nan)
    return pd.Series(mapped, index=series.index, dtype="float64")


class RestaurantRawCleaner(BaseEstimator, TransformerMixin):
    """Stateless row-level cleaner converting disguised zeros, infinities, and out-of-range values into NaN + flags.

    - Sanitizes +-inf to NaN across all numeric columns before downstream imputation.
    - Converts Latitude == 0 or outside [-90, 90] and Longitude == 0 or outside [-180, 180] to NaN + `geo_missing`.
    - Converts Aggregate rating <= 0 or > 5 to NaN + `is_rated`.
    - Converts Average Cost for two <= 0 to NaN + `cost_missing`.
    - Converts negative Votes to NaN and applies log1p -> `log_votes`.
    - Converts Price range outside [1, 4] to NaN.
    - Normalises Country Code to string, Yes/No flags to 1/0, and drops unused/leaky columns.
    """

    def fit(self, X: pd.DataFrame, y: object = None) -> "RestaurantRawCleaner":
        return self

    @staticmethod
    def _clean_numeric(df: pd.DataFrame, col: str) -> pd.Series:
        if col not in df:
            return pd.Series(np.nan, index=df.index, dtype="float64")
        series = pd.to_numeric(df[col], errors="coerce").astype("float64")
        return series.replace([np.inf, -np.inf], np.nan)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        out = pd.DataFrame(index=df.index)

        lat = self._clean_numeric(df, "Latitude")
        lon = self._clean_numeric(df, "Longitude")
        lat = lat.mask((lat == 0) | (lat < -90.0) | (lat > 90.0), np.nan)
        lon = lon.mask((lon == 0) | (lon < -180.0) | (lon > 180.0), np.nan)
        out["Latitude"] = lat
        out["Longitude"] = lon
        out["geo_missing"] = (lat.isna() | lon.isna()).astype("float64")

        rating = self._clean_numeric(df, "Aggregate rating")
        rating = rating.mask((rating <= 0.0) | (rating > 5.0), np.nan)
        out["is_rated"] = rating.notna().astype("float64")
        out["Aggregate rating"] = rating

        cost = self._clean_numeric(df, "Average Cost for two")
        cost = cost.mask(cost <= 0.0, np.nan)
        out["cost_missing"] = cost.isna().astype("float64")
        out["Average Cost for two"] = cost

        votes = self._clean_numeric(df, "Votes")
        votes = votes.mask(votes < 0.0, np.nan)
        out["log_votes"] = np.log1p(votes)

        price = self._clean_numeric(df, "Price range")
        out["Price range"] = price.mask((price < 1.0) | (price > 4.0), np.nan)

        out["Has Table booking"] = (
            _encode_yes_no(df["Has Table booking"])
            if "Has Table booking" in df
            else pd.Series(np.nan, index=df.index, dtype="float64")
        )
        out["Has Online delivery"] = (
            _encode_yes_no(df["Has Online delivery"])
            if "Has Online delivery" in df
            else pd.Series(np.nan, index=df.index, dtype="float64")
        )

        out["Country Code"] = (
            _normalise_country_code(df["Country Code"])
            if "Country Code" in df
            else pd.Series("Unknown", index=df.index, dtype="object")
        )

        for cat_col in ("City", "Locality"):
            if cat_col in df:
                cleaned = df[cat_col].where(df[cat_col].notna(), "Unknown").astype(str).str.strip()
                out[cat_col] = cleaned.replace({"": "Unknown", "nan": "Unknown", "None": "Unknown"})
            else:
                out[cat_col] = pd.Series("Unknown", index=df.index, dtype="object")

        if "Restaurant Name" in df:
            names = df["Restaurant Name"].where(df["Restaurant Name"].notna(), "").astype(str)
            out["Restaurant Name"] = names
        else:
            out["Restaurant Name"] = pd.Series("", index=df.index, dtype="object")

        return out


class CountryRelativeCostTransformer(BaseEstimator, TransformerMixin):
    """Normalise cost by training-fold per-country median and apply log1p.

    Input columns must be ordered as [cost_col, country_col]. Because currency values
    across countries span orders of magnitude, raw cost is never comparable across borders.
    """

    def __init__(self, cost_col: str = "Average Cost for two", country_col: str = "Country Code") -> None:
        self.cost_col = cost_col
        self.country_col = country_col

    def _extract_cols(self, X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(X, pd.DataFrame):
            costs = pd.to_numeric(X[self.cost_col], errors="coerce").to_numpy(dtype="float64")
            countries = _normalise_country_code(X[self.country_col]).to_numpy()
        else:
            arr = np.asarray(X, dtype="object")
            costs = pd.to_numeric(pd.Series(arr[:, 0]), errors="coerce").to_numpy(dtype="float64")
            countries = _normalise_country_code(pd.Series(arr[:, 1])).to_numpy()
        return costs, countries

    def fit(self, X: pd.DataFrame | np.ndarray, y: object = None) -> "CountryRelativeCostTransformer":
        costs, countries = self._extract_cols(X)
        valid = np.isfinite(costs) & (costs > 0)
        self.global_median_ = float(np.median(costs[valid])) if np.any(valid) else 1.0

        tmp = pd.DataFrame({"country": countries[valid], "cost": costs[valid]})
        medians = tmp.groupby("country")["cost"].median().to_dict()
        self.country_medians_ = {
            str(k): float(v) for k, v in medians.items() if np.isfinite(v) and v > 0
        }
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        costs, countries = self._extract_cols(X)
        out = np.full((len(costs), 1), np.nan, dtype="float64")
        for idx, (cost, country) in enumerate(zip(costs, countries)):
            if np.isfinite(cost) and cost > 0:
                denom = self.country_medians_.get(str(country), self.global_median_)
                out[idx, 0] = np.log1p(max(cost / denom, 0.0))
        return out

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.array(["country_rel_log_cost"], dtype=object)


class LocalityFrequencyEncoder(BaseEstimator, TransformerMixin):
    """Train-fitted relative frequency encoder for high-cardinality Locality values."""

    def __init__(self) -> None:
        pass

    @staticmethod
    def _extract_strings(X: pd.DataFrame | pd.Series | np.ndarray) -> pd.Series:
        if isinstance(X, pd.DataFrame):
            s = X.iloc[:, 0]
        elif isinstance(X, pd.Series):
            s = X
        else:
            arr = np.asarray(X)
            s = pd.Series(arr.ravel())
        cleaned = s.fillna("Unknown").astype(str).str.strip()
        return cleaned.replace("", "Unknown")

    def fit(self, X: pd.DataFrame | pd.Series | np.ndarray, y: object = None) -> "LocalityFrequencyEncoder":
        values = self._extract_strings(X)
        n_total = max(len(values), 1)
        counts = values.value_counts()
        self.freq_map_ = {str(k): float(v) / n_total for k, v in counts.items()}
        return self

    def transform(self, X: pd.DataFrame | pd.Series | np.ndarray) -> np.ndarray:
        values = self._extract_strings(X)
        encoded = values.map(lambda k: self.freq_map_.get(str(k), 0.0)).to_numpy(dtype="float64")
        return encoded.reshape(-1, 1)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.array(["locality_freq"], dtype=object)


def build_feature_preprocessor(
    feature_set: FeatureSetMode = "full",
    include_locality: bool = True,
    scale_numeric: bool = True,
    city_min_frequency: int = 15,
    country_min_frequency: int = 10,
    tfidf_analyzer: Literal["char", "char_wb"] = "char_wb",
    tfidf_ngram_range: tuple[int, int] = (2, 4),
    tfidf_min_df: int = 3,
    tfidf_max_features: int = 8000,
) -> Pipeline:
    """Assemble the complete train-only preprocessing Pipeline for a given feature ablation.

    Args:
        feature_set: 'structured', 'structured_location', or 'full' (adds Restaurant Name TF-IDF).
        include_locality: Whether to include LocalityFrequencyEncoder in location features.
        scale_numeric: Whether to standardise numeric features (useful for linear/neural models).
    """
    if feature_set not in {"structured", "structured_location", "full"}:
        raise ValueError(f"Unsupported feature_set={feature_set!r}")

    def _num_pipe() -> Pipeline:
        steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            steps.append(("scaler", StandardScaler()))
        return Pipeline(steps)

    cost_steps: list[tuple[str, object]] = [
        ("rel_cost", CountryRelativeCostTransformer()),
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        cost_steps.append(("scaler", StandardScaler()))

    flag_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))])

    transformers: list[tuple[str, object, object]] = [
        ("num_core", _num_pipe(), ["Price range", "log_votes", "Aggregate rating"]),
        ("country_rel_cost", Pipeline(cost_steps), ["Average Cost for two", "Country Code"]),
        (
            "binary_flags",
            flag_pipe,
            ["Has Table booking", "Has Online delivery", "is_rated", "cost_missing"],
        ),
    ]

    if feature_set in {"structured_location", "full"}:
        transformers.extend(
            [
                ("geo_coords", _num_pipe(), ["Latitude", "Longitude"]),
                ("geo_flag", flag_pipe, ["geo_missing"]),
                (
                    "country_ohe",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=country_min_frequency,
                        dtype=np.float64,
                    ),
                    ["Country Code"],
                ),
                (
                    "city_ohe",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        min_frequency=city_min_frequency,
                        dtype=np.float64,
                    ),
                    ["City"],
                ),
            ]
        )
        if include_locality:
            loc_steps: list[tuple[str, object]] = [("freq", LocalityFrequencyEncoder())]
            if scale_numeric:
                loc_steps.append(("scaler", StandardScaler()))
            transformers.append(("locality_freq", Pipeline(loc_steps), ["Locality"]))

    if feature_set == "full":
        transformers.append(
            (
                "name_tfidf",
                TfidfVectorizer(
                    analyzer=tfidf_analyzer,
                    ngram_range=tfidf_ngram_range,
                    min_df=tfidf_min_df,
                    max_features=tfidf_max_features,
                    sublinear_tf=True,
                    lowercase=True,
                ),
                "Restaurant Name",
            )
        )

    column_tx = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.3)
    return Pipeline([("cleaner", RestaurantRawCleaner()), ("preprocess", column_tx)])
