"""Data loading, raw dataset auditing, and EDA figure helpers for Cuisine Classification."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

try:
    import matplotlib
    import matplotlib.pyplot as plt

    # Use non-interactive backend when invoked from scripts or headless runners.
    if matplotlib.get_backend().lower() != "module://matplotlib_inline.backend_inline":
        matplotlib.use("Agg", force=False)
except ImportError:  # pragma: no cover - plotting only needed for EDA figures
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]

RANDOM_STATE = 42
DEFAULT_RAW_DATA_PATH = Path("data/raw/Dataset.csv")

# Verified mapping from Country Code to country name based on the cities in Dataset.csv.
COUNTRY_CODE_NAMES: dict[int, str] = {
    1: "India",
    14: "Australia",
    30: "Brazil",
    37: "Canada",
    94: "Indonesia",
    148: "New Zealand",
    162: "Philippines",
    166: "Qatar",
    184: "Singapore",
    189: "South Africa",
    191: "Sri Lanka",
    208: "Turkey",
    214: "UAE",
    215: "United Kingdom",
    216: "United States",
}

# Okabe-Ito colour-blind-safe palette.
OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "slate": "#5C6670",
    "dark": "#1F2933",
}


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file for reproducible data fingerprinting."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_dataset(path: str | Path = DEFAULT_RAW_DATA_PATH) -> tuple[pd.DataFrame, str]:
    """Load the raw CSV trying UTF-8 first and falling back to Latin-1 if decoding fails.

    Returns both the DataFrame and the encoding that succeeded so the audit can log it.
    """
    csv_path = Path(path)
    last_err: Exception | None = None
    for encoding in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(csv_path, encoding=encoding)
            return df, encoding
        except UnicodeDecodeError as err:
            last_err = err
    raise RuntimeError(f"Unable to decode {csv_path} with utf-8 or latin-1") from last_err


def extract_first_cuisine(cuisines_series: pd.Series) -> pd.Series:
    """Return the first-listed cuisine from a comma-separated Cuisines column."""
    return cuisines_series.dropna().astype(str).str.split(",").str[0].str.strip()


def split_all_cuisines(cuisines_series: pd.Series) -> pd.Series:
    """Return a Series of individual trimmed cuisine strings across all rows."""
    exploded = (
        cuisines_series.dropna()
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
    )
    return exploded[exploded != ""]


def audit_dataset(
    df: pd.DataFrame,
    source_path: str | Path | None = None,
    encoding_used: str = "utf-8",
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Verify data shape, missingness, target skew, geographic bias, anomalies, and chains.

    Returns:
        audit_summary: Nested dictionary of verified dataset statistics.
        first_cuisine_df: Frequency table of all first-listed cuisines.
        country_df: Frequency and currency summary per Country Code.
    """
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = int(df["Restaurant ID"].duplicated().sum())

    missing_counts = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}
    unlabelled_mask = df["Cuisines"].isna()
    unlabelled_df = df.loc[unlabelled_mask].copy()
    unlabelled_countries = {
        COUNTRY_CODE_NAMES.get(int(code), str(code)): int(cnt)
        for code, cnt in unlabelled_df["Country Code"].value_counts().items()
    }

    labelled_df = df.loc[~unlabelled_mask].copy()
    n_labelled = int(len(labelled_df))

    # Multi-valued cuisine complexity on labelled rows.
    raw_cuisines = labelled_df["Cuisines"].astype(str).str.strip()
    raw_string_counts = raw_cuisines.value_counts()
    n_distinct_cuisine_strings = int(raw_string_counts.shape[0])
    n_single_occurrence_strings = int((raw_string_counts == 1).sum())

    all_individual = split_all_cuisines(labelled_df["Cuisines"])
    n_unique_individual_cuisines = int(all_individual.nunique())
    cuisine_item_counts = raw_cuisines.str.split(",").str.len()
    n_single_cuisine_rows = int((cuisine_item_counts == 1).sum())
    pct_single_cuisine_rows = round(100.0 * n_single_cuisine_rows / n_labelled, 2)

    # First-listed cuisine distribution on labelled rows.
    first_cuisines = extract_first_cuisine(labelled_df["Cuisines"])
    first_counts = first_cuisines.value_counts()
    first_cuisine_df = pd.DataFrame(
        {
            "cuisine": first_counts.index,
            "count": first_counts.values.astype(int),
            "pct_labelled": (100.0 * first_counts.values / n_labelled).round(4),
        }
    )
    first_cuisine_df["cum_pct_labelled"] = first_cuisine_df["pct_labelled"].cumsum().round(4)

    # India share per first-listed cuisine (calculated for top 20).
    labelled_tmp = labelled_df.assign(_first_cuisine=first_cuisines)
    india_shares = (
        labelled_tmp.groupby("_first_cuisine")["Country Code"]
        .apply(lambda s: round(100.0 * (s == 1).mean(), 2))
        .to_dict()
    )
    first_cuisine_df["india_pct"] = first_cuisine_df["cuisine"].map(india_shares)

    top_10_cov = round(float(first_counts.iloc[:10].sum() / n_labelled * 100.0), 2)
    top_15_cov = round(float(first_counts.iloc[:15].sum() / n_labelled * 100.0), 2)
    top_20_cov = round(float(first_counts.iloc[:20].sum() / n_labelled * 100.0), 2)
    top_15_india_ge_97 = [
        str(row["cuisine"])
        for _, row in first_cuisine_df.iloc[:15].iterrows()
        if float(row["india_pct"]) >= 97.0
    ]

    # Country and currency audit across all 9,551 rows.
    country_rows: list[dict[str, Any]] = []
    for code, grp in df.groupby("Country Code"):
        code_int = int(code)
        positive_costs = grp.loc[grp["Average Cost for two"] > 0, "Average Cost for two"]
        country_rows.append(
            {
                "country_code": code_int,
                "country_name": COUNTRY_CODE_NAMES.get(code_int, f"Code {code_int}"),
                "count_all": int(len(grp)),
                "pct_all": round(100.0 * len(grp) / n_rows, 2),
                "count_labelled": int(grp["Cuisines"].notna().sum()),
                "currencies": "|".join(sorted(grp["Currency"].dropna().astype(str).unique())),
                "median_positive_cost": (
                    float(positive_costs.median()) if len(positive_costs) > 0 else np.nan
                ),
            }
        )
    country_df = (
        pd.DataFrame(country_rows)
        .sort_values("count_all", ascending=False)
        .reset_index(drop=True)
    )

    dollar_countries = sorted(
        country_df.loc[country_df["currencies"].str.contains(r"Dollar\(\$\)", regex=True), "country_name"]
        .tolist()
    )
    makati_currency = (
        df.loc[df["Country Code"] == 162, "Currency"].value_counts().to_dict()
    )
    corrupted_pound_values = [
        val for val in df["Currency"].dropna().unique() if "Pounds" in str(val)
    ]

    # Disguised missingness audit.
    zero_lat_and_lon = int(((df["Latitude"] == 0) & (df["Longitude"] == 0)).sum())
    zero_lat_or_lon = int(((df["Latitude"] == 0) | (df["Longitude"] == 0)).sum())
    zero_rating_all = int((df["Aggregate rating"] == 0).sum())
    zero_rating_matches_not_rated = bool(
        ((df["Aggregate rating"] == 0) == (df["Rating text"] == "Not rated")).all()
    )
    zero_cost_all = int((df["Average Cost for two"] == 0).sum())
    zero_cost_labelled = int((labelled_df["Average Cost for two"] == 0).sum())

    # Redundant / low-signal columns audit.
    rating_map_groups = (
        df.groupby(["Rating color", "Rating text"])["Aggregate rating"]
        .agg(["count", "min", "max"])
        .reset_index()
    )
    rating_bands = [
        {
            "rating_color": str(r["Rating color"]),
            "rating_text": str(r["Rating text"]),
            "count": int(r["count"]),
            "min_rating": float(r["min"]),
            "max_rating": float(r["max"]),
        }
        for _, r in rating_map_groups.iterrows()
    ]
    switch_order_counts = {
        str(k): int(v) for k, v in df["Switch to order menu"].value_counts().items()
    }
    delivering_now_counts = {
        str(k): int(v) for k, v in df["Is delivering now"].value_counts().items()
    }
    locality_verbose_contains_locality = int(
        sum(
            str(loc) in str(verb)
            for loc, verb in zip(df["Locality"], df["Locality Verbose"])
        )
    )

    # Chain repetition on exact Restaurant Name (all rows and labelled rows).
    name_counts_all = df["Restaurant Name"].value_counts()
    repeated_names_all = name_counts_all[name_counts_all > 1]
    rows_in_repeated_names_all = int(repeated_names_all.sum())

    name_counts_labelled = labelled_df["Restaurant Name"].value_counts()
    repeated_names_labelled = name_counts_labelled[name_counts_labelled > 1]
    rows_in_repeated_names_labelled = int(repeated_names_labelled.sum())

    india_rows_all = int((df["Country Code"] == 1).sum())
    india_rows_labelled = int((labelled_df["Country Code"] == 1).sum())

    summary: dict[str, Any] = {
        "source_path": str(source_path) if source_path is not None else None,
        "source_sha256": compute_file_sha256(source_path) if source_path is not None else None,
        "encoding_used": encoding_used,
        "shape": {"rows": n_rows, "columns": n_cols},
        "duplicates": {
            "duplicate_rows": duplicate_rows,
            "duplicate_restaurant_ids": duplicate_ids,
        },
        "missing_values": {
            "columns_with_nan": missing_counts,
            "unlabelled_rows": int(len(unlabelled_df)),
            "unlabelled_countries": unlabelled_countries,
            "labelled_rows": n_labelled,
        },
        "cuisines_audit": {
            "distinct_raw_strings": n_distinct_cuisine_strings,
            "single_occurrence_raw_strings": n_single_occurrence_strings,
            "unique_individual_cuisines": n_unique_individual_cuisines,
            "single_cuisine_restaurants": n_single_cuisine_rows,
            "single_cuisine_pct": pct_single_cuisine_rows,
            "distinct_first_cuisines": int(first_counts.shape[0]),
            "first_cuisines_with_lt_5_rows": int((first_counts < 5).sum()),
            "majority_first_cuisine": str(first_counts.index[0]),
            "majority_first_cuisine_count": int(first_counts.iloc[0]),
            "majority_first_cuisine_pct": round(100.0 * int(first_counts.iloc[0]) / n_labelled, 2),
            "majority_baseline_accuracy": round(float(first_counts.iloc[0]) / n_labelled, 4),
            "top_10_coverage_pct": top_10_cov,
            "top_15_coverage_pct": top_15_cov,
            "top_15_smallest_count": int(first_counts.iloc[14]),
            "top_15_smallest_name": str(first_counts.index[14]),
            "top_20_coverage_pct": top_20_cov,
            "top_15_with_ge_97pct_india": top_15_india_ge_97,
            "american_india_pct": float(india_shares.get("American", np.nan)),
        },
        "geography_audit": {
            "n_countries": int(df["Country Code"].nunique()),
            "india_rows_all": india_rows_all,
            "india_pct_all": round(100.0 * india_rows_all / n_rows, 2),
            "india_rows_labelled": india_rows_labelled,
            "india_pct_labelled": round(100.0 * india_rows_labelled / n_labelled, 2),
            "n_cities": int(df["City"].nunique()),
            "n_localities": int(df["Locality"].nunique()),
        },
        "disguised_missing_values": {
            "zero_lat_and_lon": zero_lat_and_lon,
            "zero_lat_or_lon": zero_lat_or_lon,
            "zero_aggregate_rating": zero_rating_all,
            "zero_rating_matches_not_rated_1_to_1": zero_rating_matches_not_rated,
            "zero_cost_all": zero_cost_all,
            "zero_cost_labelled": zero_cost_labelled,
        },
        "currency_and_cost_audit": {
            "cost_min_all": float(df["Average Cost for two"].min()),
            "cost_max_all": float(df["Average Cost for two"].max()),
            "country_162_currency_counts": {str(k): int(v) for k, v in makati_currency.items()},
            "dollar_countries": dollar_countries,
            "corrupted_pound_currency_repr": [repr(x) for x in corrupted_pound_values],
        },
        "redundant_or_low_signal_columns": {
            "switch_to_order_menu_counts": switch_order_counts,
            "is_delivering_now_counts": delivering_now_counts,
            "rating_bands": rating_bands,
            "address_nunique": int(df["Address"].nunique()),
            "locality_verbose_nunique": int(df["Locality Verbose"].nunique()),
            "locality_verbose_contains_locality_rows": locality_verbose_contains_locality,
        },
        "chains_audit": {
            "unique_exact_names_all": int(df["Restaurant Name"].nunique()),
            "repeated_exact_names_all": int(repeated_names_all.shape[0]),
            "rows_in_repeated_names_all": rows_in_repeated_names_all,
            "rows_in_repeated_names_pct_all": round(100.0 * rows_in_repeated_names_all / n_rows, 2),
            "repeated_exact_names_labelled": int(repeated_names_labelled.shape[0]),
            "rows_in_repeated_names_labelled": rows_in_repeated_names_labelled,
            "rows_in_repeated_names_pct_labelled": round(
                100.0 * rows_in_repeated_names_labelled / n_labelled, 2
            ),
            "top_10_chains": {
                str(k): int(v) for k, v in name_counts_all.head(10).items()
            },
        },
    }
    return summary, first_cuisine_df, country_df


def plot_first_cuisine_distribution(
    first_cuisine_df: pd.DataFrame,
    output_path: str | Path,
    top_n: int = 20,
    highlight_top_k: int = 15,
) -> Path:
    """Plot horizontal bar chart of the top first-listed cuisines with counts and shares."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sub = first_cuisine_df.iloc[:top_n].iloc[::-1].reset_index(drop=True)
    colors = [
        OKABE_ITO["blue"] if idx >= (top_n - highlight_top_k) else OKABE_ITO["orange"]
        for idx in range(len(sub))
    ]

    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    bars = ax.barh(sub["cuisine"], sub["count"], color=colors, edgecolor="none", height=0.72)

    max_count = int(sub["count"].max())
    for bar, (_, row) in zip(bars, sub.iterrows()):
        ax.text(
            bar.get_width() + max_count * 0.012,
            bar.get_y() + bar.get_height() / 2.0,
            f"{int(row['count']):,} ({row['pct_labelled']:.1f}%)",
            va="center",
            ha="left",
            fontsize=9,
            color=OKABE_ITO["dark"],
        )

    ax.set_xlim(0, max_count * 1.24)
    ax.set_xlabel("Number of Labelled Restaurants", fontsize=11, fontweight="bold")
    ax.set_ylabel("First-Listed Cuisine", fontsize=11, fontweight="bold")
    ax.set_title(
        "Top 20 First-Listed Cuisines Show Severe Class Imbalance (n = 9,542)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Legend explaining Top 15 kept classes vs ranks 16-20 merged into Other.
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=OKABE_ITO["blue"], label=f"Top {highlight_top_k} kept classes"),
        Patch(facecolor=OKABE_ITO["orange"], label=f"Ranks {highlight_top_k + 1}-{top_n} (merged into 'Other')"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=9.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_data_quality_and_skew(
    audit_summary: dict[str, Any],
    first_cuisine_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot a 3-panel EDA figure covering disguised missingness, India skew, and top chains."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

    # Panel A: Explicit vs. disguised missing values.
    dm = audit_summary["disguised_missing_values"]
    n_nan_cuisines = audit_summary["missing_values"]["unlabelled_rows"]
    miss_labels = [
        "Rating = 0\n('Not rated')",
        "Lat = Lon = 0\n(missing geo)",
        "Cost = 0\n(disguised)",
        "Cuisines = NaN\n(excluded)",
    ]
    miss_vals = [
        dm["zero_aggregate_rating"],
        dm["zero_lat_and_lon"],
        dm["zero_cost_all"],
        n_nan_cuisines,
    ]
    ax0 = axes[0]
    bars0 = ax0.bar(
        miss_labels,
        miss_vals,
        color=[OKABE_ITO["vermilion"], OKABE_ITO["orange"], OKABE_ITO["sky"], OKABE_ITO["slate"]],
        width=0.58,
    )
    for bar, val in zip(bars0, miss_vals):
        ax0.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(miss_vals) * 0.02,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax0.set_ylim(0, max(miss_vals) * 1.18)
    ax0.set_ylabel("Row Count (out of 9,551)", fontsize=10, fontweight="bold")
    ax0.set_title("A. Explicit & Disguised Missing Data", fontsize=11.5, fontweight="bold", pad=10)
    ax0.tick_params(axis="x", labelsize=8.8)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: India Concentration Across Top 15 Cuisines.
    ax1 = axes[1]
    top15 = first_cuisine_df.iloc[:15].sort_values("india_pct", ascending=True)
    india_avg_pct = audit_summary["geography_audit"]["india_pct_labelled"]
    bar_colors = [
        OKABE_ITO["blue"] if pct >= india_avg_pct else OKABE_ITO["green"]
        for pct in top15["india_pct"]
    ]
    bars1 = ax1.barh(top15["cuisine"], top15["india_pct"], color=bar_colors, height=0.7)
    ax1.axvline(
        india_avg_pct,
        color=OKABE_ITO["vermilion"],
        linestyle="--",
        linewidth=1.3,
        label=f"Labelled avg ({india_avg_pct:.1f}%)",
    )
    for bar, val in zip(bars1, top15["india_pct"]):
        ax1.text(
            min(val + 1.2, 101.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=8.3,
        )
    ax1.set_xlim(0, 115)
    ax1.set_xlabel("% of Restaurants Located in India", fontsize=10, fontweight="bold")
    ax1.set_title("B. Geographic Skew in Top 15 Cuisines", fontsize=11.5, fontweight="bold", pad=10)
    ax1.tick_params(axis="y", labelsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel C: Top Repeated Restaurant Chains.
    ax2 = axes[2]
    chains = audit_summary["chains_audit"]["top_10_chains"]
    chain_names = list(chains.keys())[::-1]
    chain_counts = list(chains.values())[::-1]
    bars2 = ax2.barh(chain_names, chain_counts, color=OKABE_ITO["purple"], height=0.7)
    for bar, val in zip(bars2, chain_counts):
        ax2.text(
            val + max(chain_counts) * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val}",
            va="center",
            ha="left",
            fontsize=8.8,
        )
    ax2.set_xlim(0, max(chain_counts) * 1.16)
    ax2.set_xlabel("Outlet Count in Dataset", fontsize=10, fontweight="bold")
    ax2.set_title(
        f"C. Top 10 Chains ({audit_summary['chains_audit']['rows_in_repeated_names_pct_all']:.1f}% in Repeated Names)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax2.tick_params(axis="y", labelsize=8.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Dataset Quality, Geographic Concentration, and Chain Repetition Audit",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_data_audit(
    data_path: str | Path = DEFAULT_RAW_DATA_PATH,
    metrics_dir: str | Path = Path("reports/metrics"),
    figures_dir: str | Path = Path("reports/figures"),
) -> dict[str, Any]:
    """Execute the full Phase 1 data audit and persist metrics and EDA charts."""
    metrics_path = Path(metrics_dir)
    figures_path = Path(figures_dir)
    metrics_path.mkdir(parents=True, exist_ok=True)
    figures_path.mkdir(parents=True, exist_ok=True)

    df, encoding_used = load_raw_dataset(data_path)
    summary, first_cuisine_df, country_df = audit_dataset(
        df, source_path=data_path, encoding_used=encoding_used
    )

    with (metrics_path / "audit_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    first_cuisine_df.to_csv(metrics_path / "first_cuisine_counts.csv", index=False)
    country_df.to_csv(metrics_path / "country_distribution.csv", index=False)

    plot_first_cuisine_distribution(
        first_cuisine_df, figures_path / "fig01_first_cuisine_distribution.png"
    )
    plot_data_quality_and_skew(
        summary, first_cuisine_df, figures_path / "fig02_data_quality_and_skew.png"
    )
    return summary


# ---------------------------------------------------------------------------
# Phase 2: Chain group key, frozen class vocabularies, and leakage-safe splits
# ---------------------------------------------------------------------------

OTHER_CLASS_LABEL = "Other"
NON_FEATURE_COLUMNS = ("Cuisines",)


def build_chain_group_key(name: object) -> str:
    """Normalise Restaurant Name into a heuristic chain-grouping key, never used as a feature.

    Strips trailing '(branch)' and ' - branch' suffixes iteratively, removes
    punctuation, and collapses whitespace so outlets of the same chain stay in the
    same CV/test fold.

    Limitation: Name normalisation is only an approximate proxy for parent-brand
    identity, not an authoritative corporate ownership registry. Distinct brand
    wordings (e.g., 'Pizza Hut' vs. 'Pizza Hut Delivery') remain separate groups,
    so zero overlap in normalised names does not guarantee complete parent-brand
    isolation. Conversely, avoiding overly aggressive prefix stripping prevents
    merging unrelated restaurants.
    """
    raw = "" if name is None or (isinstance(name, float) and np.isnan(name)) else str(name)
    s = raw.lower().strip()

    # Iteratively drop trailing branch qualifiers while preserving non-empty core names.
    for _ in range(3):
        prev = s
        candidate = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()
        if candidate:
            s = candidate
        candidate = re.sub(r"\s+[-–—]\s+[^-–—]+$", "", s).strip()
        if candidate:
            s = candidate
        if s == prev:
            break

    cleaned = re.sub(r"[^\w\s]", "", s)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        fallback = re.sub(r"[^\w\s]", "", raw.lower())
        cleaned = re.sub(r"\s+", " ", fallback).strip()
    return cleaned or "__unknown__"


def prepare_labelled_and_unlabelled(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split raw dataset into labelled feature rows and unlabelled rows.

    Returns:
        X_labelled: Copy of labelled rows with 'Cuisines' removed to prevent leakage.
        unlabelled_df: Copy of rows where 'Cuisines' is NaN (never used in train/test).
        first_cuisine: First-listed cuisine string aligned to X_labelled.
        chain_groups: Normalised chain group key aligned to X_labelled.
    """
    unlabelled_mask = df["Cuisines"].isna()
    unlabelled_df = df.loc[unlabelled_mask].reset_index(drop=True).copy()
    labelled_raw = df.loc[~unlabelled_mask].reset_index(drop=True).copy()

    first_cuisine = extract_first_cuisine(labelled_raw["Cuisines"]).reset_index(drop=True)
    chain_groups = labelled_raw["Restaurant Name"].map(build_chain_group_key)
    X_labelled = labelled_raw.drop(columns=list(NON_FEATURE_COLUMNS)).copy()
    return X_labelled, unlabelled_df, first_cuisine, chain_groups


def freeze_top_k_vocabulary(train_first_cuisines: pd.Series, top_k: int) -> list[str]:
    """Derive and deterministically order the top-K cuisines from training labels only."""
    counts = train_first_cuisines.value_counts()
    # Tie-break alphabetically after descending count so ordering is 100% deterministic.
    ordered = sorted(counts.items(), key=lambda item: (-int(item[1]), str(item[0])))
    return [name for name, _ in ordered[:top_k]]


def map_to_frozen_target(
    first_cuisines: pd.Series,
    frozen_vocab: list[str],
    other_label: str = OTHER_CLASS_LABEL,
) -> pd.Series:
    """Map raw first-listed cuisines onto a frozen vocabulary plus 'Other'."""
    vocab_set = set(frozen_vocab)
    return first_cuisines.where(first_cuisines.isin(vocab_set), other_label)


@dataclass(frozen=True)
class SplitDatasetBundle:
    """Container holding leakage-checked splits, frozen vocabularies, and targets."""

    X: pd.DataFrame
    unlabelled_df: pd.DataFrame
    first_cuisine: pd.Series
    raw_cuisines: pd.Series
    chain_groups: pd.Series
    strict_train_idx: np.ndarray
    strict_test_idx: np.ndarray
    standard_train_idx: np.ndarray
    standard_test_idx: np.ndarray
    frozen_vocab_10: list[str]
    frozen_vocab_15: list[str]
    frozen_vocab_20: list[str]
    y_11: pd.Series
    y_16: pd.Series
    y_21: pd.Series
    inner_cv_folds: list[tuple[np.ndarray, np.ndarray]]


def assert_no_leakage(
    X: pd.DataFrame,
    chain_groups: pd.Series,
    strict_train_idx: np.ndarray,
    strict_test_idx: np.ndarray,
    standard_train_idx: np.ndarray,
    standard_test_idx: np.ndarray,
    inner_cv_folds: list[tuple[np.ndarray, np.ndarray]],
) -> None:
    """Enforce strict disjointness and zero chain-group leakage invariants."""
    assert "Cuisines" not in X.columns, "Leakage: Cuisines column must not appear in X"
    assert "chain_group_key" not in X.columns, "Leakage: chain group key must not appear in X"

    n_total = len(X)
    strict_tr_set = set(map(int, strict_train_idx))
    strict_te_set = set(map(int, strict_test_idx))
    assert strict_tr_set.isdisjoint(strict_te_set), "Strict train/test indices overlap"
    assert len(strict_tr_set) + len(strict_te_set) == n_total, "Strict split omits rows"

    std_tr_set = set(map(int, standard_train_idx))
    std_te_set = set(map(int, standard_test_idx))
    assert std_tr_set.isdisjoint(std_te_set), "Standard train/test indices overlap"
    assert len(std_tr_set) + len(std_te_set) == n_total, "Standard split omits rows"

    if "Restaurant ID" in X.columns:
        assert set(X.iloc[strict_train_idx]["Restaurant ID"]).isdisjoint(
            set(X.iloc[strict_test_idx]["Restaurant ID"])
        ), "Restaurant ID leaked across strict train/test"
        assert set(X.iloc[standard_train_idx]["Restaurant ID"]).isdisjoint(
            set(X.iloc[standard_test_idx]["Restaurant ID"])
        ), "Restaurant ID leaked across standard train/test"

    strict_tr_groups = set(chain_groups.iloc[strict_train_idx])
    strict_te_groups = set(chain_groups.iloc[strict_test_idx])
    assert strict_tr_groups.isdisjoint(strict_te_groups), (
        "Chain group leaked across strict train and test sets"
    )

    # Inner CV folds index relative to strict_train_idx.
    train_groups = chain_groups.iloc[strict_train_idx].reset_index(drop=True)
    for fold_idx, (itr, ival) in enumerate(inner_cv_folds):
        itr_set = set(map(int, itr))
        ival_set = set(map(int, ival))
        assert itr_set.isdisjoint(ival_set), f"Inner fold {fold_idx} indices overlap"
        g_tr = set(train_groups.iloc[itr])
        g_val = set(train_groups.iloc[ival])
        assert g_tr.isdisjoint(g_val), f"Chain group leaked in inner CV fold {fold_idx}"


def build_splits_and_targets(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> SplitDatasetBundle:
    """Create strict grouped splits, freeze top-K vocabularies on strict train, and build standard split."""
    unlabelled_mask = df["Cuisines"].isna()
    raw_cuisines = df.loc[~unlabelled_mask, "Cuisines"].reset_index(drop=True)
    X, unlabelled_df, first_cuisine, chain_groups = prepare_labelled_and_unlabelled(df)

    # Temporarily collapse ultra-rare raw labels (< n_splits) only for split stratification
    # so StratifiedGroupKFold does not rely on global top-K frequencies.
    raw_counts = first_cuisine.value_counts()
    y_strat = first_cuisine.where(first_cuisine.map(raw_counts) >= n_splits, "__strat_rare__")

    outer_cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    strict_train_idx, strict_test_idx = next(outer_cv.split(X, y_strat, chain_groups))

    # Derive and freeze class vocabularies strictly from strict-protocol training rows.
    train_fc = first_cuisine.iloc[strict_train_idx]
    vocab_10 = freeze_top_k_vocabulary(train_fc, 10)
    vocab_15 = freeze_top_k_vocabulary(train_fc, 15)
    vocab_20 = freeze_top_k_vocabulary(train_fc, 20)

    y_11 = map_to_frozen_target(first_cuisine, vocab_10)
    y_16 = map_to_frozen_target(first_cuisine, vocab_15)
    y_21 = map_to_frozen_target(first_cuisine, vocab_20)

    # Inner grouped CV on strict training portion for tuning and ablations.
    inner_cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    X_strict_train = X.iloc[strict_train_idx].reset_index(drop=True)
    y_strict_train = y_16.iloc[strict_train_idx].reset_index(drop=True)
    groups_strict_train = chain_groups.iloc[strict_train_idx].reset_index(drop=True)
    inner_cv_folds = list(inner_cv.split(X_strict_train, y_strict_train, groups_strict_train))

    # Standard stratified random 80/20 split using the exact same frozen 16-class target.
    all_positions = np.arange(len(X))
    standard_train_idx, standard_test_idx = train_test_split(
        all_positions,
        test_size=0.20,
        stratify=y_16,
        random_state=random_state,
    )

    assert_no_leakage(
        X=X,
        chain_groups=chain_groups,
        strict_train_idx=strict_train_idx,
        strict_test_idx=strict_test_idx,
        standard_train_idx=standard_train_idx,
        standard_test_idx=standard_test_idx,
        inner_cv_folds=inner_cv_folds,
    )

    return SplitDatasetBundle(
        X=X,
        unlabelled_df=unlabelled_df,
        first_cuisine=first_cuisine,
        raw_cuisines=raw_cuisines,
        chain_groups=chain_groups,
        strict_train_idx=strict_train_idx,
        strict_test_idx=strict_test_idx,
        standard_train_idx=standard_train_idx,
        standard_test_idx=standard_test_idx,
        frozen_vocab_10=vocab_10,
        frozen_vocab_15=vocab_15,
        frozen_vocab_20=vocab_20,
        y_11=y_11,
        y_16=y_16,
        y_21=y_21,
        inner_cv_folds=inner_cv_folds,
    )


def summarize_splits(bundle: SplitDatasetBundle) -> dict[str, Any]:
    """Quantify split balances, frozen class vocabularies, and standard-split chain leakage."""
    std_tr_groups = bundle.chain_groups.iloc[bundle.standard_train_idx]
    std_te_groups = bundle.chain_groups.iloc[bundle.standard_test_idx]
    std_tr_y = bundle.y_16.iloc[bundle.standard_train_idx]
    std_te_y = bundle.y_16.iloc[bundle.standard_test_idx]

    # Lookup most common training label per chain group to measure chain memorisation risk.
    chain_lookup = (
        pd.DataFrame({"grp": std_tr_groups, "y": std_tr_y})
        .groupby("grp")["y"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
    leaked_mask = std_te_groups.isin(chain_lookup)
    leaked_preds = std_te_groups.loc[leaked_mask].map(chain_lookup)
    leaked_acc = float((leaked_preds == std_te_y.loc[leaked_mask]).mean())

    strict_tr_counts = bundle.y_16.iloc[bundle.strict_train_idx].value_counts().to_dict()
    strict_te_counts = bundle.y_16.iloc[bundle.strict_test_idx].value_counts().to_dict()
    std_tr_counts = std_tr_y.value_counts().to_dict()
    std_te_counts = std_te_y.value_counts().to_dict()

    return {
        "n_labelled": int(len(bundle.X)),
        "n_unlabelled_excluded": int(len(bundle.unlabelled_df)),
        "n_unique_chain_groups": int(bundle.chain_groups.nunique()),
        "strict_split": {
            "train_rows": int(len(bundle.strict_train_idx)),
            "test_rows": int(len(bundle.strict_test_idx)),
            "test_pct": round(100.0 * len(bundle.strict_test_idx) / len(bundle.X), 2),
            "train_chain_groups": int(bundle.chain_groups.iloc[bundle.strict_train_idx].nunique()),
            "test_chain_groups": int(bundle.chain_groups.iloc[bundle.strict_test_idx].nunique()),
            "shared_chain_groups": int(
                len(
                    set(bundle.chain_groups.iloc[bundle.strict_train_idx])
                    & set(bundle.chain_groups.iloc[bundle.strict_test_idx])
                )
            ),
            "inner_cv_n_splits": len(bundle.inner_cv_folds),
        },
        "standard_split": {
            "train_rows": int(len(bundle.standard_train_idx)),
            "test_rows": int(len(bundle.standard_test_idx)),
            "test_pct": round(100.0 * len(bundle.standard_test_idx) / len(bundle.X), 2),
            "test_rows_sharing_chain_with_train": int(leaked_mask.sum()),
            "test_pct_sharing_chain_with_train": round(100.0 * float(leaked_mask.mean()), 2),
            "chain_name_lookup_accuracy_on_leaked": round(leaked_acc, 4),
        },
        "frozen_vocabularies": {
            "top_10": bundle.frozen_vocab_10,
            "top_15": bundle.frozen_vocab_15,
            "top_20": bundle.frozen_vocab_20,
            "n_classes_main": len(bundle.frozen_vocab_15) + 1,
        },
        "class_distribution_y16": {
            cls: {
                "strict_train": int(strict_tr_counts.get(cls, 0)),
                "strict_test": int(strict_te_counts.get(cls, 0)),
                "standard_train": int(std_tr_counts.get(cls, 0)),
                "standard_test": int(std_te_counts.get(cls, 0)),
            }
            for cls in [*bundle.frozen_vocab_15, OTHER_CLASS_LABEL]
        },
    }


def run_phase2_splits(
    data_path: str | Path = DEFAULT_RAW_DATA_PATH,
    metrics_dir: str | Path = Path("reports/metrics"),
) -> dict[str, Any]:
    """Build splits and frozen vocabularies, assert leakage invariants, and save summary JSON."""
    metrics_path = Path(metrics_dir)
    metrics_path.mkdir(parents=True, exist_ok=True)
    df, _ = load_raw_dataset(data_path)
    bundle = build_splits_and_targets(df)
    summary = summarize_splits(bundle)
    with (metrics_path / "split_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


if __name__ == "__main__":
    audit_result = run_data_audit()
    split_result = run_phase2_splits()
    print(json.dumps({"audit_rows": audit_result["shape"], "splits": split_result}, indent=2))
