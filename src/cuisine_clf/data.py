"""Data loading, raw dataset auditing, and EDA figure helpers for Cuisine Classification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Use non-interactive backend when invoked from scripts or headless runners.
if matplotlib.get_backend().lower() != "module://matplotlib_inline.backend_inline":
    matplotlib.use("Agg", force=False)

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


if __name__ == "__main__":
    audit_result = run_data_audit()
    print(json.dumps(audit_result, indent=2))
