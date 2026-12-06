"""Interactive Plotly charts for the CuisineIQ Streamlit application."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = {
    "navy": "#0F2942",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "amber": "#E69F00",
    "purple": "#CC79A7",
    "slate": "#5C6670",
}


def plot_top_k_scores(top_k_items: list[dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart of top-K uncalibrated primary-cuisine model scores."""
    df = pd.DataFrame(top_k_items).iloc[::-1].reset_index(drop=True)
    colors = [
        PALETTE["blue"] if r == 1 else PALETTE["sky"]
        for r in df["rank"]
    ]
    fig = go.Figure(
        go.Bar(
            x=df["score"],
            y=df["cuisine"],
            orientation="h",
            marker_color=colors,
            text=[f"{s * 100:.1f}%" for s in df["score"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Uncalibrated Score: %{x:.4f}<extra></extra>",
        )
    )
    max_x = max(float(df["score"].max()) * 1.25, 0.25)
    fig.update_layout(
        title="Top Primary-Cuisine Candidates (Uncalibrated Model Scores)",
        xaxis_title="Model Output Score (Not Calibrated Probability)",
        yaxis_title="",
        xaxis=dict(range=[0, min(max_x, 1.08)], tickformat=".0%"),
        height=max(260, 65 * len(df) + 90),
        margin=dict(l=20, r=30, t=48, b=40),
        template="plotly_white",
    )
    return fig


def plot_batch_cuisine_distribution(preds_df: pd.DataFrame) -> go.Figure:
    """Bar chart of predicted primary cuisine distribution across a batch upload."""
    counts = (
        preds_df["predicted_cuisine"]
        .value_counts()
        .rename_axis("cuisine")
        .reset_index(name="count")
    )
    counts = counts.sort_values("count", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=counts["count"],
            y=counts["cuisine"],
            orientation="h",
            marker_color=PALETTE["blue"],
            text=counts["count"],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Restaurants: %{x}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Predicted Primary-Cuisine Distribution Across Uploaded Batch",
        xaxis_title="Restaurant Count",
        yaxis_title="",
        xaxis=dict(range=[0, max(int(counts["count"].max()) * 1.18, 2)]),
        height=max(320, 32 * len(counts) + 100),
        margin=dict(l=20, r=30, t=48, b=40),
        template="plotly_white",
    )
    return fig


def plot_cv_model_comparison(cv_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar comparison of CV Macro-F1 across baselines and candidate families."""
    sub = cv_df.sort_values("cv_macro_f1_mean", ascending=True).copy()
    colors = [
        PALETTE["slate"] if fam == "dummy"
        else (PALETTE["blue"] if str(w) != "None" else PALETTE["amber"])
        for fam, w in zip(sub["model_family"], sub["class_weight"])
    ]
    fig = go.Figure(
        go.Bar(
            x=sub["cv_macro_f1_mean"],
            y=sub["model"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.4f}" for v in sub["cv_macro_f1_mean"]],
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>CV Macro-F1: %{x:.4f}<br>"
                "Accuracy: %{customdata[0]:.4f}<br>Top-3 Acc: %{customdata[1]:.4f}<extra></extra>"
            ),
            customdata=np.stack([sub["cv_accuracy_mean"], sub["cv_top3_acc_mean"]], axis=1),
        )
    )
    fig.update_layout(
        title="Strict 5-Fold Grouped CV Comparison (Weighted vs. Unweighted)",
        xaxis_title="CV Macro-F1 Mean",
        yaxis_title="",
        xaxis=dict(range=[0, 0.52]),
        height=390,
        margin=dict(l=20, r=30, t=50, b=40),
        template="plotly_white",
    )
    return fig


def plot_protocol_comparison(final_metrics: dict[str, Any]) -> go.Figure:
    """Grouped bar chart contrasting Strict Unseen-Chain, Standard Random Split, and Majority Floor."""
    s_m = final_metrics["strict_protocol"]["final_model"]
    r_m = final_metrics["standard_protocol"]["final_model"]
    d_m = final_metrics["strict_protocol"]["dummy_majority_baseline"]

    metrics = ["Macro-F1", "Accuracy", "Balanced Acc", "Weighted F1", "Top-3 Acc"]
    keys = ["macro_f1", "accuracy", "balanced_accuracy", "weighted_f1", "top_3_accuracy"]

    fig = go.Figure()
    for name, source, color in [
        ("Majority Floor (Strict)", d_m, PALETTE["slate"]),
        ("Strict Unseen-Chain (Headline)", s_m, PALETTE["vermilion"]),
        ("Standard Random 80/20", r_m, PALETTE["sky"]),
    ]:
        vals = [float(source[k]) for k in keys]
        fig.add_trace(
            go.Bar(
                name=name,
                x=metrics,
                y=vals,
                marker_color=color,
                text=[f"{v:.3f}" for v in vals],
                textposition="outside",
            )
        )
    fig.update_layout(
        barmode="group",
        title="Held-Out Evaluation: Strict Protocol vs. Standard Split & Floor",
        yaxis_title="Score",
        yaxis=dict(range=[0, 0.98]),
        height=420,
        margin=dict(l=20, r=20, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        template="plotly_white",
    )
    return fig


def plot_feature_ablation(feat_df: pd.DataFrame, model_family: str = "logistic_regression") -> go.Figure:
    """Bar chart showing incremental CV lift across structured, location, and name TF-IDF."""
    sub = feat_df.loc[feat_df["model_family"] == model_family].copy()
    stage_labels = {
        "structured": "1. Structured Only",
        "structured_location": "2. + Location",
        "full": "3. + Name TF-IDF (Full)",
    }
    sub["stage"] = sub["feature_set"].map(stage_labels)
    fig = go.Figure()
    for col, label, color in [
        ("cv_macro_f1_mean", "Macro-F1", PALETTE["blue"]),
        ("cv_accuracy_mean", "Accuracy", PALETTE["green"]),
        ("cv_top3_acc_mean", "Top-3 Accuracy", PALETTE["purple"]),
    ]:
        fig.add_trace(
            go.Bar(
                name=label,
                x=sub["stage"],
                y=sub[col],
                marker_color=color,
                text=[f"{v:.3f}" for v in sub[col]],
                textposition="outside",
            )
        )
    fig.update_layout(
        barmode="group",
        title=f"Incremental Feature Family Ablation ({model_family.replace('_', ' ').title()})",
        yaxis_title="Strict Grouped CV Score",
        yaxis=dict(range=[0, 0.92]),
        height=390,
        margin=dict(l=20, r=20, t=55, b=40),
        template="plotly_white",
    )
    return fig


def plot_per_cuisine_metrics(per_cuisine_df: pd.DataFrame, macro_f1: float) -> go.Figure:
    """Interactive grouped bar chart of per-cuisine F1, Precision, and Recall."""
    sub = per_cuisine_df.sort_values("f1_score", ascending=True).copy()
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Precision",
            y=sub["cuisine"],
            x=sub["precision"],
            orientation="h",
            marker_color=PALETTE["sky"],
        )
    )
    fig.add_trace(
        go.Bar(
            name="Recall",
            y=sub["cuisine"],
            x=sub["recall"],
            orientation="h",
            marker_color=PALETTE["green"],
        )
    )
    fig.add_trace(
        go.Bar(
            name="F1 Score",
            y=sub["cuisine"],
            x=sub["f1_score"],
            orientation="h",
            marker_color=PALETTE["blue"],
            text=[f"{f:.3f} (n={int(n)})" for f, n in zip(sub["f1_score"], sub["support"])],
            textposition="outside",
        )
    )
    fig.add_vline(
        x=macro_f1,
        line_dash="dash",
        line_color=PALETTE["vermilion"],
        annotation_text=f"Macro-F1 ({macro_f1:.4f})",
        annotation_position="top right",
    )
    fig.update_layout(
        barmode="group",
        title="Per-Cuisine Precision, Recall & F1 Score (Strict Test Set)",
        xaxis_title="Score",
        xaxis=dict(range=[0, 1.05]),
        height=640,
        margin=dict(l=20, r=30, t=55, b=40),
        template="plotly_white",
    )
    return fig


def plot_confusion_heatmap(cm_df: pd.DataFrame) -> go.Figure:
    """Interactive row-normalised confusion matrix heatmap from saved CSV."""
    labels = list(cm_df["true_cuisine"])
    raw_counts = cm_df[labels].to_numpy(dtype=float)
    row_sums = np.maximum(raw_counts.sum(axis=1, keepdims=True), 1.0)
    norm = raw_counts / row_sums

    fig = px.imshow(
        norm,
        x=labels,
        y=labels,
        color_continuous_scale="Cividis",
        zmin=0.0,
        zmax=0.85,
        aspect="auto",
        labels=dict(x="Predicted Cuisine", y="True First-Listed Cuisine", color="Recall Share"),
    )
    fig.update_traces(
        customdata=raw_counts,
        hovertemplate="True: <b>%{y}</b><br>Predicted: <b>%{x}</b><br>Row Share: %{z:.2%}<br>Count: %{customdata:.0f}<extra></extra>",
    )
    fig.update_layout(
        title="Row-Normalised Confusion Matrix — Strict Held-Out Test Set",
        height=640,
        margin=dict(l=20, r=20, t=50, b=60),
        xaxis_tickangle=-40,
    )
    return fig


def plot_bias_slices(bias_analysis: dict[str, Any]) -> go.Figure:
    """Compare India vs Non-India and Single-Cuisine vs Multi-Cuisine strict test slices."""
    slices = [
        *bias_analysis["india_vs_non_india"],
        *bias_analysis["single_vs_multi_cuisine"],
    ]
    df = pd.DataFrame(slices)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Accuracy",
            x=df["slice"],
            y=df["accuracy"],
            marker_color=PALETTE["sky"],
            text=[f"{v:.3f}" for v in df["accuracy"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Macro-F1 (Present Classes)",
            x=df["slice"],
            y=df["macro_f1_present_classes"],
            marker_color=PALETTE["vermilion"],
            text=[f"{v:.3f}" for v in df["macro_f1_present_classes"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        title="Geographic & Multi-Cuisine Slice Disparity (Strict Test)",
        yaxis_title="Score",
        yaxis=dict(range=[0, 0.78]),
        height=400,
        margin=dict(l=20, r=20, t=55, b=40),
        template="plotly_white",
    )
    return fig


def plot_permutation_importance(perm_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of grouped permutation importance with error bars."""
    sub = perm_df.sort_values("macro_f1_drop_mean", ascending=True).copy()
    fig = go.Figure(
        go.Bar(
            x=sub["macro_f1_drop_mean"],
            y=sub["feature_family"],
            orientation="h",
            error_x=dict(type="data", array=sub["macro_f1_drop_std"], visible=True),
            marker_color=PALETTE["blue"],
            text=[f"{v:.4f}" for v in sub["macro_f1_drop_mean"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Macro-F1 Drop: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Grouped Feature-Family Permutation Importance (Strict Test)",
        xaxis_title="Mean Macro-F1 Drop When Permuted (10 Repeats)",
        yaxis_title="",
        xaxis=dict(range=[0, max(float(sub["macro_f1_drop_mean"].max()) * 1.25, 0.45)]),
        height=360,
        margin=dict(l=20, r=30, t=50, b=40),
        template="plotly_white",
    )
    return fig


def plot_reliability_diagram(cal_report: dict[str, Any]) -> go.Figure:
    """Interactive reliability diagram comparing uncalibrated vs sigmoid & isotonic calibration."""
    methods = cal_report["methods"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect Calibration",
            line=dict(dash="dash", color="#1E293B", width=1.5),
        )
    )
    styles = [
        ("uncalibrated_balanced", PALETTE["blue"], "solid"),
        ("calibrated_sigmoid", PALETTE["vermilion"], "dash"),
        ("calibrated_isotonic", PALETTE["green"], "dot"),
    ]
    for key, color, dash in styles:
        bins = [b for b in methods[key]["reliability_bins"] if b["count"] >= 5]
        fig.add_trace(
            go.Scatter(
                x=[b["mean_confidence"] for b in bins],
                y=[b["empirical_accuracy"] for b in bins],
                mode="lines+markers",
                name=f"{methods[key]['label']} (ECE={methods[key]['top1_ece']:.3f}, F1={methods[key]['oof_macro_f1']:.3f})",
                line=dict(color=color, dash=dash, width=2.5),
                marker=dict(size=7),
            )
        )
    fig.update_layout(
        title="Top-1 Reliability Diagram (Strict Training 5-Fold OOF)",
        xaxis_title="Model Confidence / Score",
        yaxis_title="Empirical Accuracy",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        height=420,
        margin=dict(l=20, r=20, t=50, b=40),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0.0),
        template="plotly_white",
    )
    return fig
