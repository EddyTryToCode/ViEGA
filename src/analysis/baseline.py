"""Baseline evaluation analysis and presentation figure generator conforming to One-Pass Plan."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    compute_answer_distribution,
    compute_subject_metrics,
    derive_checkpoint_metrics,
)


def load_predictions(jsonl_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Loads prediction records from JSONL file."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Predictions file not found: {path}")

    predictions = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    predictions.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return predictions


def set_plot_style():
    """Applies a clean, modern aesthetic style for research publication charts."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    plt.rcParams.update({
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "figure.dpi": 150,
    })


def generate_accuracy_by_subject_chart(
    predictions: List[Dict[str, Any]],
    output_path: Optional[Union[str, Path]] = None,
    title: str = "Qwen3-VL-8B-Instruct Baseline: Accuracy by Subject",
) -> plt.Figure:
    """Generates per-subject accuracy bar chart sorted by accuracy (highest to lowest).
    
    Constraint from Research Plan Section 5.2 / 10:
    'accuracy_by_subject.png - Sort by accuracy, not alphabetically.'
    """
    set_plot_style()
    df = compute_subject_metrics(predictions)
    if df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No prediction data available", ha="center", va="center")
        return fig

    # Ascending for horizontal bar chart so highest accuracy appears at the top
    df = df.sort_values(by="accuracy", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Blues(np.linspace(0.4, 0.85, len(df)))
    bars = ax.barh(df["subject"], df["accuracy"] * 100, color=colors, edgecolor="#1B365D", height=0.6)

    ax.set_xlabel("Accuracy (%)")
    ax.set_title(title, fontweight="bold", pad=15)
    ax.set_xlim(0, max(100.0, df["accuracy"].max() * 100 + 12))

    for bar, (_, row) in zip(bars, df.iterrows()):
        w = bar.get_width()
        n = int(row["N"])
        corr = int(row["correct"])
        ci = row.get("ci_95_str", "")
        ax.text(
            w + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}% ({corr}/{n}) {ci}",
            ha="left",
            va="center",
            fontsize=9.5,
            fontweight="semibold",
            color="#1B365D",
        )

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def generate_gt_vs_pred_distribution_chart(
    predictions: List[Dict[str, Any]],
    output_path: Optional[Union[str, Path]] = None,
    title: str = "Ground Truth vs Model Prediction Distribution (Answer Position Bias)",
) -> plt.Figure:
    """Generates grouped bar chart comparing GT vs Prediction answer distribution."""
    set_plot_style()
    df = compute_answer_distribution(predictions)
    if df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No distribution data available", ha="center", va="center")
        return fig

    display_df = df[df["choice"].isin(["A", "B", "C", "D", "Other", "Invalid"])].copy()

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(display_df))
    width = 0.35

    ax.bar(
        x - width / 2,
        display_df["ground_truth_pct"],
        width,
        label="Ground Truth",
        color="#3470A3",
        edgecolor="#1D4263",
    )
    ax.bar(
        x + width / 2,
        display_df["prediction_pct"],
        width,
        label="Model Prediction",
        color="#E07A5F",
        edgecolor="#9E432C",
    )

    ax.set_xlabel("Answer Option / Category")
    ax.set_ylabel("Frequency (%)")
    ax.set_title(title, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(display_df["choice"])
    ax.legend(frameon=True)
    ax.set_ylim(0, max(50.0, display_df[["ground_truth_pct", "prediction_pct"]].values.max() + 10))

    for i in range(len(display_df)):
        gt_val = display_df["ground_truth_pct"].iloc[i]
        pred_val = display_df["prediction_pct"].iloc[i]
        if gt_val > 0:
            ax.text(i - width / 2, gt_val + 0.8, f"{gt_val:.1f}%", ha="center", va="bottom", fontsize=9)
        if pred_val > 0:
            ax.text(i + width / 2, pred_val + 0.8, f"{pred_val:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def generate_cumulative_accuracy_curve(
    checkpoint_df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plots Cumulative Evaluation Curve with 95% Binomial Confidence Interval shading.
    
    Conforming to W3_02_FULL_BASELINE_ONE_PASS_PLAN Section 12 & 13.
    """
    set_plot_style()
    fig, ax = plt.subplots(figsize=(9, 5.5))

    ns = checkpoint_df["N"].tolist()
    accs = [float(v) * 100 for v in checkpoint_df["accuracy"].tolist()]

    ax.plot(
        ns,
        accs,
        marker="o",
        linewidth=2.5,
        color="#1B365D",
        markersize=7,
        label="Cumulative Estimated Accuracy",
        zorder=3,
    )

    # Shaded 95% Confidence Interval band
    if "ci_lower" in checkpoint_df.columns and "ci_upper" in checkpoint_df.columns:
        ci_lowers = [float(v) * 100 for v in checkpoint_df["ci_lower"].tolist()]
        ci_uppers = [float(v) * 100 for v in checkpoint_df["ci_upper"].tolist()]
        ax.fill_between(
            ns,
            ci_lowers,
            ci_uppers,
            color="#3470A3",
            alpha=0.2,
            label="95% Wilson Confidence Interval",
            zorder=2,
        )

    for x, y in zip(ns, accs):
        ax.annotate(
            f"{y:.1f}%",
            (x, y),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color="#1B365D",
        )

    ax.set_xlabel("Evaluated Samples (N)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("VMMU Cumulative Evaluation Curve (Fixed Model Parameter Stability)", fontweight="bold", pad=15)
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def generate_cumulative_latency_curve(
    checkpoint_df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plots average latency evolution vs evaluated samples."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(8.5, 5))

    ns = checkpoint_df["N"].tolist()
    lats = checkpoint_df["avg_latency_ms"].astype(float).tolist()

    ax.plot(ns, lats, marker="s", linewidth=2.5, color="#D95F02", markersize=7, label="Avg Latency (ms)")
    for x, y in zip(ns, lats):
        ax.annotate(
            f"{y:.0f} ms",
            (x, y),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#A04000",
        )

    ax.set_xlabel("Evaluated Samples (N)")
    ax.set_ylabel("Average Latency (ms)")
    ax.set_title("Inference Efficiency: Latency Stability Across Evaluation", fontweight="bold", pad=15)

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def generate_cumulative_token_curve(
    checkpoint_df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Plots completion token generation length vs evaluated samples."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(8.5, 5))

    ns = checkpoint_df["N"].tolist()
    toks = checkpoint_df["avg_completion_tokens"].astype(float).tolist()

    ax.plot(ns, toks, marker="^", linewidth=2.5, color="#7570B3", markersize=7, label="Avg Completion Tokens")
    for x, y in zip(ns, toks):
        ax.annotate(
            f"{y:.1f} tok",
            (x, y),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
            fontweight="bold",
            color="#4A457D",
        )

    ax.set_xlabel("Evaluated Samples (N)")
    ax.set_ylabel("Average Completion Tokens")
    ax.set_title("Generation Length: Average Tokens Across Evaluation", fontweight="bold", pad=15)

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def generate_multimodal_vs_textonly_chart(
    multimodal_subject_df: pd.DataFrame,
    textonly_subject_df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
    title: str = "Multimodal vs Text-Only Baseline Accuracy by Subject",
) -> plt.Figure:
    """Generates comparison figure for Visual Dependency experiment (W3_04)."""
    set_plot_style()
    merged = pd.merge(
        multimodal_subject_df[["subject", "accuracy"]],
        textonly_subject_df[["subject", "accuracy"]],
        on="subject",
        suffixes=("_multimodal", "_textonly"),
    )

    merged = merged.sort_values(by="accuracy_multimodal", ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(merged))
    width = 0.35

    ax.bar(
        x - width / 2,
        merged["accuracy_multimodal"] * 100,
        width,
        label="Condition A: Multimodal (Image + Text)",
        color="#2E7D32",
        edgecolor="#1B5E20",
    )
    ax.bar(
        x + width / 2,
        merged["accuracy_textonly"] * 100,
        width,
        label="Condition B: Text-Only (Ablated Visual Input)",
        color="#C62828",
        edgecolor="#8E0000",
    )

    ax.set_xlabel("Subject")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(merged["subject"], rotation=15, ha="right")
    ax.legend(frameon=True)
    ax.set_ylim(0, 105)

    for i in range(len(merged)):
        m_val = merged["accuracy_multimodal"].iloc[i] * 100
        t_val = merged["accuracy_textonly"].iloc[i] * 100
        ax.text(i - width / 2, m_val + 1.5, f"{m_val:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.text(i + width / 2, t_val + 1.5, f"{t_val:.1f}%", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig
