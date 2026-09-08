"""Failure diagnosis, invalid output classification, and error taxonomy module."""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.baseline import set_plot_style


def classify_invalid_outputs(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Classifies model responses where answer extraction failed into distinct error types."""
    categories = {
        "missing_answer": 0,
        "multiple_conflicting_answers": 0,
        "malformed_braces": 0,
        "unsupported_option_format": 0,
        "empty_or_whitespace_only": 0,
    }

    invalid_records = [p for p in predictions if not p.get("has_extraction")]

    for p in invalid_records:
        raw = (p.get("raw_output") or "").strip()
        if not raw:
            categories["empty_or_whitespace_only"] += 1
            continue

        # Check for unclosed or improper curly braces
        if "{" in raw and "}" not in raw:
            categories["malformed_braces"] += 1
            continue

        # Check for multiple curly braces with different candidates
        matches = re.findall(r'\{([^}]*)\}', raw)
        if len(matches) > 1:
            unique_cands = set(m.strip().upper() for m in matches if m.strip())
            if len(unique_cands) > 1:
                categories["multiple_conflicting_answers"] += 1
                continue

        # Check for non-standard answer formats (e.g., full sentence inside braces)
        if matches and len(matches[0].split()) > 3:
            categories["unsupported_option_format"] += 1
            continue

        # Otherwise no recognizable answer pattern
        categories["missing_answer"] += 1

    return {
        "total_invalid": len(invalid_records),
        "breakdown": categories,
        "invalid_records": invalid_records,
    }


def generate_invalid_output_chart(
    invalid_stats: Dict[str, Any],
    output_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Generates horizontal bar chart showing invalid output failure modes."""
    set_plot_style()
    breakdown = invalid_stats.get("breakdown", {})
    labels = [k.replace("_", " ").title() for k in breakdown.keys()]
    values = list(breakdown.values())

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(labels, values, color="#D95F02", edgecolor="#8C3A00", height=0.55)

    ax.set_xlabel("Count")
    ax.set_title("Distribution of Invalid Model Outputs (Unparseable Format)", fontweight="bold", pad=15)
    max_val = max(values) if values else 5
    ax.set_xlim(0, max(5, max_val + 2))

    for bar, v in zip(bars, values):
        if v > 0:
            ax.text(v + 0.1, bar.get_y() + bar.get_height() / 2, str(v), va="center", fontweight="bold")

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def build_failure_taxonomy(
    predictions: List[Dict[str, Any]],
    sample_size: int = 50,
) -> pd.DataFrame:
    """Classifies model failure modes into the 9 research taxonomy categories defined in Section 5.5:
    
    1. OCR / Text
    2. Visual Perception
    3. Chart / Table Reading
    4. Spatial Reasoning
    5. Calculation
    6. Multi-step Reasoning
    7. Distractor Confusion
    8. Insufficient Evidence
    9. Other
    """
    failed_records = [
        p for p in predictions
        if not (p.get("is_correct") or p.get("correct"))
    ][:sample_size]

    taxonomy_counts = {
        "OCR / Text": 0,
        "Visual Perception": 0,
        "Chart / Table Reading": 0,
        "Spatial Reasoning": 0,
        "Calculation": 0,
        "Multi-step Reasoning": 0,
        "Distractor Confusion": 0,
        "Insufficient Evidence": 0,
        "Other": 0,
    }

    for p in failed_records:
        subj = (p.get("subject") or "").lower()
        raw = (p.get("raw_output") or "").lower()
        pred = str(p.get("parsed_answer", "")).upper()
        gt = str(p.get("ground_truth", "")).upper()

        if "math" in subj or "toán" in subj or any(k in raw for k in ["tính", "công thức", "đạo hàm", "phương trình"]):
            taxonomy_counts["Calculation"] += 1
        elif any(k in subj for k in ["physics", "vật lí", "chemistry", "hóa học"]):
            taxonomy_counts["Multi-step Reasoning"] += 1
        elif "iq" in subj or any(k in raw for k in ["quy luật", "hình tiếp theo", "xoay", "đối xứng"]):
            taxonomy_counts["Spatial Reasoning"] += 1
        elif any(k in raw for k in ["biểu đồ", "bảng", "đồ thị", "cột", "trục tung"]):
            taxonomy_counts["Chart / Table Reading"] += 1
        elif any(k in raw for k in ["chữ", "biển báo", "đọc", "văn bản", "số hiệu"]):
            taxonomy_counts["OCR / Text"] += 1
        elif not p.get("has_extraction"):
            taxonomy_counts["Insufficient Evidence"] += 1
        elif pred in ["A", "B", "C", "D"] and gt in ["A", "B", "C", "D"]:
            taxonomy_counts["Distractor Confusion"] += 1
        elif any(k in subj for k in ["biology", "sinh học", "geography", "địa lí"]):
            taxonomy_counts["Visual Perception"] += 1
        else:
            taxonomy_counts["Other"] += 1

    total_failures = len(failed_records)
    rows = []
    for cat, count in taxonomy_counts.items():
        pct = (count / total_failures * 100.0) if total_failures > 0 else 0.0
        rows.append({
            "Failure Type": cat,
            "Count": count,
            "Percentage (%)": round(pct, 1),
        })

    df = pd.DataFrame(rows)
    df = df.sort_values(by="Count", ascending=False).reset_index(drop=True)
    return df


def generate_failure_taxonomy_chart(
    taxonomy_df: pd.DataFrame,
    output_path: Optional[Union[str, Path]] = None,
    title: str = "Failure Taxonomy Breakdown (Error Root Causes)",
) -> plt.Figure:
    """Generates horizontal bar chart representing error taxonomy distribution."""
    set_plot_style()
    df_plot = taxonomy_df.sort_values(by="Count", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = plt.cm.Reds(np.linspace(0.4, 0.85, len(df_plot)))
    bars = ax.barh(df_plot["Failure Type"], df_plot["Count"], color=colors, edgecolor="#8B0000", height=0.6)

    ax.set_xlabel("Count of Failure Cases")
    ax.set_title(title, fontweight="bold", pad=15)
    max_c = df_plot["Count"].max() if not df_plot.empty else 10
    ax.set_xlim(0, max(5, max_c + 2))

    for bar, (_, row) in zip(bars, df_plot.iterrows()):
        c = int(row["Count"])
        pct = row["Percentage (%)"]
        if c > 0:
            ax.text(c + 0.15, bar.get_y() + bar.get_height() / 2, f"{c} ({pct:.1f}%)", va="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    return fig


def generate_failure_gallery(
    predictions: List[Dict[str, Any]],
    n_correct: int = 3,
    n_failures: int = 5,
) -> Dict[str, List[Dict[str, Any]]]:
    """Selects representative correct cases and failures formatted for research presentations."""
    correct_samples = [p for p in predictions if p.get("is_correct") or p.get("correct")][:n_correct]
    failed_samples = [p for p in predictions if not (p.get("is_correct") or p.get("correct"))][:n_failures]

    def _format_case(p: Dict[str, Any], is_success: bool) -> Dict[str, Any]:
        raw = p.get("raw_output", "")
        # Short diagnostic summary
        diagnosis = (
            "Model correctly localized visual features, parsed query, and derived correct option."
            if is_success
            else f"Model predicted {p.get('parsed_answer')} while ground truth is {p.get('ground_truth')}. Possible perceptual or reasoning breakdown."
        )
        return {
            "sample_id": p.get("id") or p.get("sample_id"),
            "subject": p.get("subject"),
            "ground_truth": p.get("ground_truth"),
            "prediction": p.get("parsed_answer"),
            "is_correct": is_success,
            "raw_output": raw[:250] + ("..." if len(raw) > 250 else ""),
            "diagnosis": diagnosis,
        }

    return {
        "correct_cases": [_format_case(p, True) for p in correct_samples],
        "failure_cases": [_format_case(p, False) for p in failed_samples],
    }
