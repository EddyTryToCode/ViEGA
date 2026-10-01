"""Evaluation metrics computation for VMMU benchmark reproducing official logic, confidence intervals, and cumulative checkpoints."""

import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd


def compute_wilson_confidence_interval(
    correct: int,
    total: int,
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """Computes the Wilson score interval for a binomial proportion.
    
    Provides accurate coverage even for small sample sizes or extreme proportions.
    """
    if total == 0:
        return (0.0, 0.0)

    # For 95% confidence, z ~ 1.95996
    z = 1.95996 if abs(confidence - 0.95) < 1e-4 else 2.57583 if abs(confidence - 0.99) < 1e-4 else 1.64485
    p = correct / total

    denominator = 1.0 + (z ** 2) / total
    center = (p + (z ** 2) / (2 * total)) / denominator
    margin = (z / denominator) * math.sqrt((p * (1 - p) / total) + (z ** 2) / (4 * (total ** 2)))

    ci_lower = max(0.0, center - margin)
    ci_upper = min(1.0, center + margin)

    return (round(ci_lower, 4), round(ci_upper, 4))


def compute_overall_metrics(predictions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes comprehensive overall metrics from a list of prediction records.
    
    Includes accuracy, validity rate, Wilson 95% CI, latency statistics, and token throughput.
    """
    total = len(predictions)
    if total == 0:
        return {
            "total_samples": 0,
            "correct_count": 0,
            "accuracy": 0.0,
            "ci_95_lower": 0.0,
            "ci_95_upper": 0.0,
            "ci_95_str": "[0.0%, 0.0%]",
            "valid_count": 0,
            "valid_rate": 0.0,
            "invalid_count": 0,
            "invalid_rate": 0.0,
            "avg_latency_ms": 0.0,
            "avg_prompt_tokens": 0.0,
            "avg_completion_tokens": 0.0,
            "avg_total_tokens": 0.0,
            "throughput_tokens_per_sec": 0.0,
            "throughput_samples_per_sec": 0.0,
        }

    correct_count = sum(1 for p in predictions if p.get("is_correct") or p.get("correct"))
    valid_count = sum(1 for p in predictions if p.get("has_extraction"))
    invalid_count = total - valid_count

    acc = correct_count / total
    ci_lower, ci_upper = compute_wilson_confidence_interval(correct_count, total, 0.95)

    total_latency_ms = sum((p.get("latency_ms") or 0.0) for p in predictions)
    total_prompt_tokens = sum((p.get("prompt_tokens") or 0) for p in predictions)
    total_completion_tokens = sum((p.get("completion_tokens") or 0) for p in predictions)
    total_tokens = sum((p.get("total_tokens") or 0) for p in predictions)

    total_time_sec = total_latency_ms / 1000.0 if total_latency_ms > 0 else 0.0

    return {
        "total_samples": total,
        "correct_count": correct_count,
        "accuracy": round(acc, 4),
        "ci_95_lower": ci_lower,
        "ci_95_upper": ci_upper,
        "ci_95_str": f"[{ci_lower * 100:.1f}%, {ci_upper * 100:.1f}%]",
        "valid_count": valid_count,
        "valid_rate": round(valid_count / total, 4),
        "invalid_count": invalid_count,
        "invalid_rate": round(invalid_count / total, 4),
        "avg_latency_ms": round(total_latency_ms / total, 2),
        "avg_prompt_tokens": round(total_prompt_tokens / total, 1),
        "avg_completion_tokens": round(total_completion_tokens / total, 1),
        "avg_total_tokens": round(total_tokens / total, 1),
        "throughput_tokens_per_sec": (
            round(total_completion_tokens / total_time_sec, 2) if total_time_sec > 0 else 0.0
        ),
        "throughput_samples_per_sec": (
            round(total / total_time_sec, 2) if total_time_sec > 0 else 0.0
        ),
    }


def compute_subject_metrics(predictions: List[Dict[str, Any]]) -> pd.DataFrame:
    """Computes per-subject accuracy, sample count, and efficiency metrics.
    
    IMPORTANT: As explicitly specified in the research plan, the returned DataFrame 
    is sorted by accuracy descending (not alphabetically).
    """
    subject_groups = defaultdict(list)
    for p in predictions:
        subj = p.get("subject", "Unknown") or "Unknown"
        subject_groups[subj].append(p)

    rows = []
    for subj, preds in subject_groups.items():
        n = len(preds)
        correct = sum(1 for p in preds if p.get("is_correct") or p.get("correct"))
        valid = sum(1 for p in preds if p.get("has_extraction"))
        acc = correct / n if n > 0 else 0.0
        ci_lower, ci_upper = compute_wilson_confidence_interval(correct, n, 0.95)
        valid_rate = valid / n if n > 0 else 0.0
        avg_lat = sum((p.get("latency_ms") or 0.0) for p in preds) / n if n > 0 else 0.0
        avg_tok = sum((p.get("completion_tokens") or 0) for p in preds) / n if n > 0 else 0.0

        rows.append({
            "subject": subj,
            "N": n,
            "correct": correct,
            "accuracy": round(acc, 4),
            "ci_95_str": f"[{ci_lower * 100:.1f}%, {ci_upper * 100:.1f}%]",
            "valid_rate": round(valid_rate, 4),
            "avg_latency_ms": round(avg_lat, 2),
            "avg_completion_tokens": round(avg_tok, 1),
        })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(by="accuracy", ascending=False).reset_index(drop=True)
    return df


def compute_answer_distribution(predictions: List[Dict[str, Any]]) -> pd.DataFrame:
    """Computes Ground Truth vs Model Prediction distribution across options A, B, C, D, and Other.
    
    Used to detect systematic answer-position biases.
    """
    total = len(predictions)
    if total == 0:
        return pd.DataFrame()

    standard_choices = ["A", "B", "C", "D"]
    gt_counts = Counter()
    pred_counts = Counter()

    for p in predictions:
        gt = str(p.get("ground_truth", "")).strip().upper()
        pred = str(p.get("parsed_answer", "")).strip().upper() if p.get("parsed_answer") else "INVALID"

        gt_counts[gt if gt in standard_choices else "Other"] += 1
        pred_counts[pred if pred in standard_choices else ("Invalid" if pred == "INVALID" else "Other")] += 1

    categories = standard_choices + ["Other", "Invalid"]
    rows = []
    for cat in categories:
        gt_c = gt_counts.get(cat, 0)
        pred_c = pred_counts.get(cat, 0)
        rows.append({
            "choice": cat,
            "ground_truth_count": gt_c,
            "ground_truth_pct": round(gt_c / total * 100.0, 2),
            "prediction_count": pred_c,
            "prediction_pct": round(pred_c / total * 100.0, 2),
            "delta_pct": round((pred_c - gt_c) / total * 100.0, 2),
        })

    return pd.DataFrame(rows)


def derive_checkpoint_metrics(
    predictions: List[Dict[str, Any]],
    checkpoints: List[int] = (5, 20, 50, 100, 300, 500, 1000, 2548),
) -> pd.DataFrame:
    """Derives cumulative evaluation checkpoints offline from an already-completed prediction sequence.
    
    Crucial Rule from W3_02_FULL_BASELINE_ONE_PASS_PLAN Section 8:
    Do NOT rerun the model for checkpoint statistics. Take prefixes of the saved prediction sequence.
    """
    total_available = len(predictions)
    rows = []

    for n in checkpoints:
        curr_n = min(n, total_available)
        if curr_n == 0:
            continue
        subset = predictions[:curr_n]
        m = compute_overall_metrics(subset)

        rows.append({
            "N": curr_n,
            "accuracy": m["accuracy"],
            "accuracy_pct": f"{m['accuracy'] * 100:.2f}%",
            "ci_95": m["ci_95_str"],
            "ci_lower": m["ci_95_lower"],
            "ci_upper": m["ci_95_upper"],
            "valid_rate": f"{m['valid_rate'] * 100:.2f}%",
            "avg_latency_ms": m["avg_latency_ms"],
            "avg_completion_tokens": m["avg_completion_tokens"],
            "throughput_tok_s": m["throughput_tokens_per_sec"],
        })

        if curr_n == total_available:
            break

    df = pd.DataFrame(rows)
    # Remove potential duplicate rows if N clamped to total_available multiple times
    if not df.empty:
        df = df.drop_duplicates(subset=["N"]).reset_index(drop=True)
    return df
