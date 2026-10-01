"""Evaluation and scoring modules for VMMU benchmark."""

from src.evaluation.cost import (
    calculate_sample_cost,
    project_run_cost,
    summarize_costs,
)
from src.evaluation.evaluator import VMMUEvaluator
from src.evaluation.evaluator_frontier_api import FrontierAPIEvaluator
from src.evaluation.metrics import (
    compute_answer_distribution,
    compute_overall_metrics,
    compute_subject_metrics,
    compute_wilson_confidence_interval,
    derive_checkpoint_metrics,
)
from src.evaluation.scorer import (
    calculate_rates_by_subject,
    check_answer_correctness,
    extract_answer_from_text,
    normalize_answer,
)

__all__ = [
    "VMMUEvaluator",
    "FrontierAPIEvaluator",
    "calculate_sample_cost",
    "project_run_cost",
    "summarize_costs",
    "compute_overall_metrics",
    "compute_subject_metrics",
    "compute_answer_distribution",
    "compute_wilson_confidence_interval",
    "derive_checkpoint_metrics",
    "extract_answer_from_text",
    "normalize_answer",
    "check_answer_correctness",
    "calculate_rates_by_subject",
]
