"""Analysis package for baseline performance and diagnostic studies."""

from src.analysis.baseline import (
    generate_accuracy_by_subject_chart,
    generate_cumulative_accuracy_curve,
    generate_cumulative_latency_curve,
    generate_cumulative_token_curve,
    generate_gt_vs_pred_distribution_chart,
    generate_multimodal_vs_textonly_chart,
    load_predictions,
)
from src.analysis.diagnostics import (
    build_failure_taxonomy,
    classify_invalid_outputs,
    generate_failure_gallery,
    generate_failure_taxonomy_chart,
    generate_invalid_output_chart,
)

__all__ = [
    "load_predictions",
    "generate_accuracy_by_subject_chart",
    "generate_gt_vs_pred_distribution_chart",
    "generate_cumulative_accuracy_curve",
    "generate_cumulative_latency_curve",
    "generate_cumulative_token_curve",
    "generate_multimodal_vs_textonly_chart",
    "classify_invalid_outputs",
    "generate_invalid_output_chart",
    "build_failure_taxonomy",
    "generate_failure_taxonomy_chart",
    "generate_failure_gallery",
]
