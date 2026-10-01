"""Canonical paths for thesis experiments. All new outputs live under results/thesis/."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data" / "data"
VMMU_METADATA_DIR = BASE_DIR / "VMMU" / "dataset" / "metadata"

RESULTS_DIR = BASE_DIR / "results" / "thesis"
SETS_DIR = RESULTS_DIR / "sets"
VARIANTS_DIR = RESULTS_DIR / "variants"
RUNS_DIR = RESULTS_DIR / "runs"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

# Existing artifacts (read-only inputs; never overwritten)
BASELINE_THINKING_PREDICTIONS = BASE_DIR / "results" / "w3_qwen3vl_baseline_thinking" / "predictions.jsonl"
BASELINE_INSTRUCT_PREDICTIONS = BASE_DIR / "results" / "w3_qwen3vl_baseline" / "predictions_rescored.jsonl"
GEMINI_FLASH_PREDICTIONS = BASE_DIR / "results" / "frontier" / "gemini-3.8-flash" / "predictions.jsonl"
FAILURE_UNIVERSE = BASE_DIR / "diagnosis" / "data" / "failure_universe.jsonl"
VISUAL_TAGS_CACHE = BASE_DIR / "diagnosis" / "data" / "visual_tags_cache.json"
P2_PILOT_RESULTS = BASE_DIR / "diagnosis" / "probes" / "pilot_p2_results.jsonl"
GOLD_ANNOTATIONS = BASE_DIR / "diagnosis" / "annotations" / "gold_annotation_sheet_annotated.csv"

MODELS_CONFIG = BASE_DIR / "configs" / "thesis_models.yaml"
