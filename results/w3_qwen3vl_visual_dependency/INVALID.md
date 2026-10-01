# INVALID — do not report

This "text-only control" (Qwen3-VL-8B-**Instruct**, 2,548 items, 0% accuracy) is not a valid control.
In VMMU the question text lives inside the image, so removing the image leaves only the answer-format
instruction; the model echoes the example `{Z}` (4 output tokens). Kept for transparency only.

Replacement: condition **C4** (question text from VMMU's human variants or validated auto variants,
no image) in `src/thesis/` — see `docs/analysis_plan_prereg.md`. Ledger: `results/thesis/baseline_ledger.csv`.
