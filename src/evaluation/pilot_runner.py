"""Pilot evaluation runner executing 1 -> 5 -> 20 -> 50 sample benchmarks."""

import json
from pathlib import Path
from typing import Any, Dict, List
import sys

from src.benchmark.vmmu_adapter import VMMUAdapter
from src.evaluation.scorer import extract_answer_from_text, check_answer_correctness, calculate_rates_by_subject
from src.models.runners.qwen_runner import Qwen3VLRunner


def run_pilot(max_samples: int = 50, mode: str = "auto") -> Dict[str, Any]:
    project_root = Path(__file__).resolve().parent.parent.parent
    metadata_file = project_root / "VMMU" / "dataset" / "metadata" / "full_vqa.json"
    output_dir = project_root / "results" / "w3_baseline_pilot"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(metadata_file, "r", encoding="utf-8") as f:
        full_data = json.load(f)

    runner = Qwen3VLRunner(mode=mode)
    pilot_subset = full_data[:max_samples]

    raw_predictions_path = output_dir / "raw_predictions.jsonl"
    parsed_predictions_path = output_dir / "parsed_predictions.json"
    scores_path = output_dir / "scores.json"

    records = []
    with open(raw_predictions_path, "w", encoding="utf-8") as raw_f:
        for idx, item in enumerate(pilot_subset):
            # 1. Build clean model input (prevent leakage)
            model_input = VMMUAdapter.build_model_input(item, prompt_language="vn")
            meta = VMMUAdapter.build_evaluator_metadata(item)

            # 2. Invoke runner
            raw_output = runner.generate(model_input)

            # 3. Parse answer
            parsed_ans = extract_answer_from_text(raw_output)
            is_corr = check_answer_correctness(parsed_ans, meta["ground_truth"])

            # 4. Formulate standardized prediction record
            pred_record = VMMUAdapter.create_prediction_record(
                sample_id=meta["id"],
                model_name=runner.model_name,
                prompt_language="vn",
                raw_output=raw_output,
                parsed_answer=parsed_ans,
                ground_truth=meta["ground_truth"],
                subject=meta["subject"],
                is_correct=is_corr,
            )
            records.append(pred_record)

            # Save raw prediction line
            raw_f.write(json.dumps({
                "id": meta["id"],
                "raw_output": raw_output,
                "parsed_answer": parsed_ans,
                "ground_truth": meta["ground_truth"],
            }, ensure_ascii=False) + "\n")

    # 5. Compute scores
    scores = calculate_rates_by_subject(records)

    with open(parsed_predictions_path, "w", encoding="utf-8") as pf:
        json.dump(records, pf, ensure_ascii=False, indent=2)

    with open(scores_path, "w", encoding="utf-8") as sf:
        json.dump(scores, sf, ensure_ascii=False, indent=2)

    print(f"Pilot evaluation ({len(records)} samples) completed successfully.")
    print(f"Scores summary: {scores.get('OVERALL', {})}")
    return scores


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    run_pilot(max_samples=n)
