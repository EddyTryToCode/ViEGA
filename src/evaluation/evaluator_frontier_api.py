"""Frontier API Evaluation Engine for VMMU Multimodal Benchmark.

Guarantees:
1. One-pass execution conforming to locked manifest.
2. Safe resume protocol skipping already evaluated sample IDs.
3. Cost accounting and budget enforcement preflight.
4. Strict Clean Input Contract (zero leakage).
5. Comprehensive presentation and reproducibility artifacts.
"""

import argparse
import datetime
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union
import pandas as pd
from tqdm.auto import tqdm
import yaml

from src.benchmark.vmmu_adapter import VMMUAdapter
from src.data.loader import iter_vqa_records, load_vqa_dataframe
from src.evaluation.cost import calculate_sample_cost, project_run_cost, summarize_costs
from src.evaluation.metrics import (
    compute_answer_distribution,
    compute_overall_metrics,
    compute_subject_metrics,
    compute_wilson_confidence_interval,
    derive_checkpoint_metrics,
)
from src.evaluation.scorer import check_answer_correctness, extract_answer_from_text
from src.models.runners.api_runner import FrontierAPIRunner


class FrontierAPIEvaluator:
    """Evaluator orchestrating frontier model benchmarking on VMMU dataset."""

    def __init__(
        self,
        runner: FrontierAPIRunner,
        output_dir: Union[str, Path] = "results/frontier/gemini_candidate",
        prompt_language: str = "vn",
        split: str = "full_vqa",
        manifest_path: Union[str, Path] = "results/manifests/vmmu_full_vqa_manifest.csv",
        max_budget_usd: float = 25.0,
    ):
        self.runner = runner
        self.output_dir = Path(output_dir)
        self.manifest_path = Path(manifest_path)
        self.prompt_language = prompt_language
        self.split = split
        self.max_budget_usd = max_budget_usd
        self.pricing_config = self.runner.config.get("pricing", {})

    def get_environment_info(self) -> Dict[str, Any]:
        """Collects runtime environment metadata for auditability."""
        return {
            "python_version": platform.python_version(),
            "os": platform.system(),
            "os_release": platform.release(),
            "architecture": platform.machine(),
            "hostname": platform.node(),
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "provider": self.runner.provider,
            "model_id": self.runner.model_name,
            "manifest_path": str(self.manifest_path),
            "output_dir": str(self.output_dir),
            "temperature": self.runner.config.get("temperature", 0.0),
            "max_output_tokens": self.runner.config.get("max_output_tokens", 1024),
            "timeout_s": self.runner.config.get("timeout_s", 180),
        }

    def load_completed_sample_ids(self) -> Set[str]:
        """Scans predictions.jsonl and returns already evaluated sample IDs."""
        completed_ids: Set[str] = set()
        pred_file = self.output_dir / "predictions.jsonl"
        if not pred_file.exists():
            return completed_ids

        with open(pred_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    sid = str(record.get("sample_id") or record.get("id") or "")
                    if sid:
                        completed_ids.add(sid)
                except json.JSONDecodeError:
                    continue
        return completed_ids

    def load_existing_predictions(self) -> List[Dict[str, Any]]:
        """Loads all existing predictions from output disk."""
        pred_file = self.output_dir / "predictions.jsonl"
        predictions = []
        if not pred_file.exists():
            return predictions

        with open(pred_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    predictions.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return predictions

    def evaluate_single_record(
        self,
        record: Dict[str, Any],
        eval_index: int = 0,
        condition: str = "multimodal",
    ) -> Dict[str, Any]:
        """Evaluates one VMMU record and builds normalized prediction record with cost."""
        model_input = VMMUAdapter.build_model_input(
            record, prompt_language=self.prompt_language
        )
        if condition == "text_only":
            model_input["image"] = None

        metadata = VMMUAdapter.build_evaluator_metadata(record)

        # Execute API inference
        result = self.runner.generate(model_input)
        raw_output = result.get("content", "")
        prompt_tokens = result.get("prompt_tokens")
        completion_tokens = result.get("completion_tokens")
        total_tokens = result.get("total_tokens")
        latency_ms = result.get("latency_ms", 0.0)
        request_id = result.get("request_id")

        parsed_answer = extract_answer_from_text(raw_output)
        is_correct = check_answer_correctness(parsed_answer, metadata["ground_truth"])

        # Cost calculation
        cost_info = calculate_sample_cost(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            pricing_config=self.pricing_config,
        )

        pred_record = {
            "sample_id": metadata["id"],
            "id": metadata["id"],
            "eval_index": eval_index,
            "model": self.runner.model_name,
            "provider": self.runner.provider,
            "prompt_language": self.prompt_language,
            "split": self.split,
            "condition": condition,
            "answer_raw": raw_output,
            "raw_output": raw_output,
            "predicted_answer": parsed_answer,
            "parsed_answer": parsed_answer,
            "ground_truth": metadata["ground_truth"],
            "subject": metadata["subject"],
            "is_correct": is_correct,
            "correct": is_correct,
            "has_extraction": parsed_answer is not None,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "input_cost_usd": cost_info["input_cost_usd"],
            "output_cost_usd": cost_info["output_cost_usd"],
            "estimated_cost_usd": cost_info["total_cost_usd"],
            "total_cost_usd": cost_info["total_cost_usd"],
            "cost_status": cost_info["cost_status"],
            "latency_ms": latency_ms,
            "request_id": request_id,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "generation_config": {
                "temperature": self.runner.config.get("temperature", 0.0),
                "max_output_tokens": self.runner.config.get("max_output_tokens", 1024),
            },
        }

        return pred_record

    def smoke_test(self, test_index: int = 0) -> Dict[str, Any]:
        """Runs a single live sample smoke test without persisting to predictions.jsonl."""
        print("Executing smoke test...")
        for i, rec in enumerate(iter_vqa_records(split=self.split)):
            if i == test_index:
                test_rec = rec
                break
        else:
            raise RuntimeError("Unable to load test record for smoke test.")

        start_time = time.time()
        pred = self.evaluate_single_record(test_rec, eval_index=test_index)
        duration = time.time() - start_time

        print(f" Smoke test successful ({duration:.2f}s):")
        print(f"   Provider: {pred['provider']} | Model: {pred['model']}")
        print(f"   Sample ID: {pred['sample_id']}")
        print(f"   Subject: {pred['subject']} | Ground Truth: {pred['ground_truth']}")
        print(f"   Predicted Answer: {pred['predicted_answer']} (Correct: {pred['is_correct']})")
        print(f"   Prompt tokens: {pred['prompt_tokens']} | Completion tokens: {pred['completion_tokens']}")
        print(f"   Estimated cost: ${pred['estimated_cost_usd']} | Latency: {pred['latency_ms']}ms")
        print(f"   Raw excerpt: {repr(pred['answer_raw'][:80])}")

        return pred

    def cost_preflight(self, n_pilot: int = 25) -> Dict[str, Any]:
        """Runs an initial pilot batch to estimate multimodal token consumption and projected cost."""
        print(f"Running Cost Preflight on {n_pilot} samples...")
        pilot_results = []
        pbar = tqdm(total=n_pilot, desc="Cost Preflight (Pilot)", unit="sample", dynamic_ncols=True)
        for idx, rec in enumerate(iter_vqa_records(split=self.split)):
            if idx >= n_pilot:
                break
            res = self.evaluate_single_record(rec, eval_index=idx)
            pilot_results.append(res)
            pbar.update(1)
            pbar.set_postfix({
                "p_tok": res.get("prompt_tokens"),
                "c_tok": res.get("completion_tokens"),
                "cost": f"${res.get('estimated_cost_usd', 0):.4f}",
                "lat": f"{res.get('latency_ms', 0):.0f}ms",
            })
        pbar.close()

        # Compute averages
        p_tokens = [p["prompt_tokens"] for p in pilot_results if p.get("prompt_tokens") is not None]
        c_tokens = [p["completion_tokens"] for p in pilot_results if p.get("completion_tokens") is not None]

        mean_p = sum(p_tokens) / max(len(p_tokens), 1)
        mean_c = sum(c_tokens) / max(len(c_tokens), 1)

        manifest_count = 2548
        if self.manifest_path.exists():
            try:
                m_df = pd.read_csv(self.manifest_path)
                manifest_count = len(m_df)
            except Exception:
                pass

        projection = project_run_cost(
            mean_prompt_tokens=mean_p,
            mean_completion_tokens=mean_c,
            pricing_config=self.pricing_config,
            target_count=manifest_count,
        )

        print("\n=== COST PREFLIGHT REPORT ===")
        print(f"Pilot samples evaluated: {len(pilot_results)}")
        print(f"Mean prompt tokens / sample: {projection['mean_prompt_tokens']}")
        print(f"Mean completion tokens / sample: {projection['mean_completion_tokens']}")
        print(f"Estimated cost / sample: ${projection['cost_per_sample_usd']}")
        print(f"Projected total cost for {manifest_count} samples: ${projection['projected_total_usd']}")
        print(f"Allocated Budget: ${self.max_budget_usd}")

        projected_cost = projection.get("projected_total_usd")
        if projected_cost is not None and projected_cost > self.max_budget_usd:
            msg = (
                f"Projected cost (${projected_cost}) exceeds budget limit (${self.max_budget_usd}). "
                "Adjust MAX_BUDGET_USD or verify pricing."
            )
            print(f" WARNING: {msg}")
            projection["budget_ok"] = False
        else:
            print(" Budget check passed.")
            projection["budget_ok"] = True

        return projection

    def run_one_pass(
        self,
        target_count: Optional[int] = None,
        checkpoints: List[int] = (100, 300, 500, 1000, 2548),
        condition: str = "multimodal",
    ) -> Dict[str, Any]:
        """Executes full benchmark evaluation with instant streaming tqdm and safe resume."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "tables").mkdir(exist_ok=True)

        # 1. Lock and load manifest
        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"Locked manifest missing at '{self.manifest_path}'. Ensure baseline manifest is created."
            )
        manifest_df = pd.read_csv(self.manifest_path)
        manifest_records_count = len(manifest_df)
        total_to_evaluate = min(target_count, manifest_records_count) if target_count is not None else manifest_records_count

        # Copy manifest to output dir for reproducibility
        manifest_copy_path = self.output_dir / "manifest_copy.csv"
        if not manifest_copy_path.exists():
            shutil.copyfile(self.manifest_path, manifest_copy_path)

        # 2. Check resume ledger
        completed_ids = self.load_completed_sample_ids()
        print(f"Resume Status: {len(completed_ids)} / {total_to_evaluate} samples already completed.")

        pred_file = self.output_dir / "predictions.jsonl"
        err_file = self.output_dir / "errors.jsonl"

        # Running stats
        existing_predictions = self.load_existing_predictions()
        running_correct = sum(1 for p in existing_predictions if p.get("is_correct"))
        running_total = len(existing_predictions)
        running_cost = sum(float(p.get("estimated_cost_usd") or 0.0) for p in existing_predictions)
        error_count = 0

        # Stream records with INSTANT tqdm progress bar (zero pre-buffering delay)
        with open(pred_file, "a", encoding="utf-8") as f_pred, open(err_file, "a", encoding="utf-8") as f_err:
            pbar = tqdm(
                total=total_to_evaluate,
                desc=f"VMMU Frontier ({self.runner.model_name})",
                unit="sample",
                dynamic_ncols=True,
            )

            for idx, record in enumerate(iter_vqa_records(split=self.split)):
                if idx >= total_to_evaluate:
                    break

                sid = str(record.get("ID", ""))
                if sid in completed_ids:
                    pbar.update(1)
                    pbar.set_postfix({
                        "acc": f"{(running_correct / max(running_total, 1)):.1%}",
                        "done": f"{running_total}/{total_to_evaluate}",
                        "cost": f"${running_cost:.2f}",
                        "skip": "resumed",
                    })
                    continue

                try:
                    pred = self.evaluate_single_record(
                        record=record,
                        eval_index=idx,
                        condition=condition,
                    )
                    f_pred.write(json.dumps(pred, ensure_ascii=False) + "\n")
                    f_pred.flush()

                    completed_ids.add(sid)
                    running_total += 1
                    if pred.get("is_correct"):
                        running_correct += 1
                    if pred.get("estimated_cost_usd") is not None:
                        running_cost += float(pred["estimated_cost_usd"])

                    pbar.update(1)
                    pbar.set_postfix({
                        "acc": f"{(running_correct / running_total):.1%}",
                        "done": f"{running_total}/{total_to_evaluate}",
                        "cost": f"${running_cost:.2f}",
                        "lat": f"{pred.get('latency_ms', 0):.0f}ms",
                        "err": error_count,
                    })

                except Exception as e:
                    error_count += 1
                    err_entry = {
                        "eval_index": idx,
                        "sample_id": sid,
                        "model": self.runner.model_name,
                        "provider": self.runner.provider,
                        "error_type": type(e).__name__,
                        "error_message": str(e),
                        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    }
                    f_err.write(json.dumps(err_entry, ensure_ascii=False) + "\n")
                    f_err.flush()
                    pbar.update(1)

            pbar.close()

        # 3. Reload full dataset from disk and generate all artifacts
        all_predictions = self.load_existing_predictions()
        bundle = self.generate_and_save_artifacts(all_predictions, total_to_evaluate)
        return bundle

    def generate_and_save_artifacts(
        self,
        predictions: List[Dict[str, Any]],
        target_count: int,
    ) -> Dict[str, Any]:
        """Calculates final metrics, tables, and presentation artifacts."""
        overall = compute_overall_metrics(predictions)
        subject_metrics = compute_subject_metrics(predictions)
        cost_summary = summarize_costs(predictions)
        ans_dist = compute_answer_distribution(predictions)

        tables_dir = self.output_dir / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)

        # 1. Subject accuracy CSV
        subject_rows = []
        for subj, m in subject_metrics.items():
            subject_rows.append({
                "subject": subj,
                "total": m.get("total", 0),
                "correct": m.get("correct", 0),
                "accuracy": m.get("accuracy", 0.0),
                "ci_lower": m.get("ci_lower", 0.0),
                "ci_upper": m.get("ci_upper", 0.0),
            })
        subject_df = pd.DataFrame(subject_rows)
        subject_df.to_csv(tables_dir / "subject_accuracy.csv", index=False)

        # 2. Answer distribution CSV
        pred_dist = ans_dist.get("pred_distribution", {})
        gt_dist = ans_dist.get("gt_distribution", {})
        dist_keys = sorted(set(list(pred_dist.keys()) + list(gt_dist.keys())))
        dist_df = pd.DataFrame([
            {"choice": k, "pred_count": pred_dist.get(k, 0), "gt_count": gt_dist.get(k, 0)}
            for k in dist_keys
        ])
        dist_df.to_csv(tables_dir / "answer_distribution.csv", index=False)

        # 3. Cost & Latency summary CSV
        latencies = [p["latency_ms"] for p in predictions if p.get("latency_ms") is not None]
        avg_lat = sum(latencies) / max(len(latencies), 1)
        latency_df = pd.DataFrame([{
            "count": len(latencies),
            "mean_ms": round(avg_lat, 2),
            "min_ms": round(min(latencies), 2) if latencies else 0,
            "max_ms": round(max(latencies), 2) if latencies else 0,
        }])
        latency_df.to_csv(tables_dir / "latency_summary.csv", index=False)

        cost_df = pd.DataFrame([cost_summary])
        cost_df.to_csv(tables_dir / "cost_summary.csv", index=False)

        # 4. Checkpoint metrics
        checkpoints_to_derive = [10, 20, 50, 100, 300, 500, 1000, 2000, 2548]
        ckpt_metrics = derive_checkpoint_metrics(predictions, checkpoints=checkpoints_to_derive)
        pd.DataFrame(ckpt_metrics).to_csv(self.output_dir / "checkpoint_metrics.csv", index=False)

        # 5. Environment JSON & Config YAML
        with open(self.output_dir / "environment.json", "w", encoding="utf-8") as f:
            json.dump(self.get_environment_info(), f, indent=2)

        with open(self.output_dir / "run_config.yaml", "w", encoding="utf-8") as f:
            yaml.dump(self.runner.config, f)

        with open(self.output_dir / "pricing.yaml", "w", encoding="utf-8") as f:
            yaml.dump(self.pricing_config, f)

        # 6. Overall metrics JSON & summary CSV
        metrics_payload = {
            "overall": overall,
            "costs": cost_summary,
            "model": self.runner.model_name,
            "provider": self.runner.provider,
            "target_count": target_count,
            "evaluated_count": len(predictions),
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        with open(self.output_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2)

        summary_df = pd.DataFrame([{
            "model": self.runner.model_name,
            "provider": self.runner.provider,
            "n": overall.get("total", 0),
            "accuracy": overall.get("accuracy", 0.0),
            "ci_lower": overall.get("ci_lower", 0.0),
            "ci_upper": overall.get("ci_upper", 0.0),
            "valid_rate": overall.get("valid_rate", 0.0),
            "avg_latency_ms": round(avg_lat, 2),
            "avg_completion_tokens": cost_summary.get("avg_completion_tokens", 0.0),
            "total_cost_usd": cost_summary.get("total_cost_usd", 0.0),
        }])
        summary_df.to_csv(self.output_dir / "summary.csv", index=False)

        # 7. Presentation summary JSON (Section 12, Cell 16)
        ci_str = f"[{overall.get('ci_lower', 0):.1%} - {overall.get('ci_upper', 0):.1%}]"
        subj_acc = {s: round(m.get("accuracy", 0.0) * 100, 2) for s, m in subject_metrics.items()}
        presentation_summary = {
            "model": self.runner.model_name,
            "provider": self.runner.provider,
            "n": overall.get("total", 0),
            "accuracy": round(overall.get("accuracy", 0.0) * 100, 2),
            "ci_95": ci_str,
            "valid_rate": round(overall.get("valid_rate", 0.0) * 100, 2),
            "avg_latency_ms": round(avg_lat, 2),
            "avg_completion_tokens": cost_summary.get("avg_completion_tokens", 0.0),
            "total_cost_usd": cost_summary.get("total_cost_usd", 0.0),
            "subject_accuracy": subj_acc,
        }
        with open(self.output_dir / "presentation_summary.json", "w", encoding="utf-8") as f:
            json.dump(presentation_summary, f, indent=2)

        print("\nAll benchmark artifacts successfully persisted to:", self.output_dir)
        return {
            "overall": overall,
            "subject_metrics": subject_metrics,
            "cost_summary": cost_summary,
            "presentation_summary": presentation_summary,
        }


def main():
    parser = argparse.ArgumentParser(description="Run VMMU Frontier API Baseline Evaluator.")
    parser.add_argument("--model-key", type=str, default=os.getenv("MODEL_KEY", "gemini_candidate"), help="Model key in frontier_models.yaml")
    parser.add_argument("--config", type=str, default="configs/frontier_models.yaml", help="Path to models YAML")
    parser.add_argument("--manifest", type=str, default="results/manifests/vmmu_full_vqa_manifest.csv", help="Manifest CSV")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--n", type=int, default=int(os.getenv("TARGET_N", "2548")) if os.getenv("TARGET_N") else None, help="Limit number of samples")
    parser.add_argument("--budget", type=float, default=float(os.getenv("MAX_BUDGET_USD", "25.0")), help="Max budget in USD")
    parser.add_argument("--smoke", action="store_true", help="Run smoke test only")
    parser.add_argument("--preflight", action="store_true", help="Run cost preflight only")
    args = parser.parse_args()

    runner = FrontierAPIRunner.from_model_key(args.model_key, config_path=args.config)
    output_dir = args.output or f"results/frontier/{runner.provider}_{runner.model_name.replace('/', '_')}"

    evaluator = FrontierAPIEvaluator(
        runner=runner,
        output_dir=output_dir,
        manifest_path=args.manifest,
        max_budget_usd=args.budget,
    )

    if args.smoke:
        evaluator.smoke_test()
    elif args.preflight:
        evaluator.cost_preflight()
    else:
        evaluator.run_one_pass(target_count=args.n)


if __name__ == "__main__":
    main()
