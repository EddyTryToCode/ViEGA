"""Comprehensive VMMU evaluation runner conforming to One-Pass Execution, Manifest Locking, and Resume Protocol."""

import datetime
import json
import os
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union
import pandas as pd
from tqdm.auto import tqdm

from src.benchmark.vmmu_adapter import VMMUAdapter
from src.data.loader import iter_vqa_records, load_vqa_dataframe
from src.evaluation.metrics import (
    compute_answer_distribution,
    compute_overall_metrics,
    compute_subject_metrics,
    derive_checkpoint_metrics,
)
from src.evaluation.scorer import check_answer_correctness, extract_answer_from_text
from src.models.runners.qwen25vl32b_runner import Qwen25VL32BRunner


class VMMUEvaluatorQwen25VL32B:
    """Core evaluation engine for VMMU multimodal benchmark.
    
    Guarantees:
    1. One-Pass Run: Evaluates all manifest samples sequentially with incremental disk flush.
    2. Resume Support: Skips already completed sample IDs on kernel restart or transient crash.
    3. Manifest Locking: Ensures all experiments (baseline, text-only, agent) share exact sample order.
    4. Clean Input Contract: Zero leakage (ID, image_path, ground_truth isolated from model).
    5. Offline Checkpoint Derivation: Derives cumulative evaluation curves without re-inference.
    """

    def __init__(
        self,
        runner: Optional[Qwen25VL32BRunner] = None,
        output_dir: Union[str, Path] = "results/w3_qwen25vl32b_baseline",
        prompt_language: str = "vn",
        split: str = "full_vqa",
        manifest_path: Union[str, Path] = "results/manifests/vmmu_full_vqa_manifest.csv",
    ):
        self.runner = runner or Qwen25VL32BRunner()
        self.output_dir = Path(output_dir)
        if self.output_dir.resolve().name == "w3_qwen3vl_baseline":
            raise ValueError("Safety stop: refusing to write Qwen2.5-VL-32B results into the Qwen3-VL-8B output directory.")
        self.manifest_path = Path(manifest_path)
        self.prompt_language = prompt_language
        self.split = split
        self.predictions: List[Dict[str, Any]] = []

    def get_environment_info(self) -> Dict[str, Any]:
        """Collects environment, OS, and GPU hardware metadata."""
        env_info = {
            "timestamp": datetime.datetime.now().isoformat(),
            "python_version": platform.python_version(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cuda_available": False,
            "gpu_name": None,
            "gpu_memory_gb": None,
            "runner_mode": self.runner.mode,
            "runner_base_url": getattr(self.runner, "base_url", None),
            "research_model_name": getattr(self.runner, "model_name", None),
            "backend_model_id": getattr(self.runner, "backend_model_id", None),
        }

        try:
            import torch
            env_info["torch_version"] = torch.__version__
            env_info["cuda_available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                env_info["gpu_name"] = torch.cuda.get_device_name(0)
                env_info["gpu_memory_gb"] = round(
                    torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2
                )
        except ImportError:
            env_info["torch_version"] = None

        return env_info

    def create_or_load_manifest(self) -> pd.DataFrame:
        """Locks an evaluation manifest fixing sample order for every later experiment.
        
        Conforming to W3_02_FULL_BASELINE_ONE_PASS_PLAN Section 3.
        """
        if self.manifest_path.exists():
            return pd.read_csv(self.manifest_path)

        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Creating evaluation manifest at: {self.manifest_path}...")

        # Load metadata only from parquet to build manifest quickly
        df_meta = load_vqa_dataframe(
            split=self.split,
            columns=["ID", "subject", "multiple_question"],
        )

        manifest_rows = []
        for idx, row in df_meta.iterrows():
            manifest_rows.append({
                "eval_index": idx,
                "sample_id": str(row["ID"]),
                "subject": str(row.get("subject", "")),
                "multiple_question": bool(row.get("multiple_question", False)),
            })

        manifest_df = pd.DataFrame(manifest_rows)
        manifest_df.to_csv(self.manifest_path, index=False)
        print(f"Locked evaluation manifest with {len(manifest_df)} samples.")
        return manifest_df

    def load_completed_sample_ids(self) -> Set[str]:
        """Reads already completed sample IDs from predictions.jsonl for resume support."""
        pred_file = self.output_dir / "predictions.jsonl"
        completed_ids = set()
        if not pred_file.exists():
            return completed_ids

        with open(pred_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        record = json.loads(line)
                        sid = str(record.get("sample_id") or record.get("id"))
                        if sid:
                            completed_ids.add(sid)
                    except json.JSONDecodeError:
                        continue

        return completed_ids

    def load_existing_predictions(self) -> List[Dict[str, Any]]:
        """Loads all existing predictions from predictions.jsonl."""
        pred_file = self.output_dir / "predictions.jsonl"
        predictions = []
        if not pred_file.exists():
            return predictions

        with open(pred_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        predictions.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return predictions

    def evaluate_record(
        self,
        record: Dict[str, Any],
        condition: str = "multimodal",
    ) -> Dict[str, Any]:
        """Evaluates a single VMMU record upholding Clean Input Contract."""
        model_input = VMMUAdapter.build_model_input(
            record, prompt_language=self.prompt_language
        )

        if condition == "text_only":
            model_input["image"] = None

        metadata = VMMUAdapter.build_evaluator_metadata(record)

        result = self.runner.generate(model_input)
        raw_output = result.get("content", "")
        prompt_tokens = result.get("prompt_tokens", 0)
        completion_tokens = result.get("completion_tokens", 0)
        total_tokens = result.get("total_tokens", 0)
        latency_ms = result.get("latency_ms", 0.0)

        parsed_answer = extract_answer_from_text(raw_output)
        is_correct = check_answer_correctness(parsed_answer, metadata["ground_truth"])

        prediction_record = VMMUAdapter.create_prediction_record(
            sample_id=metadata["id"],
            model_name=self.runner.model_name,
            backend_model_id=getattr(self.runner, "backend_model_id", None),
            prompt_language=self.prompt_language,
            raw_output=raw_output,
            parsed_answer=parsed_answer,
            ground_truth=metadata["ground_truth"],
            subject=metadata["subject"],
            is_correct=is_correct,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            condition=condition,
            backend="llama.cpp" if self.runner.mode == "llama_cpp" else self.runner.mode,
        )

        return prediction_record

    def run_one_pass(
        self,
        limit: Optional[int] = None,
        condition: str = "multimodal",
        checkpoints: List[int] = (5, 20, 50, 100, 300, 500, 1000, 2548),
    ) -> Dict[str, Any]:
        """Executes one sequential pass over the benchmark with incremental persistence and resume capability.
        
        Conforming to W3_02_FULL_BASELINE_ONE_PASS_PLAN Section 4, 5, 6.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "tables").mkdir(exist_ok=True)
        (self.output_dir / "figures").mkdir(exist_ok=True)

        # 1. Lock and load manifest
        manifest_df = self.create_or_load_manifest()
        manifest_records_count = len(manifest_df)
        target_count = min(limit, manifest_records_count) if limit is not None else manifest_records_count

        # 2. Check resume ledger
        completed_ids = self.load_completed_sample_ids()
        print(f"Resume Status: {len(completed_ids)} / {target_count} samples already completed.")

        pred_file = self.output_dir / "predictions.jsonl"
        err_file = self.output_dir / "errors.jsonl"

        # Load parquet records matching target limit
        raw_records = []
        for i, rec in enumerate(iter_vqa_records(split=self.split)):
            raw_records.append(rec)
            if len(raw_records) >= target_count:
                break

        # Running tally for live tqdm postfix
        existing_predictions = self.load_existing_predictions()
        running_correct = sum(1 for p in existing_predictions if p.get("is_correct"))
        running_total = len(existing_predictions)
        running_latency_sum = sum((p.get("latency_ms") or 0.0) for p in existing_predictions)
        running_tokens_sum = sum((p.get("completion_tokens") or 0) for p in existing_predictions)
        error_count = 0

        # Process with tqdm progress bar
        with open(pred_file, "a", encoding="utf-8") as f_pred, open(err_file, "a", encoding="utf-8") as f_err:
            pbar = tqdm(
                raw_records,
                total=len(raw_records),
                desc="VMMU Qwen2.5-VL-32B Baseline",
                unit="sample",
            )

            for rec in pbar:
                sid = str(rec.get("ID"))
                if sid in completed_ids:
                    continue

                try:
                    pred_record = self.evaluate_record(rec, condition=condition)
                    f_pred.write(json.dumps(pred_record, ensure_ascii=False) + "\n")
                    f_pred.flush()

                    completed_ids.add(sid)
                    existing_predictions.append(pred_record)

                    running_total += 1
                    if pred_record.get("is_correct"):
                        running_correct += 1
                    running_latency_sum += (pred_record.get("latency_ms") or 0.0)
                    running_tokens_sum += (pred_record.get("completion_tokens") or 0)

                    acc_so_far = (running_correct / running_total) if running_total > 0 else 0.0
                    avg_lat = (running_latency_sum / running_total) if running_total > 0 else 0.0
                    avg_tok = (running_tokens_sum / running_total) if running_total > 0 else 0.0

                    pbar.set_postfix({
                        "acc": f"{acc_so_far:.3f}",
                        "lat": f"{avg_lat:.0f}ms",
                        "tok": f"{avg_tok:.1f}",
                        "err": error_count,
                    })

                except Exception as e:
                    error_count += 1
                    err_entry = {
                        "timestamp": datetime.datetime.now().isoformat(),
                        "sample_id": sid,
                        "error": str(e),
                    }
                    f_err.write(json.dumps(err_entry, ensure_ascii=False) + "\n")
                    f_err.flush()

        self.predictions = existing_predictions
        print(f"\nCompleted: {len(existing_predictions)} | Failed: {error_count} | Target: {target_count}")

        # 3. Derive offline checkpoints and metrics
        checkpoint_df = derive_checkpoint_metrics(existing_predictions, checkpoints=checkpoints)
        checkpoint_file = self.output_dir / "checkpoint_metrics.csv"
        checkpoint_df.to_csv(checkpoint_file, index=False)

        overall_metrics = compute_overall_metrics(existing_predictions)
        subject_df = compute_subject_metrics(existing_predictions)
        dist_df = compute_answer_distribution(existing_predictions)

        # 4. Save standardized tables
        subject_df.to_csv(self.output_dir / "tables" / "subject_accuracy.csv", index=False)
        dist_df.to_csv(self.output_dir / "tables" / "answer_distribution.csv", index=False)
        
        # Latency summary table
        lat_df = pd.DataFrame([{
            "avg_latency_ms": overall_metrics["avg_latency_ms"],
            "avg_prompt_tokens": overall_metrics["avg_prompt_tokens"],
            "avg_completion_tokens": overall_metrics["avg_completion_tokens"],
            "throughput_tokens_per_sec": overall_metrics["throughput_tokens_per_sec"],
            "throughput_samples_per_sec": overall_metrics["throughput_samples_per_sec"],
        }])
        lat_df.to_csv(self.output_dir / "tables" / "latency_summary.csv", index=False)

        # 5. Save metrics.json, summary.csv, run_config.yaml, environment.json
        metrics_bundle = {
            "overall": overall_metrics,
            "subject_breakdown": subject_df.to_dict(orient="records"),
            "answer_distribution": dist_df.to_dict(orient="records"),
            "checkpoints": checkpoint_df.to_dict(orient="records"),
            "condition": condition,
            "total_evaluated": len(existing_predictions),
            "errors": error_count,
        }

        with open(self.output_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics_bundle, f, indent=2, ensure_ascii=False)

        subject_df.to_csv(self.output_dir / "summary.csv", index=False)

        with open(self.output_dir / "environment.json", "w", encoding="utf-8") as f:
            json.dump(self.get_environment_info(), f, indent=2, ensure_ascii=False)

        with open(self.output_dir / "run_config.yaml", "w", encoding="utf-8") as f:
            f.write(f"model_name: {self.runner.model_name}\n")
            f.write(f"backend_model_id: {getattr(self.runner, 'backend_model_id', '')}\n")
            f.write(f"runner_mode: {self.runner.mode}\n")
            f.write(f"condition: {condition}\n")
            f.write(f"prompt_language: {self.prompt_language}\n")
            f.write(f"total_evaluated: {len(existing_predictions)}\n")
            for k, v in getattr(self.runner, "config", {}).items():
                f.write(f"config_{k}: {v}\n")

        return {
            "overall": overall_metrics,
            "checkpoints": checkpoint_df,
            "subject_breakdown": subject_df,
            "answer_distribution": dist_df,
            "predictions": existing_predictions,
        }
