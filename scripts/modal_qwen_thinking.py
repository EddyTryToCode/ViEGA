#!/usr/bin/env python3
"""
Modal Runner for Qwen3-VL-8B-Thinking on VMMU Benchmark.

Executes Qwen3-VL-8B-Thinking (GGUF, Q4_K_M) on Modal GPU (NVIDIA L4) via llama-server,
preserving 100% compatibility with baseline VMMU prompt template, scorer, and output schema.
All results and artifacts are automatically synced back to the local workspace.

Usage:
  # 1. Upload data to Modal Volume (one-time setup)
  modal run scripts/modal_qwen_thinking.py --action upload-data

  # 2. Download model to Modal Volume (one-time setup)
  modal run scripts/modal_qwen_thinking.py --action download-model

  # 3. Pilot run (20 samples)
  modal run scripts/modal_qwen_thinking.py --limit 20

  # 4. Hard samples run (162 shared failures)
  modal run scripts/modal_qwen_thinking.py --subset results/error_analysis/both_wrong_hard_samples.csv

  # 5. Full benchmark run (2548 samples)
  modal run scripts/modal_qwen_thinking.py --limit 2548
"""

import argparse
import base64
import datetime
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import modal

# ---------------------------------------------------------------------------
# Constants & App Setup
# ---------------------------------------------------------------------------
APP_NAME = "vmmu-qwen-thinking"
app = modal.App(APP_NAME)

MODELS_VOLUME_NAME = "vmmu-models"
DATA_VOLUME_NAME = "vmmu-data"
RESULTS_VOLUME_NAME = "vmmu-results"

models_volume = modal.Volume.from_name(MODELS_VOLUME_NAME, create_if_missing=True)
data_volume = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True)
results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)

# Default Model Specifications
DEFAULT_HF_REPO = "Qwen/Qwen3-VL-8B-Thinking-GGUF"
DEFAULT_MODEL_FILE = "Qwen3-VL-8B-Thinking-Q4_K_M.gguf"
DEFAULT_MMPROJ_FILE = "mmproj-model-f16.gguf"

# Fallback repo if official is named differently
FALLBACK_HF_REPO = "bartowski/Qwen3-VL-8B-Thinking-GGUF"

# Modal Container Image with official llama.cpp server and Python utilities
cuda_image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server-cuda", add_python="3.11")
    .entrypoint([])
    .pip_install(
        "pillow",
        "pandas",
        "tqdm",
        "pyyaml",
        "huggingface_hub",
        "requests",
    )
)

# ---------------------------------------------------------------------------
# Shared Prompt & Answer Extraction (Exact match with local baseline)
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE_VN = """Dưới đây là một câu hỏi trắc nghiệm y khoa tiếng Việt kèm hình ảnh.
Hãy quan sát kỹ hình ảnh, phân tích câu hỏi và các phương án trả lời.
Cuối cùng, hãy đưa ra đáp án chính xác nhất bằng cách đặt chữ cái đại diện cho phương án đúng trong dấu ngoặc nhọn, ví dụ: {{A}}, {{B}}, {{C}}, hoặc {{D}}.

Câu hỏi:
{question}

Các phương án:
{options}

Đáp án:"""


def build_clean_prompt(question: str, options: Any) -> str:
    """Formats question and options matching VMMUAdapter vn protocol."""
    options_text = ""
    if isinstance(options, dict):
        for k in sorted(options.keys()):
            options_text += f"{k}. {options[k]}\n"
    elif isinstance(options, list):
        for idx, opt in enumerate(options):
            label = chr(65 + idx)
            options_text += f"{label}. {opt}\n"
    elif isinstance(options, str):
        options_text = options
    return PROMPT_TEMPLATE_VN.format(
        question=question.strip(),
        options=options_text.strip(),
    )


def extract_answer_from_text(text: str) -> Optional[str]:
    """Exact replica of src.evaluation.scorer.extract_answer_from_text."""
    if not text:
        return None
    # Pattern 1: {A}, {B}, {C}, {D}
    matches = re.findall(r"\{([A-D])\}", text, re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    # Pattern 2: [A], [B], [C], [D]
    matches = re.findall(r"\[([A-D])\]", text, re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    # Pattern 3: Đáp án: A / Đáp án đúng là A
    matches = re.findall(r"(?:đáp án|chọn|answer)\s*(?:là|is|:)?\s*([A-D])\b", text, re.IGNORECASE)
    if matches:
        return matches[-1].upper()
    # Pattern 4: **A** or *A*
    matches = re.findall(r"\*\*([A-D])\*\*|\*([A-D])\*", text, re.IGNORECASE)
    if matches:
        flat = [m[0] or m[1] for m in matches if m[0] or m[1]]
        if flat:
            return flat[-1].upper()
    # Pattern 5: End with single letter
    trailing = text.strip().rstrip(".!?,")
    if trailing and trailing[-1].upper() in ("A", "B", "C", "D"):
        return trailing[-1].upper()
    return None


# ---------------------------------------------------------------------------
# Remote Tasks: 1. Download Model
# ---------------------------------------------------------------------------
@app.function(
    image=cuda_image,
    volumes={"/models": models_volume},
    timeout=3600,
)
def download_model_remote(
    repo_id: str = DEFAULT_HF_REPO,
    model_filename: str = DEFAULT_MODEL_FILE,
    mmproj_filename: str = DEFAULT_MMPROJ_FILE,
    force: bool = False,
) -> Dict[str, Any]:
    """Downloads GGUF model and vision mmproj projector into persistent Modal Volume."""
    from huggingface_hub import hf_hub_download, list_repo_files

    os.makedirs("/models", exist_ok=True)
    model_target = Path("/models") / model_filename
    mmproj_target = Path("/models") / mmproj_filename

    print(f"Checking model weights in /models/...")
    print(f"Target model: {model_target}")
    print(f"Target mmproj: {mmproj_target}")

    # Check if files already exist
    if model_target.exists() and mmproj_target.exists() and not force:
        print("Model files already present in Volume. Skipping download.")
        return {
            "status": "cached",
            "model_path": str(model_target),
            "mmproj_path": str(mmproj_target),
            "model_size_gb": round(model_target.stat().st_size / (1024**3), 2),
            "mmproj_size_gb": round(mmproj_target.stat().st_size / (1024**3), 2),
        }

    chosen_repo = repo_id
    try:
        files = list_repo_files(chosen_repo)
        print(f"Found repo {chosen_repo} with {len(files)} files.")
    except Exception as e:
        print(f"Primary repo {chosen_repo} failed ({e}). Trying fallback: {FALLBACK_HF_REPO}")
        chosen_repo = FALLBACK_HF_REPO
        files = list_repo_files(chosen_repo)

    # Resolve model file
    if model_filename not in files:
        matches = [f for f in files if "Q4_K_M" in f and f.endswith(".gguf") and "mmproj" not in f]
        if not matches:
            matches = [f for f in files if f.endswith(".gguf") and "mmproj" not in f]
        if matches:
            model_filename = matches[0]
            print(f"Selected model filename: {model_filename}")
        else:
            raise RuntimeError(f"No valid GGUF model found in {chosen_repo}!")

    # Resolve mmproj file
    if mmproj_filename not in files:
        matches = [f for f in files if "mmproj" in f and f.endswith(".gguf")]
        if matches:
            mmproj_filename = matches[0]
            print(f"Selected mmproj filename: {mmproj_filename}")
        else:
            raise RuntimeError(f"No mmproj file found in {chosen_repo}!")

    print(f"Downloading {model_filename} from {chosen_repo}...")
    downloaded_model = hf_hub_download(
        repo_id=chosen_repo,
        filename=model_filename,
        local_dir="/models",
        local_dir_use_symlinks=False,
    )

    print(f"Downloading {mmproj_filename} from {chosen_repo}...")
    downloaded_mmproj = hf_hub_download(
        repo_id=chosen_repo,
        filename=mmproj_filename,
        local_dir="/models",
        local_dir_use_symlinks=False,
    )

    models_volume.commit()
    print("Model files successfully cached and committed to Volume!")

    return {
        "status": "downloaded",
        "repo_id": chosen_repo,
        "model_path": downloaded_model,
        "mmproj_path": downloaded_mmproj,
        "model_size_gb": round(Path(downloaded_model).stat().st_size / (1024**3), 2),
        "mmproj_size_gb": round(Path(downloaded_mmproj).stat().st_size / (1024**3), 2),
    }


# ---------------------------------------------------------------------------
# Remote Tasks: 2. Volume Status & Health Check
# ---------------------------------------------------------------------------
@app.function(
    image=cuda_image,
    volumes={
        "/models": models_volume,
        "/data": data_volume,
        "/results": results_volume,
    },
    gpu="L4",
    timeout=300,
)
def check_environment() -> Dict[str, Any]:
    """Inspects GPU environment, llama-server availability, and Volume contents."""
    models_volume.reload()
    data_volume.reload()
    results_volume.reload()

    # GPU details
    gpu_info = {}
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
            encoding="utf-8",
        ).strip()
        gpu_info["nvidia_smi"] = smi
    except Exception as e:
        gpu_info["nvidia_smi_error"] = str(e)

    # Locate llama-server binary
    llama_server_bin = (
        shutil.which("llama-server")
        or (Path("/app/llama-server").exists() and "/app/llama-server")
        or (Path("/llama-server").exists() and "/llama-server")
    )

    # Check model files
    model_files = [str(p.name) for p in Path("/models").glob("*.gguf")]
    data_files = [str(p.name) for p in Path("/data").glob("*")]

    return {
        "timestamp": datetime.datetime.now().isoformat(),
        "gpu_info": gpu_info,
        "llama_server_binary": str(llama_server_bin),
        "models_volume_files": model_files,
        "data_volume_files": data_files,
        "status": "ready" if (llama_server_bin and len(model_files) >= 2) else "incomplete",
    }


# ---------------------------------------------------------------------------
# Remote Tasks: 3. Main Benchmark Inference Loop
# ---------------------------------------------------------------------------
@app.function(
    image=cuda_image,
    volumes={
        "/models": models_volume,
        "/data": data_volume,
        "/results": results_volume,
    },
    gpu="L4",
    timeout=14400,  # 4 hours per run
)
def run_benchmark_remote(
    limit: Optional[int] = None,
    subset_ids: Optional[List[str]] = None,
    max_tokens: int = 8192,  # 2x baseline for Thinking reasoning chains
    temperature: float = 0.0,
    seed: int = 3407,
    port: int = 8080,
    model_file: Optional[str] = None,
    mmproj_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Runs VMMU benchmark on Modal GPU with llama-server, returning full results bundle."""
    from PIL import Image
    import pandas as pd
    from tqdm import tqdm

    models_volume.reload()
    data_volume.reload()
    results_volume.reload()

    out_dir = Path("/results/w3_qwen3vl_thinking")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(exist_ok=True)

    # 1. Locate model files
    if not model_file or not mmproj_file:
        ggufs = list(Path("/models").glob("*.gguf"))
        model_candidates = [p for p in ggufs if "mmproj" not in p.name.lower()]
        mmproj_candidates = [p for p in ggufs if "mmproj" in p.name.lower()]
        if not model_candidates or not mmproj_candidates:
            raise RuntimeError(
                f"Missing GGUF models in /models! Found: {[p.name for p in ggufs]}. "
                "Run `modal run scripts/modal_qwen_thinking.py --action download-model` first."
            )
        model_path = model_candidates[0]
        mmproj_path = mmproj_candidates[0]
    else:
        model_path = Path("/models") / model_file
        mmproj_path = Path("/models") / mmproj_file

    print(f"Using Model : {model_path} ({round(model_path.stat().st_size / (1024**3), 2)} GB)")
    print(f"Using MMProj: {mmproj_path} ({round(mmproj_path.stat().st_size / (1024**3), 2)} GB)")

    # 2. Locate llama-server binary
    llama_server_bin = (
        shutil.which("llama-server")
        or (Path("/app/llama-server").exists() and "/app/llama-server")
        or (Path("/llama-server").exists() and "/llama-server")
    )
    if not llama_server_bin:
        raise RuntimeError("llama-server binary not found in container!")

    # 3. Start llama-server
    server_cmd = [
        str(llama_server_bin),
        "-m", str(model_path),
        "--mmproj", str(mmproj_path),
        "-ngl", "99",
        "-fa", "on",
        "--ctx-size", "16384",
        "--host", "0.0.0.0",
        "--port", str(port),
        "-n", str(max_tokens),
        "--seed", str(seed),
        "--temp", str(temperature),
    ]
    print(f"Starting llama-server:\n  {' '.join(server_cmd)}")

    server_proc = subprocess.Popen(
        server_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    # 4. Wait for server readiness
    health_url = f"http://127.0.0.1:{port}/health"
    start_wait = time.time()
    server_ready = False

    while time.time() - start_wait < 300:
        if server_proc.poll() is not None:
            stdout_rem = server_proc.stdout.read() if server_proc.stdout else ""
            raise RuntimeError(f"llama-server exited prematurely with code {server_proc.returncode}!\nLogs:\n{stdout_rem}")
        try:
            req = urllib.request.Request(health_url, method="GET")
            with urllib.request.urlopen(req, timeout=2) as resp:
                if resp.status == 200:
                    server_ready = True
                    print(f"llama-server ready in {time.time() - start_wait:.1f}s!")
                    break
        except Exception:
            time.sleep(2)

    if not server_ready:
        server_proc.kill()
        raise TimeoutError("Timed out waiting 300s for llama-server /health!")

    # 5. Load Manifest & Dataset
    manifest_path = Path("/data/manifest.csv")
    if not manifest_path.exists():
        manifest_candidates = list(Path("/data").glob("*manifest*.csv"))
        if manifest_candidates:
            manifest_path = manifest_candidates[0]
        else:
            raise FileNotFoundError("Manifest CSV not found in /data! Upload data first.")

    manifest_df = pd.read_csv(manifest_path)
    print(f"Loaded manifest with {len(manifest_df)} total samples.")

    # Apply subset filtering if requested
    if subset_ids:
        subset_set = set(subset_ids)
        manifest_df = manifest_df[manifest_df["sample_id"].isin(subset_set)]
        print(f"Filtered to {len(manifest_df)} samples from subset filter.")

    if limit is not None and limit > 0:
        manifest_df = manifest_df.head(limit)
        print(f"Limited execution to first {len(manifest_df)} samples.")

    # 6. Resume Support
    pred_file = out_dir / "predictions.jsonl"
    err_file = out_dir / "errors.jsonl"

    completed_ids: Set[str] = set()
    existing_predictions: List[Dict[str, Any]] = []

    if pred_file.exists():
        with open(pred_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        record = json.loads(line)
                        sid = str(record.get("sample_id") or record.get("id"))
                        completed_ids.add(sid)
                        existing_predictions.append(record)
                    except json.JSONDecodeError:
                        continue
        print(f"Resume: Found {len(completed_ids)} already completed samples.")

    # 7. Execution Loop with tqdm
    samples_to_eval = [
        row for _, row in manifest_df.iterrows()
        if str(row.get("sample_id") or row.get("ID")) not in completed_ids
    ]
    print(f"Active queue to process: {len(samples_to_eval)} samples.")

    running_correct = sum(1 for p in existing_predictions if p.get("is_correct"))
    running_total = len(existing_predictions)
    running_lat_sum = sum((p.get("latency_ms") or 0.0) for p in existing_predictions)
    running_tok_sum = sum((p.get("completion_tokens") or 0) for p in existing_predictions)
    error_count = 0

    completions_url = f"http://127.0.0.1:{port}/v1/chat/completions"

    with open(pred_file, "a", encoding="utf-8") as f_pred, open(err_file, "a", encoding="utf-8") as f_err:
        pbar = tqdm(
            samples_to_eval,
            total=len(manifest_df),
            initial=len(completed_ids),
            desc="VMMU Qwen3-VL Thinking (Modal)",
            unit="sample",
        )

        for row in pbar:
            sid = str(row.get("sample_id") or row.get("ID"))
            subject = str(row.get("subject", ""))

            # Resolve Ground Truth
            gt_val = row.get("ground_truth")
            if gt_val is not None and pd.notna(gt_val) and str(gt_val).strip() and str(gt_val).strip().upper() != "NAN":
                ground_truth = str(gt_val).strip().upper()
            else:
                m_gt = re.search(r"_key_([A-E])_", sid, re.IGNORECASE)
                ground_truth = m_gt.group(1).upper() if m_gt else ""

            # Locate image file
            sid_png = sid.replace("_vqa.png", "_vqapng.png")
            img_file = None
            for cand in [
                Path("/data/images") / subject / sid,
                Path("/data/images") / subject / sid_png,
                Path("/data/images") / sid,
                Path("/data/images") / sid_png,
                Path("/data") / subject / sid,
                Path("/data") / subject / sid_png,
                Path("/data") / sid,
                Path("/data") / sid_png,
            ]:
                if cand.exists():
                    img_file = cand
                    break

            if not img_file:
                matches = list(Path("/data").rglob(sid))
                if not matches:
                    matches = list(Path("/data").rglob(sid_png))
                if matches:
                    img_file = matches[0]

            # Resolve Prompt
            if "vn_prompt" in row and pd.notna(row["vn_prompt"]) and str(row["vn_prompt"]).strip():
                prompt = str(row["vn_prompt"]).strip()
            elif "question" in row and pd.notna(row["question"]) and str(row["question"]).strip():
                question = str(row.get("question", ""))
                options = row.get("options", "")
                if isinstance(options, str) and options.startswith("{"):
                    try:
                        options = json.loads(options)
                    except Exception:
                        pass
                prompt = build_clean_prompt(question, options)
            else:
                prompt = "Trả lời câu hỏi trắc nghiệm trong hình. Ghi đáp án bạn chọn trong dấu ngoặc nhọn với chữ cái tương ứng, ví dụ: {Z}."

            # Build image payload
            image_content = []
            if img_file and img_file.exists():
                with open(img_file, "rb") as f_img:
                    b64 = base64.b64encode(f_img.read()).decode("utf-8")
                image_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                })

            image_content.append({"type": "text", "text": prompt})

            payload = {
                "model": "Qwen/Qwen3-VL-8B-Thinking",
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a logical AI assistant solving multiple choice questions. Think step-by-step and keep your reasoning concise and strictly relevant to the visual input before outputting your final answer."
                    },
                    {
                        "role": "user",
                        "content": image_content
                    }
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "presence_penalty": 0.2,
                "frequency_penalty": 0.2,
                "seed": seed,
            }

            # Call llama-server with retry
            res_json = None
            latency_ms = 0.0
            for attempt in range(3):
                try:
                    data_bytes = json.dumps(payload).encode("utf-8")
                    req = urllib.request.Request(
                        completions_url,
                        data=data_bytes,
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    t0 = time.perf_counter()
                    with urllib.request.urlopen(req, timeout=300) as response:
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        res_json = json.loads(response.read().decode("utf-8"))
                    break
                except Exception as e:
                    if attempt == 2:
                        error_count += 1
                        err_entry = {
                            "timestamp": datetime.datetime.now().isoformat(),
                            "sample_id": sid,
                            "error": str(e),
                        }
                        f_err.write(json.dumps(err_entry, ensure_ascii=False) + "\n")
                        f_err.flush()
                    else:
                        time.sleep(2 * (attempt + 1))

            if not res_json:
                continue

            if running_total == 0:
                print("DEBUG RAW RES:", json.dumps(res_json))

            choice = res_json.get("choices", [{}])[0]
            message = choice.get("message", {})
            raw_output = message.get("content", "")
            reasoning_content = message.get("reasoning_content", "")
            
            usage = res_json.get("usage", {})
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)

            parsed_answer = extract_answer_from_text(raw_output)
            is_correct = (parsed_answer == ground_truth) if (parsed_answer and ground_truth) else False

            pred_record = {
                "id": sid,
                "sample_id": sid,
                "model": "Qwen/Qwen3-VL-8B-Thinking",
                "backend_model_id": model_path.name,
                "backend": "llama.cpp (Modal L4)",
                "condition": "multimodal",
                "prompt_language": "vn",
                "raw_output": raw_output,
                "reasoning_content": reasoning_content,
                "parsed_answer": parsed_answer,
                "ground_truth": ground_truth,
                "subject": subject,
                "correct": is_correct,
                "is_correct": is_correct,
                "has_extraction": parsed_answer is not None,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "latency_ms": round(latency_ms, 2),
                "tool_calls": [],
            }

            f_pred.write(json.dumps(pred_record, ensure_ascii=False) + "\n")
            f_pred.flush()

            existing_predictions.append(pred_record)
            running_total += 1
            if is_correct:
                running_correct += 1
            running_lat_sum += latency_ms
            running_tok_sum += completion_tokens

            acc = running_correct / running_total if running_total > 0 else 0.0
            avg_lat = running_lat_sum / running_total if running_total > 0 else 0.0
            avg_tok = running_tok_sum / running_total if running_total > 0 else 0.0

            pbar.set_postfix({
                "acc": f"{acc:.1%}",
                "lat": f"{avg_lat:.0f}ms",
                "tok": f"{avg_tok:.0f}",
                "err": error_count,
            })

    # 8. Post-Evaluation Metrics Generation
    total_samples = len(existing_predictions)
    valid_answers = sum(1 for p in existing_predictions if p.get("parsed_answer"))
    correct_count = sum(1 for p in existing_predictions if p.get("is_correct"))
    overall_acc = (correct_count / total_samples) if total_samples > 0 else 0.0

    # Summary table
    summary_df = pd.DataFrame([{
        "model": "Qwen/Qwen3-VL-8B-Thinking",
        "total_samples": total_samples,
        "valid_extractions": valid_answers,
        "extraction_rate": (valid_answers / total_samples) if total_samples > 0 else 0.0,
        "correct_answers": correct_count,
        "accuracy": overall_acc,
        "errors": error_count,
        "avg_latency_ms": (running_lat_sum / total_samples) if total_samples > 0 else 0.0,
        "avg_completion_tokens": (running_tok_sum / total_samples) if total_samples > 0 else 0.0,
    }])
    summary_df.to_csv(out_dir / "summary.csv", index=False)

    # Subject breakdown
    records_df = pd.DataFrame(existing_predictions)
    if not records_df.empty and "subject" in records_df.columns:
        subj_group = records_df.groupby("subject").agg(
            total=("is_correct", "count"),
            correct=("is_correct", "sum"),
        ).reset_index()
        subj_group["accuracy"] = subj_group["correct"] / subj_group["total"]
        subj_group.to_csv(out_dir / "tables" / "subject_accuracy.csv", index=False)

        # Answer distribution
        dist_df = records_df["parsed_answer"].value_counts().reset_index()
        dist_df.columns = ["answer", "count"]
        dist_df.to_csv(out_dir / "tables" / "answer_distribution.csv", index=False)

    # Run Config
    run_config = {
        "model_name": "Qwen/Qwen3-VL-8B-Thinking",
        "backend_model_id": model_path.name,
        "mmproj_file": mmproj_path.name,
        "runner_mode": "llama_cpp",
        "condition": "multimodal",
        "prompt_language": "vn",
        "total_evaluated": total_samples,
        "config_temperature": temperature,
        "config_max_output_tokens": max_tokens,
        "config_seed": seed,
    }
    with open(out_dir / "run_config.yaml", "w", encoding="utf-8") as f_cfg:
        import yaml
        yaml.dump(run_config, f_cfg, default_flow_style=False)

    # Environment
    env_data = {
        "timestamp": datetime.datetime.now().isoformat(),
        "gpu_name": "NVIDIA L4",
        "backend": "llama-server",
        "max_tokens": max_tokens,
        "quantization": "Q4_K_M",
    }
    with open(out_dir / "environment.json", "w", encoding="utf-8") as f_env:
        json.dump(env_data, f_env, indent=2)

    # Commit results volume
    results_volume.commit()

    # Terminate server
    server_proc.terminate()

    # Read back all files to transfer directly to local caller
    artifacts = {}
    for p in out_dir.rglob("*"):
        if p.is_file():
            rel = p.relative_to(out_dir)
            artifacts[str(rel)] = p.read_text(encoding="utf-8", errors="replace")

    print(f"\n=======================================================")
    print(f"EVALUATION COMPLETED: {total_samples} samples evaluated.")
    print(f"Overall Accuracy   : {overall_acc:.2%}")
    print(f"Artifacts Packaged : {len(artifacts)} files")
    print(f"=======================================================\n")

    return {
        "status": "success",
        "total_evaluated": total_samples,
        "overall_accuracy": overall_acc,
        "artifacts": artifacts,
    }


# ---------------------------------------------------------------------------
# Local Helpers: Data Upload & Local File Sync
# ---------------------------------------------------------------------------
def upload_data_local(project_root: Path):
    """Uploads manifest and dataset images to Modal Volume vmmu-data."""
    audit_path = project_root / "data" / "vqa_full_audit.csv"
    manifest_path = audit_path if audit_path.exists() else (project_root / "results" / "manifests" / "vmmu_full_vqa_manifest.csv")
    images_dir = project_root / "data" / "vmmu_images_by_subject"

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found at {manifest_path}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found at {images_dir}")

    print(f"Uploading manifest: {manifest_path} -> /manifest.csv")
    with data_volume.batch_upload() as batch:
        batch.put_file(str(manifest_path), "/manifest.csv")
        print(f"Uploading images from {images_dir} (this may take a few minutes)...")
        batch.put_directory(str(images_dir), "/images")

    print("Data upload completed successfully to Volume 'vmmu-data'!")


# ---------------------------------------------------------------------------
# Local Entrypoint
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(
    action: str = "run",
    limit: Optional[int] = 20,
    subset: Optional[str] = None,
    max_tokens: int = 8192,
    temperature: float = 0.0,
    seed: int = 3407,
    repo_id: str = DEFAULT_HF_REPO,
    model_file: Optional[str] = None,
    mmproj_file: Optional[str] = None,
    force_download: bool = False,
):
    """
    Main entrypoint invoked by `modal run scripts/modal_qwen_thinking.py`.
    """
    project_root = Path(__file__).resolve().parent.parent
    local_output_dir = project_root / "results" / "w3_qwen3vl_thinking"
    local_output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=======================================================")
    print(f"  VMMU Thesis — Qwen3-VL-8B-Thinking on Modal GPU")
    print(f"  Action      : {action}")
    print(f"  Project Root: {project_root}")
    print(f"  Output Dir  : {local_output_dir}")
    print(f"=======================================================\n")

    # Action 1: Upload Data
    if action == "upload-data":
        print("Starting data upload to Modal Volume 'vmmu-data'...")
        upload_data_local(project_root)
        return

    # Action 2: Download Model
    if action == "download-model":
        print(f"Triggering remote model download from {repo_id}...")
        res = download_model_remote.remote(
            repo_id=repo_id,
            model_filename=model_file or DEFAULT_MODEL_FILE,
            mmproj_filename=mmproj_file or DEFAULT_MMPROJ_FILE,
            force=force_download,
        )
        print("Model Download Result:", json.dumps(res, indent=2))
        return

    # Action 3: Health Check
    if action == "check":
        print("Checking remote Modal GPU & Volume environment...")
        res = check_environment.remote()
        print(json.dumps(res, indent=2))
        return

    # Action 4: Run Benchmark
    if action == "run":
        subset_ids = None
        if subset:
            subset_file = project_root / subset if not Path(subset).is_absolute() else Path(subset)
            if not subset_file.exists():
                raise FileNotFoundError(f"Subset file not found: {subset_file}")
            import pandas as pd
            sdf = pd.read_csv(subset_file)
            col = "sample_id" if "sample_id" in sdf.columns else ("ID" if "ID" in sdf.columns else sdf.columns[0])
            subset_ids = [str(x) for x in sdf[col].tolist()]
            print(f"Loaded {len(subset_ids)} sample IDs from subset: {subset_file.name}")

        print(f"Executing remote benchmark run (limit={limit}, max_tokens={max_tokens})...")
        result = run_benchmark_remote.remote(
            limit=limit,
            subset_ids=subset_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            model_file=model_file,
            mmproj_file=mmproj_file,
        )

        # Write artifacts back to local workspace
        artifacts = result.get("artifacts", {})
        print(f"\nWriting {len(artifacts)} artifacts to {local_output_dir}...")
        for rel_path, content in artifacts.items():
            dest = local_output_dir / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
            print(f"  -> Saved {dest}")

        print(f"\n[OK] Local sync complete! Results available at:\n  {local_output_dir / 'predictions.jsonl'}")
        print(f"  Accuracy: {result.get('overall_accuracy', 0.0):.2%}\n")


if __name__ == "__main__":
    # If run directly as python scripts/modal_qwen_thinking.py, forward to modal run
    print("Please use modal CLI to run this script:")
    print("  modal run scripts/modal_qwen_thinking.py --limit 20")
