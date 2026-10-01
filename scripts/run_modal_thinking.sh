#!/usr/bin/env bash
# ==============================================================================
# Helper Script: Run Qwen3-VL-8B-Thinking on Modal GPU with live tqdm monitoring
# ==============================================================================

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# Ensure conda env is activated
if [ -z "$CONDA_DEFAULT_ENV" ] || [ "$CONDA_DEFAULT_ENV" != "vmmu-thesis" ]; then
    echo "Activating conda env: vmmu-thesis..."
    eval "$(conda shell.bash hook 2>/dev/null)" || true
    conda activate vmmu-thesis || true
fi

MODE="${1:-help}"

case "$MODE" in
    upload-data)
        echo "=== [1/5] Uploading dataset & manifest to Modal Volume 'vmmu-data' ==="
        modal run scripts/modal_qwen_thinking.py --action upload-data
        ;;

    download-model)
        echo "=== [2/5] Downloading Qwen3-VL-8B-Thinking GGUF to Modal Volume 'vmmu-models' ==="
        modal run scripts/modal_qwen_thinking.py --action download-model
        ;;

    check)
        echo "=== [3/5] Checking Modal GPU, llama-server & Volume status ==="
        modal run scripts/modal_qwen_thinking.py --action check
        ;;

    pilot)
        echo "=== [4/5] Running Pilot Benchmark (20 samples) with live tqdm progress ==="
        modal run scripts/modal_qwen_thinking.py --limit 20
        echo ""
        echo "=== Scoring pilot results with local evaluator ==="
        python3 -c "
import json
from src.evaluation.metrics import compute_overall_metrics
data = [json.loads(l) for l in open('results/w3_qwen3vl_thinking/predictions.jsonl')]
m = compute_overall_metrics(data)
print(f'Samples evaluated: {m[\"total_samples\"]}')
print(f'Accuracy         : {m[\"accuracy\"]:.2%}')
print(f'Avg Tokens       : {m[\"avg_completion_tokens\"]:.1f}')
"
        ;;

    hard-samples)
        echo "=== [5/5] Running 162 Hard Samples (Gemini & Qwen Instruct shared failures) ==="
        modal run scripts/modal_qwen_thinking.py --subset results/error_analysis/both_wrong_hard_samples.csv
        ;;

    full)
        echo "=== Running Full VMMU Benchmark (2,548 samples) on Modal GPU ==="
        modal run scripts/modal_qwen_thinking.py --limit 2548
        ;;

    *)
        echo "Usage: ./scripts/run_modal_thinking.sh [upload-data | download-model | check | pilot | hard-samples | full]"
        echo ""
        echo "Commands:"
        echo "  upload-data    : Upload images & manifest to Modal Volume (chỉ chạy 1 lần)"
        echo "  download-model : Download GGUF weights to Modal Volume (chỉ chạy 1 lần)"
        echo "  check          : Kiểm tra GPU L4, binary llama-server và weights"
        echo "  pilot          : Chạy thử 20 câu đầu tiên và in ra accuracy"
        echo "  hard-samples   : Chạy 162 câu khó nhất mà cả Gemini và Qwen Instruct đều sai"
        echo "  full           : Chạy toàn bộ 2,548 câu VMMU benchmark"
        ;;
esac
