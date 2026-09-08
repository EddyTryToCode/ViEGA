"""Generator script for notebooks/W3_02_VMMU_Evaluation_Reproduction.ipynb conforming to W3_02_FULL_BASELINE_ONE_PASS_PLAN.md."""

import json
from pathlib import Path


def create_w3_02_notebook():
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# W3.02 — VMMU Full Baseline: One-Pass Run & Checkpoint Analysis\n",
                "\n",
                "**Mục tiêu nghiên cứu (Scientific Goal):**\n",
                "> Thiết lập kết quả zero-shot baseline hoàn chỉnh và có khả năng tái lập (reproducible) của mô hình **Qwen3-VL-8B-Instruct** trên toàn bộ benchmark **VMMU `full_vqa`** (2.548 mẫu).\n",
                "\n",
                "**Thiết kế thực thi cốt lõi (One-Pass Execution Architecture):**\n",
                "1. **One Real Inference Pass:** Thực hiện một lượt chạy tuần tự duy nhất trên toàn bộ tập dữ liệu, **không bao giờ chạy lại lặp đi lặp lại các prefix** (`5 → 20 → 50 → 100 → 300`).\n",
                "2. **Incremental Persistence:** Mỗi mẫu sau khi inference được ghi và flush ngay lập tức vào `predictions.jsonl` để tránh mất dữ liệu.\n",
                "3. **Resume Support (Chống gián đoạn):** Tự động đọc lại các `sample_id` đã hoàn thành nếu kernel bị khởi động lại hoặc ngắt kết nối.\n",
                "4. **Tqdm Monitoring:** Theo dõi thời gian thực tiến độ, độ trễ trung bình, số token sinh ra và accuracy tích lũy.\n",
                "5. **Offline Checkpoint Derivation:** Rút trích các mốc phân tích `5 / 20 / 50 / 100 / 300 / 500 / 1000 / 2548` hoàn toàn offline kèm **khoảng tin cậy 95% (Wilson 95% CI)**.\n",
                "6. **Đường cong tích lũy (Cumulative Evaluation Curve):** Vẽ đường biểu diễn sự hội tụ của độ chính xác ước lượng theo kích thước mẫu (không phải learning/training curve vì trọng số mô hình cố định)."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 1 — Experiment Metadata & Provenance Configuration"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import sys\n",
                "import json\n",
                "import time\n",
                "from pathlib import Path\n",
                "import pandas as pd\n",
                "from PIL import Image\n",
                "import matplotlib.pyplot as plt\n",
                "\n",
                "# Thêm đường dẫn project root vào sys.path\n",
                "project_root = Path(\"..\").resolve()\n",
                "if str(project_root) not in sys.path:\n",
                "    sys.path.insert(0, str(project_root))\n",
                "\n",
                "from src.models.runners.qwen_runner import Qwen3VLRunner\n",
                "from src.benchmark.vmmu_adapter import VMMUAdapter\n",
                "from src.data.loader import load_vqa_dataframe, iter_vqa_records, find_data_dir\n",
                "from src.evaluation.scorer import extract_answer_from_text, normalize_answer, check_answer_correctness\n",
                "from src.evaluation.evaluator import VMMUEvaluator\n",
                "from src.evaluation.metrics import (\n",
                "    compute_overall_metrics,\n",
                "    compute_subject_metrics,\n",
                "    compute_answer_distribution,\n",
                "    derive_checkpoint_metrics,\n",
                ")\n",
                "from src.analysis.baseline import (\n",
                "    generate_cumulative_accuracy_curve,\n",
                "    generate_cumulative_latency_curve,\n",
                "    generate_cumulative_token_curve,\n",
                "    generate_accuracy_by_subject_chart,\n",
                "    generate_gt_vs_pred_distribution_chart,\n",
                ")\n",
                "\n",
                "EXPERIMENT = {\n",
                "    \"id\": \"EXP-W3-02-QWEN3VL-ONEPASS\",\n",
                "    \"date\": \"2026-09-05\",\n",
                "    \"research_model_name\": \"Qwen/Qwen3-VL-8B-Instruct\",  # Tên mô hình chính thức dùng trong báo cáo/luận văn\n",
                "    \"backend_model_id\": None,  # GGUF model ID nếu backend llama-server yêu cầu riêng (None để tự nhận diện)\n",
                "    \"evaluation_protocol\": \"Official VMMU Zero-Shot Benchmark\",\n",
                "    \"temperature\": 0.0,\n",
                "    \"seed\": 3407,\n",
                "    \"max_tokens\": 4096,\n",
                "    \"split\": \"full_vqa\",\n",
                "    \"prompt_language\": \"vn\",\n",
                "    \"output_dir\": \"../results/w3_qwen3vl_baseline\",\n",
                "    \"manifest_path\": \"../results/manifests/vmmu_full_vqa_manifest.csv\",\n",
                "    \"llama_server_url\": os.getenv(\"LLAMA_SERVER_URL\", \"http://127.0.0.1:8080\"),\n",
                "}\n",
                "\n",
                "print(\"=== EXPERIMENT CONFIGURATION & PROVENANCE ===\")\n",
                "for k, v in EXPERIMENT.items():\n",
                "    print(f\"{k:<24}: {v}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 2 — Environment & Hardware Audit\n",
                "\n",
                "Ghi nhận cấu hình phần cứng, phiên bản PyTorch/CUDA, và lưu vào `results/w3_qwen3vl_baseline/environment.json`."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import torch\n",
                "import platform\n",
                "\n",
                "print(\"=== HARDWARE & RUNTIME ENVIRONMENT ===\")\n",
                "print(f\"OS Platform           : {platform.platform()}\")\n",
                "print(f\"Python Version        : {platform.python_version()}\")\n",
                "print(f\"PyTorch Version       : {torch.__version__}\")\n",
                "print(f\"CUDA Available        : {torch.cuda.is_available()}\")\n",
                "\n",
                "if torch.cuda.is_available():\n",
                "    for d in range(torch.cuda.device_count()):\n",
                "        prop = torch.cuda.get_device_properties(d)\n",
                "        print(f\"  GPU [{d}]             : {prop.name} ({prop.total_memory / (1024**3):.2f} GB VRAM)\")\n",
                "else:\n",
                "    print(\"Local runtime is CPU/WSL. Inference is forwarded to remote/local llama-server via HTTP.\")\n",
                "\n",
                "print(f\"Target llama-server   : {EXPERIMENT['llama_server_url']}\")\n",
                "print(f\"Dataset Directory     : {find_data_dir()}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 3 — Server Health & Backend Preflight Check\n",
                "\n",
                "Kiểm tra `/health` và `/v1/models`, xác nhận backend đang chạy và **tuyệt đối không sử dụng MockRunner ngầm**."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "runner = Qwen3VLRunner(\n",
                "    model_name=EXPERIMENT[\"research_model_name\"],\n",
                "    backend_model_id=EXPERIMENT[\"backend_model_id\"],\n",
                "    base_url=EXPERIMENT[\"llama_server_url\"],\n",
                "    config={\n",
                "        \"temperature\": EXPERIMENT[\"temperature\"],\n",
                "        \"seed\": EXPERIMENT[\"seed\"],\n",
                "        \"max_output_tokens\": EXPERIMENT[\"max_tokens\"],\n",
                "    },\n",
                "    mode=\"llama_cpp\",\n",
                ")\n",
                "\n",
                "health_status = runner.check_health()\n",
                "print(\"Health Check Status:\", json.dumps(health_status, indent=2, ensure_ascii=False))\n",
                "\n",
                "# Kiểm tra các điều kiện tiên quyết (Preflight Assertions)\n",
                "assert runner.mode == \"llama_cpp\", f\"Runner mode must be 'llama_cpp', got {runner.mode}\"\n",
                "assert not runner.is_mock, \"LEAKAGE INTEGRITY VIOLATION: MockRunner is active!\"\n",
                "print(\"\\nPREFLIGHT SUCCESS: Runner is connected to real llama-server with zero-mock enforcement.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 4 — Clean Input Contract Validation\n",
                "\n",
                "Xác minh rằng `VMMUAdapter.build_model_input` chỉ trích xuất `image` và `prompt`. Mọi trường `ID`, `image_path`, `ground_truth`, `subject` bị loại trừ hoàn toàn khỏi input của mô hình để ngăn rò rỉ đáp án từ filename."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "sample_record = next(iter_vqa_records(split=EXPERIMENT[\"split\"]))\n",
                "model_input = VMMUAdapter.build_model_input(sample_record, prompt_language=EXPERIMENT[\"prompt_language\"])\n",
                "eval_metadata = VMMUAdapter.build_evaluator_metadata(sample_record)\n",
                "\n",
                "print(\"Model Input Keys     :\", list(model_input.keys()))\n",
                "print(\"Evaluator Metadata   :\", list(eval_metadata.keys()))\n",
                "\n",
                "assert \"ground_truth\" not in model_input, \"LEAKAGE DETECTED: ground_truth in model_input!\"\n",
                "assert \"ID\" not in model_input, \"LEAKAGE DETECTED: ID in model_input!\"\n",
                "assert \"image_path\" not in model_input, \"LEAKAGE DETECTED: image_path in model_input!\"\n",
                "assert \"subject\" not in model_input, \"LEAKAGE DETECTED: subject in model_input!\"\n",
                "print(\"\\nCONTRACT VERIFIED: Clean Input Contract strictly upheld.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 5 — Smoke Test & Visual Inspection\n",
                "\n",
                "Chạy thử 1 mẫu thực tế để kiểm tra toàn bộ pipeline: nạp ảnh nhúng từ Parquet, gửi request, nhận HTTP 200, đo token và độ trễ."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "print(f\"Smoke Sample ID     : {eval_metadata['id']}\")\n",
                "print(f\"Subject             : {eval_metadata['subject']}\")\n",
                "print(f\"Ground Truth        : {eval_metadata['ground_truth']}\")\n",
                "\n",
                "if model_input.get(\"image\") is not None:\n",
                "    img = model_input[\"image\"]\n",
                "    plt.figure(figsize=(4, 4))\n",
                "    plt.imshow(img)\n",
                "    plt.axis('off')\n",
                "    plt.title(f\"Sample: {eval_metadata['id']}\")\n",
                "    plt.show()\n",
                "\n",
                "print(\"Executing smoke inference on backend...\")\n",
                "smoke_res = runner.generate(model_input)\n",
                "smoke_text = smoke_res[\"content\"]\n",
                "smoke_ans = extract_answer_from_text(smoke_text)\n",
                "smoke_corr = check_answer_correctness(smoke_ans, eval_metadata[\"ground_truth\"])\n",
                "\n",
                "print(\"\\n=== SMOKE TEST RESPONSE ===\")\n",
                "print(f\"Raw Output          : {smoke_text}\")\n",
                "print(f\"Parsed Answer       : {smoke_ans}\")\n",
                "print(f\"Ground Truth        : {eval_metadata['ground_truth']}\")\n",
                "print(f\"Correctness         : {smoke_corr}\")\n",
                "print(f\"Prompt Tokens       : {smoke_res.get('prompt_tokens')}\")\n",
                "print(f\"Completion Tokens   : {smoke_res.get('completion_tokens')}\")\n",
                "print(f\"Latency             : {smoke_res.get('latency_ms', 0):.1f} ms\")\n",
                "\n",
                "assert smoke_text, \"Smoke test failed: Empty response!\"\n",
                "assert smoke_res.get('latency_ms', 0) > 0, \"Latency measurement missing!\"\n",
                "print(\"\\nSMOKE TEST PASSED: Pipeline end-to-end verified.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 6 — Repeated-Run Consistency Test\n",
                "\n",
                "Thực hiện 3 lần chạy liên tiếp trên cùng 1 mẫu với `seed=3407, temperature=0.0`. Ghi nhận độ nhất quán qua các lần chạy lặp lại (Repeated-Run Consistency)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "print(\"Testing repeated-run consistency across 3 consecutive calls...\")\n",
                "rep_outputs = []\n",
                "\n",
                "for run_idx in range(1, 4):\n",
                "    res = runner.generate(model_input)\n",
                "    text = res[\"content\"].strip()\n",
                "    rep_outputs.append(text)\n",
                "    print(f\"Run {run_idx}: length={len(text)} chars | latency={res.get('latency_ms', 0):.1f}ms\")\n",
                "\n",
                "is_consistent = (rep_outputs[0] == rep_outputs[1] == rep_outputs[2])\n",
                "if is_consistent:\n",
                "    print(\"\\nSUCCESS: Repeated-run consistency confirmed! Identical outputs across all 3 runs.\")\n",
                "else:\n",
                "    print(\"\\nNOTE: Minor variations observed between runs (expected under certain hardware/quantization conditions):\")\n",
                "    for idx, o in enumerate(rep_outputs):\n",
                "        print(f\"  Run {idx+1}: {o[:120]}...\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 7 — Lock Evaluation Manifest\n",
                "\n",
                "Khóa thứ tự mẫu cố định vào `results/manifests/vmmu_full_vqa_manifest.csv` theo Section 3 của Plan để đảm bảo các thí nghiệm đối chứng (text-only, ViEGA agent) sau này sử dụng cùng một danh sách mẫu."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "evaluator = VMMUEvaluator(\n",
                "    runner=runner,\n",
                "    output_dir=EXPERIMENT[\"output_dir\"],\n",
                "    manifest_path=EXPERIMENT[\"manifest_path\"],\n",
                "    prompt_language=EXPERIMENT[\"prompt_language\"],\n",
                "    split=EXPERIMENT[\"split\"],\n",
                ")\n",
                "\n",
                "manifest_df = evaluator.create_or_load_manifest()\n",
                "print(f\"Manifest Total Samples: {len(manifest_df)}\")\n",
                "print(\"Sample distribution across subjects:\")\n",
                "print(manifest_df[\"subject\"].value_counts())"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 8 — One-Pass Inference with Incremental Flush & Resume\n",
                "\n",
                "Thực hiện một lượt chạy tuần tự duy nhất với `tqdm` monitor. Kết quả từng mẫu được ghi ngay vào `predictions.jsonl`. Nếu chạy lại, hàm sẽ tự động bỏ qua các mẫu đã hoàn thành."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Đặt số lượng mẫu muốn chạy (None = toàn bộ 2.548 mẫu, hoặc đặt số lượng cụ thể như 100, 300, 2548)\n",
                "EVAL_LIMIT = None  # Đổi thành số nguyên nếu muốn giới hạn, ví dụ 50 hoặc 300\n",
                "\n",
                "print(f\"Launching One-Pass Baseline Evaluation (Target: {EVAL_LIMIT or 'FULL 2,548'})...\")\n",
                "run_results = evaluator.run_one_pass(\n",
                "    limit=EVAL_LIMIT,\n",
                "    condition=\"multimodal\",\n",
                "    checkpoints=[5, 20, 50, 100, 300, 500, 1000, 2548],\n",
                ")\n",
                "\n",
                "print(\"\\nOne-pass inference phase finished!\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 9 — Offline Checkpoint Analysis (Cumulative Evaluation Curve)\n",
                "\n",
                "Rút trích các mốc thống kê prefix (`5, 20, 50, 100, 300, 500, 1000, 2548`) từ tập dữ liệu dự đoán đã lưu hoàn toàn offline, tính toán khoảng tin cậy 95% (Wilson CI)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "checkpoint_df = run_results[\"checkpoints\"]\n",
                "print(\"=== CUMULATIVE CHECKPOINT METRICS (WITH 95% WILSON CI) ===\")\n",
                "display_cols = [\"N\", \"accuracy_pct\", \"ci_95\", \"valid_rate\", \"avg_latency_ms\", \"avg_completion_tokens\", \"throughput_tok_s\"]\n",
                "display(checkpoint_df[display_cols])"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 10 — Cumulative Evaluation Curve Figures\n",
                "\n",
                "Vẽ và lưu trữ 3 biểu đồ nghiên cứu:\n",
                "1. `cumulative_accuracy_curve.png`: Đường cong độ chính xác tích lũy kèm miền bóng khoảng tin cậy 95%.\n",
                "2. `cumulative_latency_curve.png`: Độ ổn định thời gian trễ.\n",
                "3. `cumulative_token_curve.png`: Chiều dài token sinh ra."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "figs_dir = Path(EXPERIMENT[\"output_dir\"]) / \"figures\"\n",
                "figs_dir.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "# 1. Cumulative Accuracy Curve with 95% CI\n",
                "fig_acc = generate_cumulative_accuracy_curve(\n",
                "    checkpoint_df,\n",
                "    output_path=figs_dir / \"cumulative_accuracy_curve.png\",\n",
                ")\n",
                "plt.show()\n",
                "\n",
                "# 2. Cumulative Latency Curve\n",
                "fig_lat = generate_cumulative_latency_curve(\n",
                "    checkpoint_df,\n",
                "    output_path=figs_dir / \"cumulative_latency_curve.png\",\n",
                ")\n",
                "plt.show()\n",
                "\n",
                "# 3. Cumulative Token Curve\n",
                "fig_tok = generate_cumulative_token_curve(\n",
                "    checkpoint_df,\n",
                "    output_path=figs_dir / \"cumulative_token_curve.png\",\n",
                ")\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 11 — Artifact Verification & Summary\n",
                "\n",
                "Xác nhận cấu trúc thư mục lưu trữ artifacts đầy đủ theo tiêu chuẩn Section 16."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "out_path = Path(EXPERIMENT[\"output_dir\"])\n",
                "print(f\"=== SAVED EXPERIMENT ARTIFACTS IN {out_path} ===\")\n",
                "for item in sorted(out_path.rglob(\"*\")):\n",
                "    if item.is_file():\n",
                "        rel = item.relative_to(out_path)\n",
                "        size_kb = item.stat().st_size / 1024\n",
                "        print(f\"  {str(rel):<35} ({size_kb:.1f} KB)\")\n",
                "\n",
                "print(\"\\nSUCCESS: Baseline one-pass evaluation complete! Proceed to W3_03_VMMU_Baseline_Analysis.ipynb for in-depth error taxonomy.\")"
            ]
        }
    ]

    notebook = {
        "cells": cells,
        "metadata": {
            "language_info": {
                "name": "python",
                "version": "3.10"
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    out_path = Path(__file__).resolve().parent.parent.parent / "notebooks" / "W3_02_VMMU_Evaluation_Reproduction.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)
    print(f"Generated {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    create_w3_02_notebook()
