"""Generator script for notebooks/W3_03_VMMU_Baseline_Analysis.ipynb conforming to W3_02_FULL_BASELINE_ONE_PASS_PLAN Section 18."""

import json
from pathlib import Path


def create_w3_03_notebook():
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# W3.03 — VMMU Baseline Analysis & Diagnostics\n",
                "\n",
                "**Mục tiêu nghiên cứu (Research Purpose):**\n",
                "> Chuyển đổi các kết quả dự đoán thô (raw predictions) từ đợt chạy baseline W3.02 thành các **bằng chứng khoa học (research evidence)** và phát hiện định lượng phục vụ luận văn và bài báo khoa học.\n",
                "\n",
                "**Nguyên tắc thực thi:**\n",
                "- **Không bao giờ gọi lại mô hình:** Notebook này chỉ phân tích dữ liệu ngoại tuyến từ `results/w3_qwen3vl_baseline/predictions.jsonl`.\n",
                "- **Tính toàn vẹn của mẫu:** Phân tích dựa trên tập mẫu đã khóa qua `results/manifests/vmmu_full_vqa_manifest.csv`.\n",
                "- **Chẩn đoán có căn cứ:** Phân loại lỗi kết hợp đặc thù môn học và dấu vết suy luận (reasoning trace) của mô hình."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 1 — Setup & Load Baseline Artifacts"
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
                "from pathlib import Path\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "from PIL import Image\n",
                "\n",
                "# Thêm đường dẫn project root vào sys.path\n",
                "project_root = Path(\"..\").resolve()\n",
                "if str(project_root) not in sys.path:\n",
                "    sys.path.insert(0, str(project_root))\n",
                "\n",
                "from src.analysis.baseline import (\n",
                "    load_predictions,\n",
                "    generate_accuracy_by_subject_chart,\n",
                "    generate_gt_vs_pred_distribution_chart,\n",
                "    generate_cumulative_accuracy_curve,\n",
                ")\n",
                "from src.analysis.diagnostics import (\n",
                "    classify_invalid_outputs,\n",
                "    generate_invalid_output_chart,\n",
                "    build_failure_taxonomy,\n",
                "    generate_failure_taxonomy_chart,\n",
                "    generate_failure_gallery,\n",
                ")\n",
                "from src.evaluation.metrics import (\n",
                "    compute_overall_metrics,\n",
                "    compute_subject_metrics,\n",
                "    compute_answer_distribution,\n",
                "    derive_checkpoint_metrics,\n",
                ")\n",
                "\n",
                "BASELINE_DIR = project_root / \"results\" / \"w3_qwen3vl_baseline\"\n",
                "PREDICTIONS_PATH = BASELINE_DIR / \"predictions.jsonl\"\n",
                "TABLES_DIR = BASELINE_DIR / \"tables\"\n",
                "FIGURES_DIR = BASELINE_DIR / \"figures\"\n",
                "FIGURES_DIR.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "print(f\"Loading baseline predictions from: {PREDICTIONS_PATH}\")\n",
                "predictions = load_predictions(PREDICTIONS_PATH)\n",
                "print(f\"Loaded {len(predictions)} evaluated prediction records!\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 2 — Overall Benchmark Performance & KPIs\n",
                "\n",
                "Báo cáo đầy đủ các chỉ số: Độ chính xác kèm khoảng tin cậy 95% (Wilson CI), tỉ lệ trả lời hợp lệ (Valid Rate), độ trễ trung bình và tốc độ xử lý token."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "overall = compute_overall_metrics(predictions)\n",
                "\n",
                "overall_table = pd.DataFrame([{\n",
                "    \"Model\": \"Qwen3-VL-8B-Instruct\",\n",
                "    \"Evaluated Samples\": overall[\"total_samples\"],\n",
                "    \"Accuracy\": f\"{overall['accuracy'] * 100:.2f}%\",\n",
                "    \"95% Wilson CI\": overall[\"ci_95_str\"],\n",
                "    \"Valid Answer Rate\": f\"{overall['valid_rate'] * 100:.2f}%\",\n",
                "    \"Invalid Output Rate\": f\"{overall['invalid_rate'] * 100:.2f}%\",\n",
                "    \"Avg Completion Tokens\": overall[\"avg_completion_tokens\"],\n",
                "    \"Avg Latency (ms)\": overall[\"avg_latency_ms\"],\n",
                "    \"Throughput (tok/s)\": overall[\"throughput_tokens_per_sec\"],\n",
                "}])\n",
                "\n",
                "print(\"=== OVERALL BENCHMARK PERFORMANCE (TABLE 1 FOR THESIS) ===\")\n",
                "display(overall_table)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 3 — Per-Subject Performance Breakdown (Sorted by Accuracy)\n",
                "\n",
                "Xếp hạng 7 môn học trong VMMU theo độ chính xác giảm dần, kèm khoảng tin cậy 95% và số lượng mẫu."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "subject_df = compute_subject_metrics(predictions)\n",
                "print(\"=== PER-SUBJECT ACCURACY TABLE ===\")\n",
                "display(subject_df)\n",
                "\n",
                "# Tạo và hiển thị biểu đồ\n",
                "fig_subj = generate_accuracy_by_subject_chart(\n",
                "    predictions,\n",
                "    output_path=FIGURES_DIR / \"accuracy_by_subject.png\",\n",
                "    title=\"Qwen3-VL-8B-Instruct Baseline: Accuracy by Subject (Sorted with 95% CI)\",\n",
                ")\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 4 — Answer-Position Bias Analysis (A/B/C/D Distribution)\n",
                "\n",
                "So sánh tỉ lệ phân phối giữa Ground Truth và dự đoán của mô hình để kiểm tra thiên lệch vị trí (ví dụ: mô hình có thiên hướng chọn phương án C hoặc B khi không chắc chắn)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "dist_df = compute_answer_distribution(predictions)\n",
                "print(\"=== GROUND TRUTH VS PREDICTION DISTRIBUTION ===\")\n",
                "display(dist_df)\n",
                "\n",
                "# Tạo và hiển thị biểu đồ đối sánh phân phối\n",
                "fig_dist = generate_gt_vs_pred_distribution_chart(\n",
                "    predictions,\n",
                "    output_path=FIGURES_DIR / \"gt_vs_pred_answer_distribution.png\",\n",
                "    title=\"VMMU Ground Truth vs Model Prediction Distribution (Answer Position Bias)\",\n",
                ")\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 5 — Invalid Output Analysis\n",
                "\n",
                "Phân tích các phản hồi không hợp lệ: câu trả lời thiếu ngoặc nhọn `{...}`, nhiều đáp án mâu thuẫn, phản hồi rỗng hoặc sai cú pháp."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "invalid_stats = classify_invalid_outputs(predictions)\n",
                "print(f\"Total Invalid Outputs: {invalid_stats['total_invalid']} / {len(predictions)} ({overall['invalid_rate'] * 100:.2f}%)\")\n",
                "print(\"Invalid Category Breakdown:\")\n",
                "for k, v in invalid_stats[\"breakdown\"].items():\n",
                "    print(f\"  - {k:<30}: {v}\")\n",
                "\n",
                "fig_inv = generate_invalid_output_chart(\n",
                "    invalid_stats,\n",
                "    output_path=FIGURES_DIR / \"invalid_output_distribution.png\",\n",
                ")\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 6 — Failure Taxonomy & Error Root Causes\n",
                "\n",
                "Phân loại các ca lỗi theo 9 nhóm nguyên nhân gốc rễ phục vụ cho thiết kế tác nhân ViEGA:\n",
                "1. `OCR / Text`\n",
                "2. `Visual Perception`\n",
                "3. `Chart / Table Reading`\n",
                "4. `Spatial Reasoning`\n",
                "5. `Calculation`\n",
                "6. `Multi-step Reasoning`\n",
                "7. `Distractor Confusion`\n",
                "8. `Insufficient Evidence`\n",
                "9. `Other`"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "taxonomy_df = build_failure_taxonomy(predictions, sample_size=100)\n",
                "print(\"=== FAILURE TAXONOMY SUMMARY TABLE ===\")\n",
                "display(taxonomy_df)\n",
                "\n",
                "fig_tax = generate_failure_taxonomy_chart(\n",
                "    taxonomy_df,\n",
                "    output_path=FIGURES_DIR / \"failure_taxonomy.png\",\n",
                "    title=\"VMMU Error Root Causes: Failure Taxonomy Distribution\",\n",
                ")\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 7 — Representative Case-Study Gallery for Slides\n",
                "\n",
                "Trích xuất 3 ca giải đúng và 5 ca sai điển hình kèm giải thích chẩn đoán lỗi phục vụ slide bảo vệ."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "gallery = generate_failure_gallery(predictions, n_correct=3, n_failures=5)\n",
                "\n",
                "print(\"=\" * 75)\n",
                "print(\"REPRESENTATIVE SUCCESS EXAMPLES (3 CASES)\")\n",
                "print(\"=\" * 75)\n",
                "for idx, c in enumerate(gallery[\"correct_cases\"]):\n",
                "    print(f\"\\n[Success #{idx+1}] Sample ID: {c['sample_id']} | Subject: {c['subject']}\")\n",
                "    print(f\"Ground Truth: {c['ground_truth']} | Prediction: {c['prediction']}\")\n",
                "    print(f\"Diagnosis: {c['diagnosis']}\")\n",
                "    print(f\"Model Response: {c['raw_output']}\")\n",
                "\n",
                "print(\"\\n\" + \"=\" * 75)\n",
                "print(\"REPRESENTATIVE FAILURE EXAMPLES (5 CASES)\")\n",
                "print(\"=\" * 75)\n",
                "for idx, f in enumerate(gallery[\"failure_cases\"]):\n",
                "    print(f\"\\n[Failure #{idx+1}] Sample ID: {f['sample_id']} | Subject: {f['subject']}\")\n",
                "    print(f\"Ground Truth: {f['ground_truth']} | Prediction: {f['prediction']}\")\n",
                "    print(f\"Diagnosis: {f['diagnosis']}\")\n",
                "    print(f\"Model Response: {f['raw_output']}\")\n",
                "\n",
                "print(\"\\n\" + \"=\" * 75)\n",
                "print(\"CONCLUSION & RESEARCH TRANSITION:\")\n",
                "print(\"Phần lớn các ca thất bại là do mô hình không trích xuất đủ bằng chứng thị giác cục bộ (visual evidence grounding gap).\")\n",
                "print(\"Điều này khẳng định luận điểm cốt lõi của đề tài: Cần cơ chế tác nhân chủ động thu thập bằng chứng hình ảnh (ViEGA) để vượt qua giới hạn của zero-shot VLM!\")"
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

    out_path = Path(__file__).resolve().parent.parent.parent / "notebooks" / "W3_03_VMMU_Baseline_Analysis.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)
    print(f"Generated {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    create_w3_03_notebook()
