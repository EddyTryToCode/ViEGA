"""Generator script for notebooks/W3_04_VMMU_Visual_Dependency.ipynb conforming to W3_02_FULL_BASELINE_ONE_PASS_PLAN Section 19."""

import json
from pathlib import Path


def create_w3_04_notebook():
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# W3.04 — Visual Dependency & Text-Only Control Experiment\n",
                "\n",
                "**Câu hỏi nghiên cứu cốt lõi (Core Research Question):**\n",
                "> *Mô hình đa phương thức Qwen3-VL thực sự phụ thuộc bao nhiêu vào hình ảnh để giải bài toán VMMU so với suy đoán từ tiên nghiệm văn bản (language shortcuts / priors)?*\n",
                "\n",
                "**Thiết kế thí nghiệm kiểm soát (Redesigned Controlled Experiment per Section 19):**\n",
                "- **Tránh sai lầm thiết kế ngây thơ:** Không chỉ đơn thuần gán `image=None` trên prompt chứa câu *\"Trả lời câu hỏi trắc nghiệm trong hình...\"* vì câu hỏi gốc nằm trong hình ảnh.\n",
                "- **Sử dụng biến thể văn bản chuẩn:** Nạp câu hỏi từ phân tách **`text_only_vqa`** chính thức của benchmark VMMU (nơi nội dung câu hỏi và các phương án đã được số hóa văn bản đầy đủ).\n",
                "- **Khóa danh sách mẫu (Paired Comparison):** Cả hai điều kiện đều chạy trên cùng một danh sách mẫu đã khóa trong `results/manifests/vmmu_full_vqa_manifest.csv` và ghép cặp đối sánh theo `sample_id`.\n",
                "\n",
                "**Chỉ số đo lường phụ thuộc thị giác (Visual Dependency Index - VDI):**\n",
                "$$\\text{VDI} = \\frac{\\text{Accuracy}_{\\text{Multimodal}} - \\text{Accuracy}_{\\text{Text-Only}}}{\\text{Accuracy}_{\\text{Multimodal}}}$$\n",
                "- $\\text{VDI} > 0.5$: Môn học phụ thuộc cao vào thông tin thị giác (Vision-critical).\n",
                "- $\\text{VDI} \\approx 0.0$: Môn học có thể giải qua kiến thức văn bản mà không cần hình ảnh."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 1 — Setup & Environment Configuration"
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
                "from tqdm.auto import tqdm\n",
                "\n",
                "# Thêm đường dẫn project root vào sys.path\n",
                "project_root = Path(\"..\").resolve()\n",
                "if str(project_root) not in sys.path:\n",
                "    sys.path.insert(0, str(project_root))\n",
                "\n",
                "from src.models.runners.qwen_runner import Qwen3VLRunner\n",
                "from src.benchmark.vmmu_adapter import VMMUAdapter\n",
                "from src.data.loader import load_vqa_dataframe, iter_vqa_records\n",
                "from src.evaluation.scorer import extract_answer_from_text, check_answer_correctness\n",
                "from src.evaluation.metrics import compute_overall_metrics, compute_subject_metrics\n",
                "from src.analysis.baseline import load_predictions, generate_multimodal_vs_textonly_chart\n",
                "\n",
                "EXPERIMENT_CONFIG = {\n",
                "    \"research_model_name\": \"Qwen/Qwen3-VL-8B-Instruct\",\n",
                "    \"backend_model_id\": None,\n",
                "    \"temperature\": 0.0,\n",
                "    \"seed\": 3407,\n",
                "    \"max_tokens\": 4096,\n",
                "    \"manifest_path\": project_root / \"results\" / \"manifests\" / \"vmmu_full_vqa_manifest.csv\",\n",
                "    \"baseline_pred_path\": project_root / \"results\" / \"w3_qwen3vl_baseline\" / \"predictions.jsonl\",\n",
                "    \"output_dir\": project_root / \"results\" / \"w3_qwen3vl_visual_dependency\",\n",
                "    \"llama_server_url\": os.getenv(\"LLAMA_SERVER_URL\", \"http://127.0.0.1:8080\"),\n",
                "}\n",
                "\n",
                "EXPERIMENT_CONFIG[\"output_dir\"].mkdir(parents=True, exist_ok=True)\n",
                "figures_dir = EXPERIMENT_CONFIG[\"output_dir\"] / \"figures\"\n",
                "figures_dir.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "print(\"Visual Dependency Controlled Experiment Initialized.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 2 — Runner Initialization & Preflight"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "runner = Qwen3VLRunner(\n",
                "    model_name=EXPERIMENT_CONFIG[\"research_model_name\"],\n",
                "    backend_model_id=EXPERIMENT_CONFIG[\"backend_model_id\"],\n",
                "    base_url=EXPERIMENT_CONFIG[\"llama_server_url\"],\n",
                "    config={\n",
                "        \"temperature\": EXPERIMENT_CONFIG[\"temperature\"],\n",
                "        \"seed\": EXPERIMENT_CONFIG[\"seed\"],\n",
                "        \"max_output_tokens\": EXPERIMENT_CONFIG[\"max_tokens\"],\n",
                "    },\n",
                "    mode=\"llama_cpp\",\n",
                ")\n",
                "\n",
                "health = runner.check_health()\n",
                "print(\"Runner Health Status:\", health.get(\"status\"))\n",
                "assert runner.mode == \"llama_cpp\", \"Runner must use real llama_cpp mode.\"\n",
                "assert not runner.is_mock, \"MockRunner forbidden in research experiment.\""
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 3 — Load Manifest & Condition A (Multimodal Baseline)\n",
                "\n",
                "Tái sử dụng kết quả dự đoán Condition A (Multimodal) từ `w3_qwen3vl_baseline/predictions.jsonl` tương ứng với manifest đã khóa."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "manifest_path = EXPERIMENT_CONFIG[\"manifest_path\"]\n",
                "if not manifest_path.exists():\n",
                "    raise FileNotFoundError(f\"Manifest not found at {manifest_path}. Run W3_02 first!\")\n",
                "\n",
                "manifest_df = pd.read_csv(manifest_path)\n",
                "print(f\"Loaded manifest: {len(manifest_df)} samples.\")\n",
                "\n",
                "baseline_preds_path = EXPERIMENT_CONFIG[\"baseline_pred_path\"]\n",
                "if not baseline_preds_path.exists():\n",
                "    raise FileNotFoundError(f\"Baseline predictions not found at {baseline_preds_path}. Run W3_02 first!\")\n",
                "\n",
                "preds_multi_raw = load_predictions(baseline_preds_path)\n",
                "# Tạo tra cứu theo sample_id\n",
                "multi_by_id = {str(p.get('sample_id') or p.get('id')): p for p in preds_multi_raw}\n",
                "print(f\"Loaded {len(multi_by_id)} Multimodal (Condition A) predictions.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 4 — Execution: Condition B (Text-Only Control)\n",
                "\n",
                "Nạp văn bản câu hỏi từ `text_only_vqa` của VMMU (đã có nội dung câu hỏi bằng chữ), chạy mô hình không kèm ảnh."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Nạp dataset text_only_vqa\n",
                "print(\"Loading text_only_vqa dataset split...\")\n",
                "df_text_only = load_vqa_dataframe(split=\"text_only_vqa\")\n",
                "print(f\"text_only_vqa rows: {len(df_text_only)}\")\n",
                "\n",
                "text_only_by_id = {}\n",
                "for _, row in df_text_only.iterrows():\n",
                "    sid = str(row[\"ID\"])\n",
                "    text_only_by_id[sid] = row.to_dict()\n",
                "\n",
                "# Kiểm tra resume status cho Condition B\n",
                "text_pred_file = EXPERIMENT_CONFIG[\"output_dir\"] / \"predictions_text_only.jsonl\"\n",
                "completed_text_ids = set()\n",
                "existing_text_preds = []\n",
                "if text_pred_file.exists():\n",
                "    existing_text_preds = load_predictions(text_pred_file)\n",
                "    completed_text_ids = {str(p.get('sample_id') or p.get('id')) for p in existing_text_preds}\n",
                "print(f\"Resume status: {len(completed_text_ids)} Condition B samples already evaluated.\")\n",
                "\n",
                "# Lọc danh sách mẫu cần đánh giá đối chứng\n",
                "paired_sample_ids = [sid for sid in manifest_df[\"sample_id\"].astype(str) if sid in multi_by_id and sid in text_only_by_id]\n",
                "print(f\"Total Paired Samples Available for Control Experiment: {len(paired_sample_ids)}\")\n",
                "\n",
                "# Chạy inference Condition B với tqdm và incremental append\n",
                "with open(text_pred_file, \"a\", encoding=\"utf-8\") as f_out:\n",
                "    pbar = tqdm(paired_sample_ids, desc=\"Condition B (Text-Only)\", unit=\"sample\")\n",
                "    for sid in pbar:\n",
                "        if sid in completed_text_ids:\n",
                "            continue\n",
                "\n",
                "        rec = text_only_by_id[sid]\n",
                "        # Clean input: Không có ảnh, prompt lấy từ vn_prompt của text_only_vqa\n",
                "        model_input = {\n",
                "            \"image\": None,\n",
                "            \"prompt\": rec.get(\"vn_prompt\", \"\"),\n",
                "            \"prompt_language\": \"vn\",\n",
                "        }\n",
                "        eval_meta = VMMUAdapter.build_evaluator_metadata(rec)\n",
                "\n",
                "        res = runner.generate(model_input)\n",
                "        parsed = extract_answer_from_text(res[\"content\"])\n",
                "        corr = check_answer_correctness(parsed, eval_meta[\"ground_truth\"])\n",
                "\n",
                "        pred_rec = VMMUAdapter.create_prediction_record(\n",
                "            sample_id=sid,\n",
                "            model_name=runner.model_name,\n",
                "            backend_model_id=runner.backend_model_id,\n",
                "            prompt_language=\"vn\",\n",
                "            raw_output=res[\"content\"],\n",
                "            parsed_answer=parsed,\n",
                "            ground_truth=eval_meta[\"ground_truth\"],\n",
                "            subject=eval_meta[\"subject\"],\n",
                "            is_correct=corr,\n",
                "            prompt_tokens=res.get(\"prompt_tokens\", 0),\n",
                "            completion_tokens=res.get(\"completion_tokens\", 0),\n",
                "            total_tokens=res.get(\"total_tokens\", 0),\n",
                "            latency_ms=res.get(\"latency_ms\", 0.0),\n",
                "            condition=\"text_only\",\n",
                "            backend=\"llama.cpp\",\n",
                "        )\n",
                "\n",
                "        f_out.write(json.dumps(pred_rec, ensure_ascii=False) + \"\\n\")\n",
                "        f_out.flush()\n",
                "        existing_text_preds.append(pred_rec)\n",
                "        completed_text_ids.add(sid)\n",
                "\n",
                "print(f\"\\nCondition B execution finished. Total evaluated: {len(existing_text_preds)}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 5 — Paired Quantitative Comparison (Overall & Δ Accuracy)\n",
                "\n",
                "So sánh hiệu năng giữa hai điều kiện trên các cặp mẫu tương ứng (`paired by sample_id`)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "text_by_id = {str(p.get('sample_id') or p.get('id')): p for p in existing_text_preds}\n",
                "common_ids = sorted(list(set(multi_by_id.keys()) & set(text_by_id.keys())))\n",
                "\n",
                "matched_multi = [multi_by_id[sid] for sid in common_ids]\n",
                "matched_text = [text_by_id[sid] for sid in common_ids]\n",
                "\n",
                "m_multi = compute_overall_metrics(matched_multi)\n",
                "m_text = compute_overall_metrics(matched_text)\n",
                "\n",
                "acc_m = m_multi[\"accuracy\"]\n",
                "acc_t = m_text[\"accuracy\"]\n",
                "delta_acc = acc_m - acc_t\n",
                "vdi_overall = (delta_acc / acc_m) if acc_m > 0 else 0.0\n",
                "\n",
                "comparison_df = pd.DataFrame([\n",
                "    {\n",
                "        \"Condition\": \"Condition A: Multimodal (Image + Text)\",\n",
                "        \"Accuracy\": f\"{acc_m * 100:.2f}%\",\n",
                "        \"95% Wilson CI\": m_multi[\"ci_95_str\"],\n",
                "        \"Valid Rate\": f\"{m_multi['valid_rate'] * 100:.2f}%\",\n",
                "        \"Avg Latency (ms)\": m_multi[\"avg_latency_ms\"],\n",
                "        \"Avg Tokens\": m_multi[\"avg_completion_tokens\"],\n",
                "    },\n",
                "    {\n",
                "        \"Condition\": \"Condition B: Text-Only (Ablated Visual Input)\",\n",
                "        \"Accuracy\": f\"{acc_t * 100:.2f}%\",\n",
                "        \"95% Wilson CI\": m_text[\"ci_95_str\"],\n",
                "        \"Valid Rate\": f\"{m_text['valid_rate'] * 100:.2f}%\",\n",
                "        \"Avg Latency (ms)\": m_text[\"avg_latency_ms\"],\n",
                "        \"Avg Tokens\": m_text[\"avg_completion_tokens\"],\n",
                "    },\n",
                "    {\n",
                "        \"Condition\": \"Absolute Difference (Δ = Multimodal - Text-Only)\",\n",
                "        \"Accuracy\": f\"{delta_acc * 100:+.2f}%\",\n",
                "        \"95% Wilson CI\": \"--\",\n",
                "        \"Valid Rate\": f\"{(m_multi['valid_rate'] - m_text['valid_rate']) * 100:+.2f}%\",\n",
                "        \"Avg Latency (ms)\": round(m_multi[\"avg_latency_ms\"] - m_text[\"avg_latency_ms\"], 2),\n",
                "        \"Avg Tokens\": round(m_multi[\"avg_completion_tokens\"] - m_text[\"avg_completion_tokens\"], 1),\n",
                "    }\n",
                "])\n",
                "\n",
                "print(f\"=== PAIRED COMPARISON RESULTS (N = {len(common_ids)} SAMPLES) ===\")\n",
                "display(comparison_df)\n",
                "print(f\"\\nOverall Visual Dependency Index (VDI): {vdi_overall:.3f}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 6 — Per-Subject Visual Dependency Breakdown\n",
                "\n",
                "Phân tích môn học nào thực sự cần hình ảnh để giải bài và môn học nào có thể giải thông qua văn bản (text shortcut)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "subj_multi = compute_subject_metrics(matched_multi)\n",
                "subj_text = compute_subject_metrics(matched_text)\n",
                "\n",
                "merged = pd.merge(\n",
                "    subj_multi[[\"subject\", \"N\", \"accuracy\", \"ci_95_str\"]],\n",
                "    subj_text[[\"subject\", \"accuracy\", \"ci_95_str\"]],\n",
                "    on=\"subject\",\n",
                "    suffixes=(\"_multimodal\", \"_textonly\"),\n",
                ")\n",
                "\n",
                "merged[\"delta_accuracy\"] = merged[\"accuracy_multimodal\"] - merged[\"accuracy_textonly\"]\n",
                "merged[\"vdi\"] = merged.apply(\n",
                "    lambda r: (r[\"delta_accuracy\"] / r[\"accuracy_multimodal\"]) if r[\"accuracy_multimodal\"] > 0 else 0.0,\n",
                "    axis=1,\n",
                ")\n",
                "\n",
                "# Sắp xếp theo mức độ phụ thuộc thị giác giảm dần\n",
                "merged = merged.sort_values(by=\"delta_accuracy\", ascending=False).reset_index(drop=True)\n",
                "\n",
                "display_df = merged.copy()\n",
                "display_df[\"accuracy_multimodal\"] = display_df[\"accuracy_multimodal\"].apply(lambda x: f\"{x * 100:.1f}%\")\n",
                "display_df[\"accuracy_textonly\"] = display_df[\"accuracy_textonly\"].apply(lambda x: f\"{x * 100:.1f}%\")\n",
                "display_df[\"delta_accuracy\"] = display_df[\"delta_accuracy\"].apply(lambda x: f\"{x * 100:+.1f}%\")\n",
                "display_df[\"vdi\"] = display_df[\"vdi\"].apply(lambda x: f\"{x:.3f}\")\n",
                "\n",
                "print(\"=== PER-SUBJECT VISUAL DEPENDENCY TABLE (SORTED BY DELTA) ===\")\n",
                "display(display_df)\n",
                "\n",
                "# Lưu bảng vào kết quả\n",
                "merged.to_csv(EXPERIMENT_CONFIG[\"output_dir\"] / \"subject_visual_dependency.csv\", index=False)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 7 — Visual Dependency Chart (`multimodal_vs_textonly.png`)\n",
                "\n",
                "Vẽ biểu đồ so sánh hai điều kiện cho từng môn học."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "fig_path = figures_dir / \"multimodal_vs_textonly.png\"\n",
                "fig = generate_multimodal_vs_textonly_chart(\n",
                "    subj_multi,\n",
                "    subj_text,\n",
                "    output_path=fig_path,\n",
                "    title=\"VMMU Benchmark: Multimodal vs Text-Only Baseline Accuracy by Subject\",\n",
                ")\n",
                "plt.show()\n",
                "print(f\"Figure saved to: {fig_path}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 8 — Research Findings for Thesis\n",
                "\n",
                "### Kết luận khoa học:\n",
                "1. **Bằng chứng về tính đa phương thức thực thụ:** Các môn học có delta lớn chứng minh hình ảnh đóng vai trò thiết yếu, không thể giải chỉ bằng văn bản.\n",
                "2. **Khoảng cách thị giác (Visual Evidence Gap):** Mặc dù có hình ảnh, độ chính xác tổng thể vẫn còn dư địa lớn để cải thiện, chỉ ra rằng hạn chế chính nằm ở năng lực định vị và trích xuất bằng chứng thị giác chi tiết (fine-grained grounding).\n",
                "3. **Động lực xây dựng tác nhân ViEGA:** Thí nghiệm kiểm chứng sự cần thiết của một cơ chế tác nhân chủ động trích xuất bằng chứng thị giác theo vùng quan tâm (Visual Evidence Grounding) nhằm thu hẹp khoảng cách này."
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

    out_path = Path(__file__).resolve().parent.parent.parent / "notebooks" / "W3_04_VMMU_Visual_Dependency.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)
    print(f"Generated {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    create_w3_04_notebook()
