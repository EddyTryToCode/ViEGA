"""Generator script for rich, explanatory W4_02 Frontier Comparison notebook conforming to W4_FRONTIER_API_BASELINE_CODING_PLAN.md."""

import json
from pathlib import Path


def create_w4_02_notebook():
    cells = [
        # Cell 1 — Title
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# W4.02 — VMMU Frontier & Baseline Cross-Model Comparison\n",
                "\n",
                "## Mục tiêu Nghiên cứu (Scientific Goal)\n",
                "> Đối chiếu toàn diện hiệu năng đa phương thức giữa **Mô hình nghiên cứu cục bộ (Qwen3-VL-8B)**, **Mô hình mã nguồn mở cỡ lớn (Qwen2.5-VL-32B)**, các **Frontier Commercial APIs (Google Gemini, OpenAI GPT-4o)** và các **Kết quả công bố chính thức (Published References)** trong bài báo gốc VMMU.\n",
                "\n",
                "### Nguyên tắc Liêm chính Dữ liệu (Provenance Governance):\n",
                "1. **Hoàn toàn Offline (Zero API Cost):** Notebook này chỉ đọc các file kết quả đã lưu trong `results/`, tuyệt đối không gọi lại inference.\n",
                "2. **Tách biệt Nguồn gốc Dữ liệu:**\n",
                "   - Kết quả thực nghiệm do chúng ta trực tiếp đo đạc: gán nhãn `source = \"our experiment\"`.\n",
                "   - Kết quả trích dẫn từ bài báo VMMU: gán nhãn `source = \"VMMU paper\"`.\n",
                "   - Không trộn lẫn hoặc nhầm lẫn giữa điểm số tự đo và điểm số công bố."
            ]
        },
        # Cell 2 — Environment Setup
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 1 — Thiết lập Môi trường & Thư viện Phân tích Thống kê\n",
                "\n",
                "Nạp các thư viện xử lý số liệu (`pandas`, `numpy`) và trực quan hóa dữ liệu (`matplotlib`, `seaborn`)."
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
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "\n",
                "project_root = Path(\"..\").resolve()\n",
                "if str(project_root) not in sys.path:\n",
                "    sys.path.insert(0, str(project_root))\n",
                "\n",
                "print(\"=== MOI TRUONG PHAN TICH DA THIET LAP THANH CONG ===\")"
            ]
        },
        # Cell 3 — Load Published References & Local Experiments
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 2 — Thu thập Dữ liệu từ 2 Nguồn (Published Paper vs. Local Experiments)\n",
                "\n",
                "Cell này thực hiện:\n",
                "1. Khởi tạo danh sách kết quả công bố chính thức từ bài báo gốc VMMU (GPT-4o, Gemini 1.5 Pro, Claude 3.5 Sonnet, Qwen2-VL-72B).\n",
                "2. Tự động quét toàn bộ thư mục kết quả thực nghiệm cục bộ:\n",
                "   - `results/w3_qwen3vl_baseline/`: Kết quả của mô hình backbone Qwen3-VL-8B.\n",
                "   - `results/w3_qwen25vl32b_baseline/`: Kết quả của mô hình lớn Qwen2.5-VL-32B.\n",
                "   - `results/frontier/*`: Kết quả của các Frontier APIs (Gemini, GPT-4o, OpenRouter)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Published VMMU Reference Baselines (Nguồn: Bài báo VMMU chính thức)\n",
                "published_records = [\n",
                "    {\"model\": \"GPT-4o (2024-05)\", \"provider\": \"OpenAI\", \"accuracy\": 66.8, \"source\": \"VMMU paper\", \"type\": \"Frontier API\"},\n",
                "    {\"model\": \"Claude 3.5 Sonnet\", \"provider\": \"Anthropic\", \"accuracy\": 65.5, \"source\": \"VMMU paper\", \"type\": \"Frontier API\"},\n",
                "    {\"model\": \"Gemini 1.5 Pro\", \"provider\": \"Google\", \"accuracy\": 64.2, \"source\": \"VMMU paper\", \"type\": \"Frontier API\"},\n",
                "    {\"model\": \"Qwen2-VL-72B-Instruct\", \"provider\": \"Alibaba\", \"accuracy\": 63.4, \"source\": \"VMMU paper\", \"type\": \"Open Weights\"},\n",
                "    {\"model\": \"GPT-4V\", \"provider\": \"OpenAI\", \"accuracy\": 58.6, \"source\": \"VMMU paper\", \"type\": \"Frontier API\"},\n",
                "    {\"model\": \"Qwen2-VL-7B-Instruct\", \"provider\": \"Alibaba\", \"accuracy\": 52.1, \"source\": \"VMMU paper\", \"type\": \"Open Weights\"},\n",
                "]\n",
                "\n",
                "# 2. Quét tự động các kết quả thực nghiệm thực tế của chúng ta\n",
                "our_records = []\n",
                "\n",
                "# Quét baseline Qwen3-VL-8B\n",
                "qwen3_dir = project_root / \"results/w3_qwen3vl_baseline\"\n",
                "if (qwen3_dir / \"metrics.json\").exists():\n",
                "    with open(qwen3_dir / \"metrics.json\", \"r\", encoding=\"utf-8\") as f:\n",
                "        q3_m = json.load(f)\n",
                "    our_records.append({\n",
                "        \"model\": \"Qwen3-VL-8B-Instruct\",\n",
                "        \"provider\": \"Local (L4)\",\n",
                "        \"accuracy\": round(q3_m[\"overall\"][\"accuracy\"] * 100, 2),\n",
                "        \"source\": \"our experiment\",\n",
                "        \"type\": \"Research Backbone\",\n",
                "        \"n\": q3_m[\"overall\"][\"total\"],\n",
                "    })\n",
                "\n",
                "# Quét baseline Qwen2.5-VL-32B\n",
                "qwen32_dir = project_root / \"results/w3_qwen25vl_baseline\"\n",
                "if not qwen32_dir.exists():\n",
                "    qwen32_dir = project_root / \"results/w3_qwen25vl32b_baseline\"\n",
                "if (qwen32_dir / \"metrics.json\").exists():\n",
                "    with open(qwen32_dir / \"metrics.json\", \"r\", encoding=\"utf-8\") as f:\n",
                "        q32_m = json.load(f)\n",
                "    our_records.append({\n",
                "        \"model\": \"Qwen2.5-VL-32B-Instruct\",\n",
                "        \"provider\": \"Local (L4)\",\n",
                "        \"accuracy\": round(q32_m[\"overall\"][\"accuracy\"] * 100, 2),\n",
                "        \"source\": \"our experiment\",\n",
                "        \"type\": \"Large Local Model\",\n",
                "        \"n\": q32_m[\"overall\"][\"total\"],\n",
                "    })\n",
                "\n",
                "# Quét các kết quả trong results/frontier/*\n",
                "frontier_dir = project_root / \"results/frontier\"\n",
                "if frontier_dir.exists():\n",
                "    for model_subdir in sorted(frontier_dir.iterdir()):\n",
                "        if model_subdir.is_dir() and (model_subdir / \"metrics.json\").exists():\n",
                "            with open(model_subdir / \"metrics.json\", \"r\", encoding=\"utf-8\") as f:\n",
                "                fm = json.load(f)\n",
                "            our_records.append({\n",
                "                \"model\": fm.get(\"model\", model_subdir.name),\n",
                "                \"provider\": fm.get(\"provider\", \"Frontier API\"),\n",
                "                \"accuracy\": round(fm[\"overall\"][\"accuracy\"] * 100, 2),\n",
                "                \"source\": \"our experiment\",\n",
                "                \"type\": \"Frontier API (Our Run)\",\n",
                "                \"n\": fm[\"overall\"][\"total\"],\n",
                "                \"cost_usd\": fm.get(\"costs\", {}).get(\"total_cost_usd\", 0.0),\n",
                "            })\n",
                "\n",
                "all_models_df = pd.DataFrame(published_records + our_records)\n",
                "print(f\"Đã nạp {len(published_records)} mốc tham chiếu công bố và {len(our_records)} kết quả thực nghiệm thực tế.\")"
            ]
        },
        # Cell 4 — Overall Accuracy Comparison Table & Bar Chart
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 3 — So sánh Độ chính xác Tổng thể (Overall Accuracy Comparison)\n",
                "\n",
                "Bảng và biểu đồ dưới đây sắp xếp thứ hạng độ chính xác giữa tất cả các mô hình:\n",
                "- **Màu xanh đậm (`#1f77b4`)**: Kết quả do chính chúng ta chạy thực nghiệm trên manifest khóa.\n",
                "- **Màu xanh nhạt (`#aec7e8`)**: Điểm số công bố chính thức từ bài báo VMMU."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "display_df = all_models_df.sort_values(\"accuracy\", ascending=False).reset_index(drop=True)\n",
                "print(\"=== BẢNG SO SÁNH ĐỘ CHÍNH XÁC TOÀN DIỆN TRÊN VMMU ===\")\n",
                "display(display_df)\n",
                "\n",
                "# Trực quan hóa so sánh độ chính xác tổng thể\n",
                "plt.figure(figsize=(10, 5.5))\n",
                "colors = [\"#1f77b4\" if s == \"our experiment\" else \"#aec7e8\" for s in display_df[\"source\"]]\n",
                "bars = plt.barh(display_df[\"model\"], display_df[\"accuracy\"], color=colors, edgecolor=\"black\")\n",
                "plt.xlabel(\"Độ chính xác trên VMMU Full VQA (%)\", fontsize=11)\n",
                "plt.title(\"VMMU Benchmark: So sánh Frontier APIs vs. Mô hình Nội bộ vs. Bài báo Gốc\", fontsize=12, pad=12)\n",
                "plt.xlim(0, 100)\n",
                "plt.grid(axis='x', alpha=0.3)\n",
                "\n",
                "for bar in bars:\n",
                "    width = bar.get_width()\n",
                "    plt.text(width + 1.0, bar.get_y() + bar.get_height()/2, f\"{width:.1f}%\", va='center', fontsize=9)\n",
                "\n",
                "from matplotlib.patches import Patch\n",
                "legend_elements = [\n",
                "    Patch(facecolor='#1f77b4', edgecolor='black', label='Thực nghiệm của chúng ta (Our Run)'),\n",
                "    Patch(facecolor='#aec7e8', edgecolor='black', label='Công bố từ Bài báo VMMU (Published)'),\n",
                "]\n",
                "plt.legend(handles=legend_elements, loc=\"lower right\")\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        # Cell 5 — Subject-Level Comparison Matrix & Heatmap
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 4 — Ma trận Hiệu năng Chi tiết Theo 7 Môn học (Subject Performance Matrix)\n",
                "\n",
                "Bảng và Heatmap đối chiếu điểm số chi tiết trên từng môn học giữa các mô hình đã đánh giá.\n",
                "Biểu đồ này giúp trả lời:\n",
                "- Liệu mô hình Frontier (Gemini/GPT-4o) có giải quyết triệt để được các môn mà Qwen3-VL-8B gặp khó khăn (như Toán học hay Hóa học) hay không?\n",
                "- Môn học nào vẫn là thách thức chung đối với cả các mô hình thương mại mạnh nhất?"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "subject_dfs = []\n",
                "\n",
                "# 1. Đọc bảng môn học của Qwen3-VL-8B\n",
                "q3_subj_p = qwen3_dir / \"tables/subject_accuracy.csv\"\n",
                "if q3_subj_p.exists():\n",
                "    df_q3 = pd.read_csv(q3_subj_p)\n",
                "    df_q3[\"model\"] = \"Qwen3-VL-8B\"\n",
                "    subject_dfs.append(df_q3)\n",
                "\n",
                "# 2. Đọc bảng môn học của các Frontier Models\n",
                "if frontier_dir.exists():\n",
                "    for model_subdir in sorted(frontier_dir.iterdir()):\n",
                "        subj_p = model_subdir / \"tables/subject_accuracy.csv\"\n",
                "        if subj_p.exists():\n",
                "            df_f = pd.read_csv(subj_p)\n",
                "            df_f[\"model\"] = model_subdir.name\n",
                "            subject_dfs.append(df_f)\n",
                "\n",
                "if subject_dfs:\n",
                "    comb_subj = pd.concat(subject_dfs, ignore_index=True)\n",
                "    pivot_subj = comb_subj.pivot(index=\"subject\", columns=\"model\", values=\"accuracy\") * 100\n",
                "    print(\"=== MA TRẬN ĐỘ CHÍNH XÁC THEO MÔN HỌC (%) ===\")\n",
                "    display(pivot_subj.round(1))\n",
                "\n",
                "    plt.figure(figsize=(10, 5))\n",
                "    sns.heatmap(pivot_subj, annot=True, fmt=\".1f\", cmap=\"YlGnBu\", cbar_kws={'label': 'Độ chính xác (%)'})\n",
                "    plt.title(\"VMMU Subject Performance Matrix across Evaluated Models\", fontsize=12, pad=10)\n",
                "    plt.ylabel(\"Môn học / Lĩnh vực\")\n",
                "    plt.xlabel(\"Mô hình Đánh giá\")\n",
                "    plt.tight_layout()\n",
                "    plt.show()\n",
                "else:\n",
                "    print(\"Chưa tìm thấy các file subject_accuracy.csv. Hãy chạy xong benchmark trước khi vẽ ma trận.\")"
            ]
        },
        # Cell 6 — Gap Analysis
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 5 — Phân tích Khoảng cách Hiệu năng (Performance Gap $\\Delta$ Analysis)\n",
                "\n",
                "Tính toán chênh lệch điểm số $\\Delta$ so với mô hình backbone nghiên cứu **Qwen3-VL-8B-Instruct**:\n",
                "$$\\Delta = \\text{Accuracy}_{\\text{Model}} - \\text{Accuracy}_{\\text{Qwen3-VL-8B}}$$\n",
                "Con số này thể hiện chính xác khoảng cách giữa giải pháp mã nguồn mở chạy local và các API thương mại đóng."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "if len(our_records) > 1:\n",
                "    base_acc = next((r[\"accuracy\"] for r in our_records if \"Qwen3-VL-8B\" in r[\"model\"]), None)\n",
                "    if base_acc:\n",
                "        print(f\"Mô hình Tham chiếu Gốc (Research Backbone): Qwen3-VL-8B-Instruct = {base_acc:.2f}%\")\n",
                "        print(\"\\n=== KHOẢNG CÁCH HIỆU NĂNG (Δ) SO VỚI RESEARCH BACKBONE ===\")\n",
                "        for r in our_records:\n",
                "            delta = r[\"accuracy\"] - base_acc\n",
                "            sign = \"+\" if delta >= 0 else \"\"\n",
                "            print(f\"{r['model']:<30}: {r['accuracy']:>5.2f}% ({sign}{delta:>5.2f}%)\")\n",
                "else:\n",
                "    print(\"Phân tích khoảng cách sẽ tự động hiển thị khi có từ 2 mô hình hoàn thành thực nghiệm.\")"
            ]
        },
        # Cell 7 — Export Final Summary CSV
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "--- \n",
                "## Section 6 — Xuất Bảng Dữ liệu Tổng hợp So sánh (Export Comparison CSV)\n",
                "\n",
                "Lưu toàn bộ bảng dữ liệu so sánh vào file `results/frontier/cross_model_comparison_summary.csv` để dễ dàng nạp vào báo cáo LaTeX hoặc Google Sheets."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "out_summary_csv = project_root / \"results/frontier/cross_model_comparison_summary.csv\"\n",
                "out_summary_csv.parent.mkdir(parents=True, exist_ok=True)\n",
                "all_models_df.to_csv(out_summary_csv, index=False)\n",
                "print(f\" Bảng tổng hợp đối chiếu đã lưu tại: {out_summary_csv.resolve()}\")"
            ]
        },
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    out_file = project_root / "notebooks/W4_02_VMMU_Frontier_Comparison.ipynb"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)
    print(f"Notebook generated at: {out_file.resolve()}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    create_w4_02_notebook()
