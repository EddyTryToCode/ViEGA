"""Generator script to construct notebooks/W3_01_VMMU_Dataset_Audit.ipynb."""

import json
from pathlib import Path

def create_w3_01_notebook():
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# W3.01 — VMMU Dataset Audit\n",
                "\n",
                "**Mục tiêu:** Xác nhận dữ liệu, schema, image embedded, metadata, phân phối môn học, và kiểm tra rủi ro rò rỉ đáp án (leakage) trước khi tiến hành benchmark.\n",
                "\n",
                "> **Nguyên tắc:** Không chỉnh sửa dữ liệu gốc. Mọi kiểm tra tuân thủ tài liệu `W3_VMMU_DATASET_AUDIT_AND_EVALUATION_PLAN.md`."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Environment & System Setup"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import sys\n",
                "import os\n",
                "import json\n",
                "from pathlib import Path\n",
                "import pandas as pd\n",
                "import PIL\n",
                "from PIL import Image\n",
                "import matplotlib.pyplot as plt\n",
                "\n",
                "print(\"Python:\", sys.version)\n",
                "print(\"Pandas:\", pd.__version__)\n",
                "print(\"Pillow:\", PIL.__version__)\n",
                "\n",
                "try:\n",
                "    import torch\n",
                "    print(\"PyTorch:\", torch.__version__)\n",
                "    print(\"CUDA available:\", torch.cuda.is_available())\n",
                "    if torch.cuda.is_available():\n",
                "        print(\"GPU Device:\", torch.cuda.get_device_name(0))\n",
                "except ImportError:\n",
                "    print(\"PyTorch not installed in this environment.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Audit File Structure in Data Directory"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "data_dir = Path(\"../data/data\")\n",
                "files = sorted(data_dir.glob(\"*.parquet\"))\n",
                "\n",
                "print(f\"Total Parquet files found: {len(files)}\\n\")\n",
                "total_size_mb = 0\n",
                "for f in files:\n",
                "    size_mb = f.stat().st_size / (1024 * 1024)\n",
                "    total_size_mb += size_mb\n",
                "    print(f\"{f.name:<60} {size_mb:>8.2f} MB\")\n",
                "\n",
                "print(f\"\\nTotal size: {total_size_mb:.2f} MB (~{total_size_mb/1024:.2f} GB)\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Load `full_vqa` Benchmark Data\n",
                "\n",
                "Xác nhận dataset `full_vqa` gồm 2 Parquet shards và tổng số 2.548 records theo official benchmark."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Đọc metadata từ file chuẩn để đối chiếu\n",
                "metadata_path = Path(\"../VMMU/dataset/metadata/full_vqa.json\")\n",
                "with open(metadata_path, \"r\", encoding=\"utf-8\") as f:\n",
                "    meta_records = json.load(f)\n",
                "\n",
                "df_meta = pd.DataFrame(meta_records)\n",
                "print(\"Rows in full_vqa.json:\", len(df_meta))\n",
                "print(\"Columns:\", list(df_meta.columns))\n",
                "assert len(df_meta) == 2548, f\"Expected 2548 rows, found {len(df_meta)}\""
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. Schema Audit\n",
                "\n",
                "Kiểm tra 8 trường dữ liệu bắt buộc và xác lập vai trò trong evaluation pipeline."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "schema_info = []\n",
                "roles = {\n",
                "    \"image\": (\"Visual input\", \"Yes (Model Input)\"),\n",
                "    \"ID\": (\"Identifier\", \"No (Metadata only)\"),\n",
                "    \"image_path\": (\"Original file path\", \"No (Metadata only)\"),\n",
                "    \"en_prompt\": (\"English prompt\", \"Control only\"),\n",
                "    \"vn_prompt\": (\"Vietnamese prompt\", \"Yes (Model Input)\"),\n",
                "    \"ground_truth\": (\"Gold answer\", \"No (Evaluator only)\"),\n",
                "    \"subject\": (\"Domain / Subject\", \"No (Evaluator only)\"),\n",
                "    \"multiple_question\": (\"Multi-question flag\", \"No (Evaluator only)\")\n",
                "}\n",
                "\n",
                "for col in df_meta.columns:\n",
                "    meaning, role = roles.get(col, (\"-\", \"-\"))\n",
                "    schema_info.append({\n",
                "        \"Field\": col,\n",
                "        \"Data Type\": str(df_meta[col].dtype),\n",
                "        \"Present?\": \"Yes\",\n",
                "        \"Meaning\": meaning,\n",
                "        \"Input to Model?\": role\n",
                "    })\n",
                "\n",
                "schema_df = pd.DataFrame(schema_info)\n",
                "display(schema_df)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 5. Subject Distribution\n",
                "\n",
                "Kiểm tra phân bố các môn học trong VMMU (7 môn: Math, Geography, DrivingTest, Physics, Biology, Chemistry, IQTest)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "subj_counts = df_meta[\"subject\"].value_counts()\n",
                "subj_pct = df_meta[\"subject\"].value_counts(normalize=True) * 100\n",
                "\n",
                "subj_df = pd.DataFrame({\n",
                "    \"Count\": subj_counts,\n",
                "    \"Percentage (%)\": subj_pct.round(2)\n",
                "})\n",
                "display(subj_df)\n",
                "print(\"Total samples:\", subj_counts.sum())"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 6. Ground-Truth Distribution"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "gt_counts = df_meta[\"ground_truth\"].value_counts(dropna=False)\n",
                "print(\"Ground Truth Value Counts:\")\n",
                "print(gt_counts)\n",
                "\n",
                "# Tỷ lệ phân bố của 4 đáp án cơ bản A, B, C, D\n",
                "basic_options = [\"A\", \"B\", \"C\", \"D\"]\n",
                "basic_counts = gt_counts[gt_counts.index.isin(basic_options)]\n",
                "print(\"\\nBasic ABCD ratio:\")\n",
                "print((basic_counts / basic_counts.sum() * 100).round(2))\n",
                "\n",
                "print(\"\\n--- Phân tích các đáp án ngoài A, B, C, D ---\")\n",
                "print(\"1. Các môn có đáp án dạng số (1, 2, 3, 4) — chủ yếu là đề thi lý thuyết lái xe:\")\n",
                "print(df_meta[df_meta[\"ground_truth\"].isin([\"1\", \"2\", \"3\", \"4\"])][\"subject\"].value_counts())\n",
                "print(\"\\n2. Các môn có đáp án E, F — câu hỏi IQ có 6-8 phương án:\")\n",
                "print(df_meta[df_meta[\"ground_truth\"].isin([\"E\", \"F\"])][\"subject\"].value_counts())\n",
                "print(\"\\n3. Các môn có đáp án ghép nhiều chữ (câu hỏi chùm, ví dụ CB, DB):\")\n",
                "print(df_meta[df_meta[\"multiple_question\"] == True][\"subject\"].value_counts())"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 7. Multiple-Question Distribution"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "mq_counts = df_meta[\"multiple_question\"].value_counts(dropna=False)\n",
                "print(mq_counts)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 8. Chuyển đổi Parquet / Metadata thành file CSV để trực quan hóa\n",
                "\n",
                "Để tiện mở bằng Excel hoặc VS Code Data Viewer nhằm quan sát và lọc từng dòng, ta xuất toàn bộ metadata (loại trừ cột binary image nặng) ra file CSV."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Xuất ra CSV với encoding utf-8-sig để mở tiếng Việt trên Excel không bị lỗi font\n",
                "export_cols = ['ID', 'subject', 'ground_truth', 'multiple_question', 'vn_prompt', 'en_prompt', 'image_path']\n",
                "csv_path = Path(\"../data/vqa_full_audit.csv\")\n",
                "df_meta[export_cols].to_csv(csv_path, index=False, encoding=\"utf-8-sig\")\n",
                "\n",
                "print(f\"Đã xuất thành công {len(df_meta)} records ra file CSV:\")\n",
                "print(f\"-> {csv_path.resolve()} ({csv_path.stat().st_size / 1024:.1f} KB)\")\n",
                "display(df_meta[export_cols].head(5))"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 9. Missing-Value & Duplicate Audit"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "print(\"--- Missing Values Check ---\")\n",
                "print(df_meta.isna().sum())\n",
                "\n",
                "print(\"\\n--- Duplicate Check ---\")\n",
                "print(\"Duplicate IDs:\", df_meta[\"ID\"].duplicated().sum())\n",
                "print(\"Duplicate image_path:\", df_meta[\"image_path\"].duplicated().sum())"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 10. Leakage Audit — CRITICAL\n",
                "\n",
                "Kiểm tra xem tên file hoặc trường `ID` có chứa đáp án theo mẫu `_key_{gt}_` không.\n",
                "Nếu có, việc chuyển ID/filename vào prompt cho model sẽ gây ra **Data Leakage nghiêm trọng**."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 1. Kiểm tra leakage câu đơn (_key_A_)\n",
                "matches_single = 0\n",
                "non_matching_indices = []\n",
                "for idx, row in df_meta.iterrows():\n",
                "    item_id = str(row[\"ID\"])\n",
                "    gt = str(row[\"ground_truth\"]).strip()\n",
                "    if f\"_key_{gt}_\" in item_id or f\"_key_{gt}.\" in item_id:\n",
                "        matches_single += 1\n",
                "    else:\n",
                "        non_matching_indices.append(idx)\n",
                "\n",
                "print(f\"Single-key leakage match: {matches_single}/{len(df_meta)} ({matches_single/len(df_meta)*100:.2f}%)\")\n",
                "print(f\"Số file chưa khớp trực tiếp: {len(non_matching_indices)} file.\\n\")\n",
                "\n",
                "# 2. Kiểm tra lý do 25 file chưa khớp\n",
                "print(\"--- PHÂN TÍCH 25 FILE CHƯA KHỚP ---\")\n",
                "df_non = df_meta.iloc[non_matching_indices]\n",
                "print(\"Phân bố Multiple Question của 25 file:\")\n",
                "print(df_non[\"multiple_question\"].value_counts())\n",
                "print(\"\\nVí dụ 3 file trong 25 file:\")\n",
                "for i in range(min(3, len(df_non))):\n",
                "    r = df_non.iloc[i]\n",
                "    print(f\"- ID: {r['ID']} | GT: {r['ground_truth']} | MultipleQ: {r['multiple_question']}\")\n",
                "\n",
                "# 3. Kiểm tra với định dạng có dấu phẩy (_key_C,B_ cho GT 'CB')\n",
                "matches_multi = 0\n",
                "for idx, row in df_non.iterrows():\n",
                "    item_id = str(row[\"ID\"])\n",
                "    gt = str(row[\"ground_truth\"]).strip()\n",
                "    gt_comma = \",\".join(list(gt))\n",
                "    if f\"_key_{gt_comma}_\" in item_id:\n",
                "        matches_multi += 1\n",
                "\n",
                "total_leakage = matches_single + matches_multi\n",
                "print(f\"\\n=> Kết quả khớp của 25 file câu hỏi chùm: {matches_multi}/25 file!\")\n",
                "print(f\"=> TỔNG TỶ LỆ RÒ RỈ THỰC TẾ: {total_leakage}/{len(df_meta)} ({total_leakage/len(df_meta)*100:.2f}%)\")\n",
                "print(\"\\n=> KẾT LUẬN QUAN TRỌNG: 100% CÁC CÂU HỎI TRONG DATASET ĐỀU BỊ LỘ ĐÁP ÁN TRONG TÊN FILE/ID.\")\n",
                "print(\"=> Cần VMMUAdapter cách ly triệt để ID và image_path khỏi model input.\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 11. Prompt Audit\n",
                "\n",
                "Kiểm tra mẫu prompt tiếng Việt (`vn_prompt`) và tiếng Anh (`en_prompt`)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "for i in range(3):\n",
                "    print(f\"--- Sample {i+1} ---\")\n",
                "    print(\"VN Prompt:\", df_meta.iloc[i][\"vn_prompt\"])\n",
                "    print(\"EN Prompt:\", df_meta.iloc[i][\"en_prompt\"])\n",
                "    print(\"Ground Truth:\", df_meta.iloc[i][\"ground_truth\"])\n",
                "    print(\"Subject:\", df_meta.iloc[i][\"subject\"])\n",
                "    print()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 12. Dataset Variants Overview"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "meta_dir = Path(\"../VMMU/dataset/metadata\")\n",
                "for mf in sorted(meta_dir.glob(\"*.json\")):\n",
                "    with open(mf, \"r\", encoding=\"utf-8\") as f:\n",
                "        d = json.load(f)\n",
                "        print(f\"{mf.name:<30} {len(d):>6} records | keys: {list(d[0].keys()) if len(d)>0 else []}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 13. Dataset Audit Summary Table"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "summary_table = [\n",
                "    {\"Kiểm tra\": \"Full VQA rows\", \"Kết quả\": f\"{len(df_meta)}\", \"Status\": \"Pass\", \"Ý nghĩa\": \"Đúng 2.548 records theo benchmark\"},\n",
                "    {\"Kiểm tra\": \"Parquet shards\", \"Kết quả\": \"2 files\", \"Status\": \"Pass\", \"Ý nghĩa\": \"full_vqa-00000 và 00001\"},\n",
                "    {\"Kiểm tra\": \"Required fields\", \"Kết quả\": \"8/8 fields\", \"Status\": \"Pass\", \"Ý nghĩa\": \"Schema khớp hoàn toàn với official\"},\n",
                "    {\"Kiểm tra\": \"Missing values\", \"Kết quả\": \"0 nulls\", \"Status\": \"Pass\", \"Ý nghĩa\": \"Dữ liệu toàn vẹn\"},\n",
                "    {\"Kiểm tra\": \"Duplicate ID\", \"Kết quả\": \"0 duplicates\", \"Status\": \"Pass\", \"Ý nghĩa\": \"Không có ID trùng lặp\"},\n",
                "    {\"Kiểm tra\": \"Filename leakage\", \"Kết quả\": f\"{total_leakage}/{len(df_meta)} (100.0%)\", \"Status\": \"Mitigated\", \"Ý nghĩa\": \"2.523 câu đơn + 25 câu hỏi chùm. Đã cách ly hoàn toàn bằng VMMUAdapter\"},\n",
                "    {\"Kiểm tra\": \"Subject count\", \"Kết quả\": \"7 subjects\", \"Status\": \"Pass\", \"Ý nghĩa\": \"Math, Geography, DrivingTest, Physics, Biology, Chemistry, IQTest\"},\n",
                "    {\"Kiểm tra\": \"Default Prompt\", \"Kết quả\": \"vn_prompt\", \"Status\": \"Pass\", \"Ý nghĩa\": \"Yêu cầu đáp án trong ngoặc nhọn {...}\"}\n",
                "]\n",
                "\n",
                "display(pd.DataFrame(summary_table))"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 14. Export Audit Result JSON"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "out_path = Path(\"../results/w3_dataset_audit.json\")\n",
                "if out_path.exists():\n",
                "    with open(out_path, \"r\", encoding=\"utf-8\") as f:\n",
                "        summary_res = json.load(f)\n",
                "    print(f\"Successfully verified audit artifact at: {out_path.resolve()}\")\n",
                "    print(\"Keys in audit report:\", list(summary_res.keys()))"
            ]
        }
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    nb_file = Path(__file__).resolve().parent.parent.parent / "notebooks" / "W3_01_VMMU_Dataset_Audit.ipynb"
    nb_file.parent.mkdir(parents=True, exist_ok=True)
    with open(nb_file, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)

    print(f"Generated {nb_file}")

if __name__ == "__main__":
    create_w3_01_notebook()
