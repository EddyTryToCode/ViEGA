"""Fetch the English items of EXAMS-V on Modal, where the connection is fast, into volume viega-t-data. Same choice as docs/benchmark_02_11.md: all Chemistry and Science, Physics in fixed random order up to 500.
  modal run scripts/modal_fetch_exams_02_11.py -> results/thesis/viega/cache_02_11/exams_v_meta.json
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
image = modal.Image.debian_slim(python_version="3.11").pip_install("pyarrow", "huggingface_hub[hf_transfer]").env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
vol = modal.Volume.from_name("viega-t-data", create_if_missing=True); app = modal.App("viega-fetch-t", image=image)
INSTR = "Trả lời câu hỏi trắc nghiệm trong hình. Ghi đáp án bạn chọn trong dấu ngoặc nhọn với chữ cái tương ứng, ví dụ: {Z}."


@app.function(volumes={"/d": vol}, timeout=3600, memory=16000, cpu=4)
def fetch():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f for f in HfApi().list_repo_files("MBZUAI/EXAMS-V", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet")); rows = []
    for f in files:
        t = pq.read_table(hf_hub_download("MBZUAI/EXAMS-V", f, repo_type="dataset", cache_dir="/tmp/hf"), columns=["language", "subject", "answer_key", "sample_id", "image", "type", "figure", "graph"]); t = t.filter(pa.compute.equal(t["language"], "English"))
        for r in t.to_pylist():
            rows.append({**r, "source": f.split("/")[-1].split("-")[0]})
    rows.sort(key=lambda r: (r["source"], r["sample_id"])); phys = [i for i, r in enumerate(rows) if r["subject"] == "Physics"]; oth = [i for i, r in enumerate(rows) if r["subject"] != "Physics"]; random.Random(2026).shuffle(phys); pick = sorted(oth + phys[: 500 - len(oth)])
    ids = [f"EXAMSV_{rows[i]['subject']}_{rows[i]['source']}_{hashlib.sha256(rows[i]['sample_id'].encode()).hexdigest()[:12]}" for i in pick]; import os
    os.makedirs("/d/data", exist_ok=True); part = pa.table({"ID": ids, "vn_prompt": [INSTR] * len(ids), "ground_truth": [rows[i]["answer_key"] for i in pick], "subject": [rows[i]["subject"] for i in pick], "multiple_question": ["False"] * len(ids), "image": [rows[i]["image"] for i in pick]}); pq.write_table(part, "/d/data/full_vqa-00001-of-00002.parquet", row_group_size=20); vol.commit()
    return [dict(id=a, subject=rows[i]["subject"], source=rows[i]["source"], type=rows[i]["type"], figure=rows[i]["figure"], graph=rows[i]["graph"], key=rows[i]["answer_key"]) for a, i in zip(ids, pick)], len(rows)


@app.local_entrypoint()
def main():
    meta, n = fetch.remote(); (ROOT / "results/thesis/viega/cache_02_11/exams_v_meta.json").write_text(json.dumps(meta)); print(n, "English items;", len(meta), "chosen")
