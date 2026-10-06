"""Build set M: a stratified sample of MMMU-Pro `vision` (question rendered inside the image, like VMMU).

Writes
  data/data/mmmu_pro_vision-00000-of-00001.parquet   (same columns as VMMU full_vqa, so the pipeline is reused)
  results/thesis/sets/M.csv

Protocol transfer, not leaderboard replication: items get VMMU's own answer instruction
("Trả lời câu hỏi trắc nghiệm trong hình. ... {Z}."), so every condition/intervention prompt is byte-identical
in wording across the two benchmarks; only the benchmark content changes.

Run: python scripts/build_mmmu_pro_set.py [--n 150] [--seed 3407]
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths  # noqa: E402

ROWS_API = "https://datasets-server.huggingface.co/rows"
VMMU_LETTER_PROMPT = ("Trả lời câu hỏi trắc nghiệm trong hình. Ghi đáp án bạn chọn trong dấu ngoặc nhọn "
                      "với chữ cái tương ứng, ví dụ: {Z}.")


def fetch_index(client: httpx.Client) -> list:
    rows, offset = [], 0
    while True:
        r = client.get(ROWS_API, params={"dataset": "MMMU/MMMU_Pro", "config": "vision", "split": "test",
                                         "offset": offset, "length": 100})
        r.raise_for_status()
        batch = r.json()["rows"]
        rows += [b["row"] for b in batch]
        if len(batch) < 100:
            return rows
        offset += 100
        time.sleep(0.3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()
    with httpx.Client(timeout=60, follow_redirects=True) as client:
        index = fetch_index(client)
        print("MMMU-Pro vision rows:", len(index))
        by_subject = defaultdict(list)
        for r in index:
            by_subject[r["subject"]].append(r)
        caps = {s: len(v) for s, v in by_subject.items()}
        alloc = data._largest_remainder({s: float(c) for s, c in caps.items()}, args.n, caps)
        rng = random.Random(args.seed)
        chosen = []
        for s in sorted(by_subject):
            chosen += rng.sample(sorted(by_subject[s], key=lambda r: r["id"]), alloc[s])
        table_rows, set_rows = [], []
        for r in chosen:
            img = client.get(r["image"]["src"])
            img.raise_for_status()
            sid = f"MMMUPro_{r['id']}"
            table_rows.append({"ID": sid, "vn_prompt": VMMU_LETTER_PROMPT, "ground_truth": r["answer"].strip(),
                               "subject": r["subject"], "multiple_question": False,
                               "image": {"bytes": img.content, "path": None}})
            set_rows.append({"sample_id": sid, "set": "M", "subject": r["subject"], "visual_type": "", "question_type": "",
                             "baseline_correct": "", "stratum": r["subject"],
                             "inclusion_prob": round(alloc[r["subject"]] / caps[r["subject"]], 6)})
    out = paths.DATA_DIR / "mmmu_pro_vision-00000-of-00001.parquet"
    pq.write_table(pa.Table.from_pylist(table_rows), out)
    data.write_set(set_rows, paths.SETS_DIR / "M.csv")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) and M.csv: {len(set_rows)} items, {len(by_subject)} subjects")


if __name__ == "__main__":
    main()
