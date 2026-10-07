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


def get_retry(client: httpx.Client, url: str, params: dict | None = None, tries: int = 8) -> httpx.Response:
    """GET with exponential backoff on 5xx / 429 / network errors (HF datasets-server is flaky under load)."""
    for k in range(tries):
        try:
            r = client.get(url, params=params)
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r
        except httpx.TransportError:
            pass
        time.sleep(min(60, 2 ** k))
    raise RuntimeError(f"giving up after {tries} tries: {url}")


def fetch_index(client: httpx.Client) -> list:
    rows, offset = [], 0
    while True:
        r = get_retry(client, ROWS_API, params={"dataset": "MMMU/MMMU_Pro", "config": "vision", "split": "test",
                                                "offset": offset, "length": 100})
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
    ap.add_argument("--set-name", default="M", help="set file name; 'MF' = the full benchmark (--n 1730)")
    ap.add_argument("--no-images", action="store_true", help="metadata only (local analysis machine); images stay on the GPU box")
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
            sid = f"MMMUPro_{r['id']}"
            img = None
            if not args.no_images:
                img = get_retry(client, r["image"]["src"])
            table_rows.append({"ID": sid, "vn_prompt": VMMU_LETTER_PROMPT, "ground_truth": r["answer"].strip(),
                               "subject": r["subject"], "multiple_question": False,
                               "image": {"bytes": img.content, "path": None} if img is not None else None})
            set_rows.append({"sample_id": sid, "set": args.set_name, "subject": r["subject"], "visual_type": "", "question_type": "",
                             "baseline_correct": "", "stratum": r["subject"],
                             "inclusion_prob": round(alloc[r["subject"]] / caps[r["subject"]], 6)})
    out = paths.DATA_DIR / "mmmu_pro_vision-00000-of-00001.parquet"
    pq.write_table(pa.Table.from_pylist(table_rows), out)
    data.write_set(set_rows, paths.SETS_DIR / f"{args.set_name}.csv")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) and {args.set_name}.csv: {len(set_rows)} items, {len(by_subject)} subjects")


if __name__ == "__main__":
    main()
