"""Self-grade with one fixed code (1 means right) on every first trace of train, val and test_mmmu of docs/benchmark_02_11.md that lacks it, so every method has the same rows. Adds the E12 pages to volume viega-b-data. Nothing of test_vi or test_en is touched.
python scripts/make_modal_ask1_02_11.py -> modal_bundle_k/, results/thesis/viega/cache_02_11/e12_data/
"""
from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import make_modal_ask_02_11 as K  # noqa: E402
from src.thesis import bench, data, paths  # noqa: E402

b = K.b; RUNS = {"E4/thinking/C0": None, "E1/thinking/C0": None, "E3/thinking/C0": None, "E12/thinking/SC1": None}


def main():
    S = bench.load_split(); B = ROOT / "modal_bundle_k"
    if B.exists():
        shutil.rmtree(B)
    shutil.copytree(ROOT / "src", B / "src", ignore=shutil.ignore_patterns("__pycache__", "notebook_generators")); (B / "configs").mkdir(); shutil.copy(paths.MODELS_CONFIG, B / "configs/thesis_models.yaml"); (B / "scripts").mkdir()
    for f in ("extract_states.py", "extract_full_02_11.py"):
        shutil.copy(ROOT / "scripts" / f, B / "scripts" / f)
    rec = {r: b.jl(paths.RUNS_DIR / r / "predictions.jsonl") for r in RUNS}; PD = paths.RESULTS_DIR / "viega/probe"; have = {p.name[:-4] for p in (PD / "states_ask/ask").glob("*.npz")} & {p.name[:-4] for p in (PD / "states_ask2/swap").glob("*.npz")}; jobs = []; keep = {r: [] for r in RUNS}; e12 = []
    for run, v in rec.items():
        for s, r in v.items():
            if S.get(s) not in ("train", "val", "test_mmmu") or s in have or not (r.get("reasoning_content") or "").strip() or not (r.get("parsed_answer") or "").strip():
                continue
            if run.startswith("E3") and s in rec["E1/thinking/C0"]:
                continue
            jobs.append({"run": run, "sid": s, "frame": f"Đáp án: {{{r['parsed_answer'].strip()}}}<|im_end|>\n<|im_start|>user\n{K.ASK[0]}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", "tag": "ask1"}); keep[run].append(s)
            if run.startswith("E12"):
                e12.append(s)
    random.Random(2026).shuffle(jobs); b.write_runs(B, keep, with_reasoning=True); b.jobs_file(B / "jobs_ask1.jsonl", jobs); print(len(jobs), "jobs", {r: len(v) for r, v in keep.items()})
    out = paths.RESULTS_DIR / "viega/cache_02_11/e12_data"; out.mkdir(parents=True, exist_ok=True); cols = ["ID", "vn_prompt", "ground_truth", "subject", "multiple_question", "image"]; t = pa.concat_tables([pq.read_table(f, columns=cols, filters=[("ID", "in", e12)]) for f in data.parquet_files("full_vqa")]); pq.write_table(t, out / "full_vqa-90000-of-90001.parquet", row_group_size=20); print("E12 pages", t.num_rows, round((out / "full_vqa-90000-of-90001.parquet").stat().st_size / 1e6), "MB")


if __name__ == "__main__":
    main()
