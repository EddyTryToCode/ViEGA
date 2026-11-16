"""Freeze the split of docs/benchmark_02_11.md and build the test bundle: VMMU test items, English EXAMS-V items not used before. Labels stay in the bundle's own run; nothing here is scored.
EXAMS-V English (scripts/modal_fetch_exams_02_11.py): every item marked image_text, then text items evenly by subject in fixed random order, up to 500. All EXAMS-V splits count as new here, since none was ever used. Same answer instruction as VMMU.
python scripts/make_bench_02_11.py -> results/thesis/sets/bench_02_11.json, modal_bundle_t/
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import make_kaggle_02_11 as G  # noqa: E402
from src.thesis import bench, data, paths  # noqa: E402



def main():
    rows = json.loads((paths.BASE_DIR / "results/thesis/viega/cache_02_11/exams_v_meta.json").read_text()); assert len({r["id"] for r in rows}) == len(rows)
    img = [r for r in rows if r["type"] == "image_text"]; txt = [r for r in rows if r["type"] != "image_text"]; rng = random.Random(2026); by = {}
    for r in sorted(txt, key=lambda r: r["id"]):
        by.setdefault(r["subject"], []).append(r)
    for v in by.values():
        rng.shuffle(v)
    pick = list(img); i = 0
    while len(pick) < 500:  # fill evenly by subject
        k = sorted(by)[i % len(by)]; i += 1
        if by[k]:
            pick.append(by[k].pop())
    ids = sorted(r["id"] for r in pick); print("EXAMS-V English", len(rows), "chosen", len(ids), Counter(r["subject"] for r in pick), Counter(r["type"] for r in pick), Counter(r["key"] for r in pick))
    base = [json.loads(l) for l in open(paths.BASELINE_THINKING_PREDICTIONS)]; allv = [r["sample_id"] for r in base]; used = {k: {r["sample_id"] for r in data.read_set(k)} for k in "HXTF"}; e12 = {json.loads(l)["sample_id"] for l in open(paths.RUNS_DIR / "E12/thinking/SC1/predictions.jsonl")}
    table = bench.assign(allv, used, e12, G.PILOT, G.HELD, G.HELD400, ids); assert not bench.SPLIT_FILE.exists() or json.loads(bench.SPLIT_FILE.read_text()) == table, "split already frozen and different"; bench.SPLIT_FILE.write_text(json.dumps(table, indent=0, sort_keys=True))
    lang = lambda s: "M" if s.startswith(data.MMMU_PRO_PREFIX) else ("E" if s.startswith("EXAMSV_") else "V"); print(sorted(Counter((table[s], lang(s)) for s in table).items()))
    for a in ("train", "val"):
        assert not {bench.exam(s) for s, p in table.items() if p == a and lang(s) == "V"} & {bench.exam(s) for s, p in table.items() if p == "test_vi"}
    assert not {bench.exam(s) for s, p in table.items() if p == "train" and lang(s) == "V"} & {bench.exam(s) for s, p in table.items() if p == "val" and lang(s) == "V"}
    B = ROOT / "modal_bundle_t"
    if B.exists():
        shutil.rmtree(B)
    shutil.copytree(ROOT / "src", B / "src", ignore=shutil.ignore_patterns("__pycache__", "notebook_generators")); (B / "configs").mkdir(); shutil.copy(paths.MODELS_CONFIG, B / "configs/thesis_models.yaml"); (B / "results/thesis/sets").mkdir(parents=True); (B / "data").mkdir()
    test_vi = sorted(s for s, p in table.items() if p == "test_vi"); out = paths.BASE_DIR / "results/thesis/viega/cache_02_11/test_data"; out.mkdir(parents=True, exist_ok=True); cols = ["ID", "vn_prompt", "ground_truth", "subject", "multiple_question", "image"]
    v = pa.concat_tables([pq.read_table(f, columns=cols, filters=[("ID", "in", test_vi)]) for f in data.parquet_files("full_vqa")]); assert v.num_rows == len(test_vi); pq.write_table(v, out / "full_vqa-00000-of-00002.parquet", row_group_size=20)
    subj = dict(zip(v["ID"].to_pylist(), v["subject"].to_pylist())); subj.update({r["id"]: r["subject"] for r in rows}); order = test_vi + ids; random.Random(2026).shuffle(order); man = [{"sample_id": s, "set": "", "subject": subj[s], "visual_type": "", "question_type": "", "baseline_correct": "", "stratum": subj[s], "inclusion_prob": ""} for s in order]; json.dump(man, open(B / "manifest.json", "w")); print(B.name, len(man), "test items", round((out / "full_vqa-00000-of-00002.parquet").stat().st_size / 1e6), "MB")


if __name__ == "__main__":
    main()
