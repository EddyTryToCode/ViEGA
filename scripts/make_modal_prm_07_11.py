"""Bundle for VisualPRM on Chọn (506) and Chấm (917) of docs/plan_07_11.md part B. No labels go into the bundle.
Question: cleaned OCR text. Steps: the last 8 paragraphs of Qwen's thinking (at most 3,000 characters, each at most 1,200), then the final answer line.
python scripts/make_modal_prm_07_11.py -> modal_bundle_p/ (jobs.jsonl, images.parquet)
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import score_benchmark_02_11 as B  # noqa: E402
from src.thesis import bench  # noqa: E402

M, P = B.M, B.P; MAXN, MAXC, MAXS = 8, 3000, 1200


def steps_of(r):
    rc = (r.get("reasoning_content") or "").strip(); parts = [s.strip() for s in rc.split("\n\n") if s.strip()][-MAXN:]; out, total = [], 0
    for s in reversed(parts):
        s = s[-MAXS:]
        if total + len(s) > MAXC and out:
            break
        out.insert(0, s); total += len(s)
    ans = (r.get("parsed_answer") or "?").strip() or "?"
    return out + [f"Final answer: {ans}"]


def main():
    S = bench.load_split(); d = M.D(); va = [i for i, s in enumerate(d.sid) if S.get(s) == "val" and d.src[i] not in ("E11", "X")]; pr = {r: P.ap.preds(r) for r in set(B.RUN[d.src[i]] for i in va)}; recs = {d.sid[i]: pr[B.RUN[d.src[i]]][d.sid[i]] for i in va}
    for f in ("p0", "p1"):
        for l in open(ROOT / f"results/thesis/viega/test_02_11/{f}.jsonl"):
            r = json.loads(l); recs[r["sample_id"]] = r
    ocr = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(ROOT / "results/thesis/viega/ocr_clean.jsonl")}; miss = [s for s in recs if s not in ocr]; assert not miss, len(miss)
    B_ = ROOT / "modal_bundle_p"
    if B_.exists():
        shutil.rmtree(B_)
    B_.mkdir(); jobs = [{"id": s, "part": S[s], "question": ocr[s][:2000], "steps": steps_of(r)} for s, r in sorted(recs.items())]
    with open(B_ / "jobs.jsonl", "w", encoding="utf-8") as w:
        for j in jobs:
            w.write(json.dumps(j, ensure_ascii=False) + "\n")
    want = pa.array(sorted(recs)); tabs = []
    for f in [*sorted((ROOT / "data/data").glob("full_vqa-*.parquet")), ROOT / "data/data/mmmu_pro_vision-00000-of-00001.parquet", ROOT / "results/thesis/viega/exams_v_full/full_vqa-00001-of-00002.parquet"]:
        t = pq.read_table(f, columns=["ID", "image"]); t = t.filter(pc.is_in(t.column("ID"), value_set=want)); tabs.append(pa.table({"ID": t.column("ID"), "img": pc.struct_field(t.column("image"), "bytes")}))
    t = pa.concat_tables(tabs); ids = t.column("ID").to_pylist(); assert len(set(ids)) == len(recs) == len(ids), (len(set(ids)), len(recs)); pq.write_table(t, B_ / "images.parquet", row_group_size=20)
    n = [len(j["steps"]) for j in jobs]; print(len(jobs), "jobs;", dict(zip(*np.unique([j["part"] for j in jobs], return_counts=True))), "steps median", int(np.median(n)), "; MB", round((B_ / "images.parquet").stat().st_size / 1e6))


if __name__ == "__main__":
    main()
