"""Bundle for the outside view and the other-family solver (docs/view_02_11_plan.md). dev = all of Val plus the 62 Train rows that have human text. test = the two clean sets, most uncertain first by the stored agent score, so a stopped run is the budgeted policy.
python scripts/make_view_bundle_02_11.py <exams_parquet> -> modal_bundle_v/
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]
from src.thesis import bench, paths  # noqa: E402

KEYS = ["sample_id", "set", "subject", "visual_type", "question_type", "baseline_correct", "stratum", "inclusion_prob"]; COLS = ["ID", "vn_prompt", "ground_truth", "subject", "multiple_question", "image"]


def row(s, subj):
    return dict(sample_id=s, set="", subject=subj, visual_type="", question_type="", baseline_correct="", stratum=subj, inclusion_prob="")


def main(exams):
    S = bench.load_split(); human = set((ROOT / "results/thesis/viega/view_ids_97.txt").read_text().split()); val = [s for s, p in S.items() if p == "val"]; dev = sorted(set(val) | human); test_ids = sorted(json.loads(l)["sample_id"] for f in ("p0", "p1") for l in open(ROOT / f"results/thesis/viega/test_02_11/{f}.jsonl")); n = len(test_ids); P1 = np.load(ROOT / "results/thesis/viega/cache_02_11/scores_Test.npz")["P1"][:n]; order = np.argsort(np.abs(P1 - .5)); test = [test_ids[i] for i in order]; assert np.isfinite(P1).all()
    B = ROOT / "modal_bundle_v"
    if B.exists():
        shutil.rmtree(B)
    shutil.copytree(ROOT / "src", B / "src", ignore=shutil.ignore_patterns("__pycache__", "notebook_generators")); (B / "configs").mkdir(); shutil.copy(paths.MODELS_CONFIG, B / "configs/thesis_models.yaml"); (B / "results/thesis/sets").mkdir(parents=True); d = B / "data/data"; d.mkdir(parents=True)
    for f in ("ocr_server_02_11.py", "view_worker_02_11.py"):
        shutil.copy(ROOT / "scripts" / f, B / f)
    want = set(dev) | set(test); V = [i for i in want if not i.startswith("MMMUPro_") and not i.startswith("EXAMSV_")]; M = [i for i in want if i.startswith("MMMUPro_")]; X = [i for i in want if i.startswith("EXAMSV_")]; subj = {}
    vm = pa.concat_tables([pq.read_table(f, columns=COLS, filters=[("ID", "in", V)]) for f in sorted((ROOT / "data/data").glob("full_vqa-*.parquet"))]); assert vm.num_rows == len(V), (vm.num_rows, len(V)); pq.write_table(vm, d / "full_vqa-00000-of-00002.parquet", row_group_size=20)
    ex = pq.read_table(exams, columns=COLS, filters=[("ID", "in", X)]); assert ex.num_rows == len(X), (ex.num_rows, len(X)); pq.write_table(ex, d / "full_vqa-00001-of-00002.parquet", row_group_size=20)
    mm = pq.read_table(ROOT / "data/data/mmmu_pro_vision-00000-of-00001.parquet", columns=COLS, filters=[("ID", "in", M)]); assert mm.num_rows == len(M); pq.write_table(mm, d / "mmmu_pro_vision-00000-of-00001.parquet", row_group_size=20)
    for t in (vm, ex, mm):
        subj.update(dict(zip(t.column("ID").to_pylist(), t.column("subject").to_pylist())))
    json.dump([row(s, subj[s]) for s in dev], open(B / "manifest_dev.json", "w")); json.dump([row(s, subj[s]) for s in test], open(B / "manifest_test.json", "w")); json.dump([row(s, subj[s]) for s in dev + test], open(B / "manifest_all.json", "w"))
    print("dev", len(dev), "test", len(test), "V", len(V), "M", len(M), "X", len(X))


if __name__ == "__main__":
    main(sys.argv[1])
