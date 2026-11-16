"""Bundle and notebook for the fresh Vietnamese test of docs/plan_01_11_phuluc.md: sampled traces on the 749 unused VMMU items with odd sha256(ID), run E12/thinking/SC1.
Same settings as E11 (docs/fresh_prereg.md): Q4_K_M, T 0.6, top_p 0.95, seed 3408, chunks of 30, fixed shuffled order (seed 2026). Nothing is pushed by this script.
python scripts/make_kaggle_e12_notebook.py  -> kaggle_bundle_e12/, kaggle_kernel_e12/
"""
import copy
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.thesis import data, paths  # noqa: E402

base = json.load(open(ROOT / "notebooks/Thesis_Kaggle_Runner.ipynb"))
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
HOURS = 11.0


def fresh_ids():
    rows = [json.loads(l) for l in open(paths.BASELINE_THINKING_PREDICTIONS)]
    used = {r["sample_id"] for k in "HXTF" for r in data.read_set(k)}
    ids = [r["sample_id"] for r in rows if r["sample_id"] not in used and int(hashlib.sha256(r["sample_id"].encode()).hexdigest(), 16) % 2 == 1]
    assert len(ids) == 749
    return ids


def main():
    ids = fresh_ids(); B = ROOT / "kaggle_bundle_e12"
    if B.exists():
        shutil.rmtree(B)
    shutil.copytree(ROOT / "kaggle_bundle_fresh/src", B / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "kaggle_bundle_fresh/configs", B / "configs")
    (B / "data/data").mkdir(parents=True)
    tab = [pq.read_table(f, filters=[("ID", "in", ids)]) for f in data.parquet_files("full_vqa")]
    t = pa.concat_tables(tab); assert t.num_rows == 749
    pq.write_table(t, B / "data/data/full_vqa-00000-of-00001.parquet")
    json.dump({"title": "vmmu-e12-bundle", "id": "hongminhquyn/vmmu-e12-bundle", "licenses": [{"name": "other"}]}, open(B / "dataset-metadata.json", "w"))
    subj = {i: s for i, s in zip(t["ID"].to_pylist(), t["subject"].to_pylist())}
    rows = [{"sample_id": s, "set": "", "subject": subj[s], "visual_type": "", "question_type": "", "baseline_correct": "", "stratum": subj[s], "inclusion_prob": ""} for s in ids]
    random.Random(2026).shuffle(rows)
    src = (ROOT / "scripts/make_kaggle_fresh_notebook.py").read_text(encoding="utf-8")
    config = src.split('CONFIG = """')[1].split('"""')[0].replace("{H}", f"{HOURS:.2f}")
    queue = src.split('QUEUE = """')[1].split('"""')[0].replace("--exp E11", "--exp E12")
    cells = [md("# Fresh Vietnamese test: 749 unused VMMU items, sampled traces (docs/plan_01_11_phuluc.md)"), code(config)]
    cells += [copy.deepcopy(base["cells"][i]) for i in range(2, 12)]
    cells += [md("## Queue"), code(queue % (rows, "FN_K"))]
    KD = ROOT / "kaggle_kernel_e12"; KD.mkdir(exist_ok=True)
    json.dump({"cells": cells, "metadata": base["metadata"], "nbformat": 4, "nbformat_minor": 5}, open(KD / "vmmu-e12.ipynb", "w"), ensure_ascii=False, indent=1)
    json.dump({"id": "hongminhquyn/vmmu-e12", "title": "vmmu-e12", "code_file": "vmmu-e12.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
               "dataset_sources": ["hongminhquyn/vmmu-e12-bundle"], "kernel_sources": [], "competition_sources": []}, open(KD / "kernel-metadata.json", "w"), indent=1)
    print(B.name, round(sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6), "MB;", len(rows), "items;", HOURS, "h")


if __name__ == "__main__":
    main()
