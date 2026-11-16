"""Kaggle notebook of docs/plan_07_11.md part A: sampled Qwen traces on the 697 reserve EXAMS-V items (English items not in test_en), run E17/thinking/SC1.
Same settings as E12 on Kaggle (docs/plan_01_11_phuluc.md): Q4_K_M, T 0.6, top_p 0.95, seed 3408, 2 slots per T4, fixed shuffled order (seed 2026). Nothing is pushed by this script.
python scripts/make_kaggle_07_11.py -> kaggle_bundle_r/, kaggle_kernel_r/
"""
import copy
import json
import random
import shutil
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]
from src.thesis import bench, paths  # noqa: E402

base = json.load(open(ROOT / "notebooks/Thesis_Kaggle_Runner.ipynb")); code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}; md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
HOURS = 11.5; FULL = ROOT / "results/thesis/viega/exams_v_full/full_vqa-00001-of-00002.parquet"


def main():
    S = bench.load_split(); t = pq.read_table(FULL); ids = [i for i in t.column("ID").to_pylist() if i not in S]; assert len(ids) == 697, len(ids)
    B = ROOT / "kaggle_bundle_r"
    if B.exists():
        shutil.rmtree(B)
    shutil.copytree(ROOT / "src", B / "src", ignore=shutil.ignore_patterns("__pycache__", "notebook_generators")); (B / "configs").mkdir(); cfg = paths.MODELS_CONFIG.read_text().replace("max_concurrency: 4   # per server", "max_concurrency: 2   # per server", 1); assert "max_concurrency: 2" in cfg; (B / "configs/thesis_models.yaml").write_text(cfg)
    (B / "data/data").mkdir(parents=True); sub = t.filter(__import__("pyarrow").compute.is_in(t.column("ID"), value_set=__import__("pyarrow").array(ids))); assert sub.num_rows == 697; pq.write_table(sub, B / "data/data/full_vqa-00001-of-00002.parquet", row_group_size=20)
    json.dump({"title": "vmmu-r-bundle", "id": "hongminhquyn/vmmu-r-bundle", "licenses": [{"name": "other"}]}, open(B / "dataset-metadata.json", "w"))
    subj = dict(zip(sub.column("ID").to_pylist(), sub.column("subject").to_pylist())); rows = [{"sample_id": s, "set": "", "subject": subj[s], "visual_type": "", "question_type": "", "baseline_correct": "", "stratum": subj[s], "inclusion_prob": ""} for s in sorted(ids)]; random.Random(2026).shuffle(rows)
    json.dump([r["sample_id"] for r in rows], open(ROOT / "results/thesis/viega/reserve_order_07_11.json", "w"))
    src = (ROOT / "scripts/make_kaggle_fresh_notebook.py").read_text(encoding="utf-8"); config = src.split('CONFIG = """')[1].split('"""')[0].replace("{H}", f"{HOURS:.2f}"); queue = src.split('QUEUE = """')[1].split('"""')[0].replace("--exp E11", "--exp E17")
    cells = [md("# Reserve EXAMS-V: 697 unused English items, sampled traces (docs/plan_07_11.md)"), code(config)] + [copy.deepcopy(base["cells"][i]) for i in range(2, 12)] + [md("## Queue"), code(queue % (rows, "RV_"))]
    KD = ROOT / "kaggle_kernel_r"; KD.mkdir(exist_ok=True)
    json.dump({"cells": cells, "metadata": base["metadata"], "nbformat": 4, "nbformat_minor": 5}, open(KD / "vmmu-r-gen.ipynb", "w"), ensure_ascii=False, indent=1)
    json.dump({"id": "hongminhquyn/vmmu-r-gen", "title": "vmmu-r-gen", "code_file": "vmmu-r-gen.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["hongminhquyn/vmmu-r-bundle"], "kernel_sources": [], "competition_sources": []}, open(KD / "kernel-metadata.json", "w"), indent=1)
    print(B.name, round(sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6), "MB;", len(rows), "items;", HOURS, "h")


if __name__ == "__main__":
    main()
