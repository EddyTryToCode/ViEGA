"""Multi-model check (docs/plan_da_mo_hinh.md), step 1: sampled traces of two more models on the 917 Chấm items (VMMU 417 + EXAMS-V 500),
same prompt, same SC1 sampling (T 0.6, top_p 0.95, seed 3408) as the Qwen3-VL-8B-Thinking test traces, fixed shuffled order (seed 2026).
  Qwen3-VL-4B-Thinking Q4_K_M  -> run E20/thinking4b/SC1   (kernel vmmu-mm-4b)
  Qwen3-VL-8B-Instruct Q4_K_M  -> run E21/instruct/SC1     (kernel vmmu-mm-ins)
Nothing is pushed by this script.  python scripts/make_kaggle_mm_08_11.py -> kaggle_bundle_mm/, kaggle_kernel_mm4b/, kaggle_kernel_mmins/
"""
import copy
import json
import os
import random
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]
from src.thesis import bench, paths  # noqa: E402

base = json.load(open(ROOT / "notebooks/Thesis_Kaggle_Runner.ipynb")); code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}; md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
COLS = ["ID", "vn_prompt", "ground_truth", "subject", "multiple_question", "image"]; FULL_EN = ROOT / "results/thesis/viega/exams_v_full/full_vqa-00001-of-00002.parquet"
MODELS = {"4b": dict(repo="Qwen/Qwen3-VL-4B-Thinking-GGUF", files=("Qwen3VL-4B-Thinking-Q4_K_M.gguf", "mmproj-Qwen3VL-4B-Thinking-F16.gguf"), key="thinking4b", exp="E20", parallel=3, ctx=18432, prefix="M4_", hours=9.0),
          "ins": dict(repo="Qwen/Qwen3-VL-8B-Instruct-GGUF", files=("Qwen3VL-8B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-8B-Instruct-F16.gguf"), key="instruct", exp="E21", parallel=4, ctx=8192, prefix="MI_", hours=6.0)}


def table(ids):
    parts = []
    for f in sorted((ROOT / "data/data").glob("full_vqa-*.parquet")) + [FULL_EN]:
        t = pq.read_table(f, columns=COLS); t = t.filter(pc.is_in(t.column("ID"), value_set=pa.array(sorted(ids))))
        mq = t.column("multiple_question"); mq = mq if mq.type == pa.bool_() else pc.equal(pc.utf8_lower(mq.cast(pa.string())), "true")
        parts.append(t.set_column(COLS.index("multiple_question"), "multiple_question", mq))
    t = pa.concat_tables(parts, promote_options="default"); assert t.num_rows == len(ids), (t.num_rows, len(ids)); return t


def main():
    S = bench.load_split(); ids = sorted(s for s, p in S.items() if p in ("test_vi", "test_en")); assert len(ids) == 917, len(ids)
    B = ROOT / "kaggle_bundle_mm"
    if B.exists():
        shutil.rmtree(B)
    shutil.copytree(ROOT / "src", B / "src", ignore=shutil.ignore_patterns("__pycache__", "notebook_generators")); (B / "configs").mkdir()
    (B / "configs/thesis_models.yaml").write_text(paths.MODELS_CONFIG.read_text())
    (B / "data/data").mkdir(parents=True); t = table(ids); pq.write_table(t, B / "data/data/full_vqa-00001-of-00002.parquet", row_group_size=20)
    json.dump({"title": "vmmu-mm-bundle", "id": "hongminhquyn/vmmu-mm-bundle", "licenses": [{"name": "other"}]}, open(B / "dataset-metadata.json", "w"))
    subj = dict(zip(t.column("ID").to_pylist(), t.column("subject").to_pylist()))
    rows = [{"sample_id": s, "set": "", "subject": subj[s], "visual_type": "", "question_type": "", "baseline_correct": "", "stratum": subj[s], "inclusion_prob": ""} for s in ids]; random.Random(2026).shuffle(rows)
    json.dump([r["sample_id"] for r in rows], open(ROOT / "results/thesis/viega/mm_order_08_11.json", "w"))
    src = (ROOT / "scripts/make_kaggle_fresh_notebook.py").read_text(encoding="utf-8"); cfg0 = src.split('CONFIG = """')[1].split('"""')[0]; queue0 = src.split('QUEUE = """')[1].split('"""')[0]
    for tag, m in MODELS.items():
        config = (cfg0.replace("{H}", f"{m['hours']:.2f}").replace("PARALLEL = 2", f"PARALLEL = {m['parallel']}").replace("CTX_PER_SLOT = 18432", f"CTX_PER_SLOT = {m['ctx']}")
                  .replace("HF_REPO = 'Qwen/Qwen3-VL-8B-Thinking-GGUF'", f"HF_REPO = '{m['repo']}'")
                  .replace("MODEL_FILE, MMPROJ_FILE = 'Qwen3VL-8B-Thinking-Q4_K_M.gguf', 'mmproj-Qwen3VL-8B-Thinking-F16.gguf'", f"MODEL_FILE, MMPROJ_FILE = '{m['files'][0]}', '{m['files'][1]}'"))
        assert m["repo"] in config and m["files"][0] in config and f"PARALLEL = {m['parallel']}" in config, "config replace failed"
        queue = queue0.replace("--exp E11", f"--exp {m['exp']}").replace("--model thinking", f"--model {m['key']}"); assert f"--model {m['key']}" in queue
        if tag == "ins":  # the instruct backend reads its own URL and concurrency
            queue = ("os.environ['LLAMA_INSTRUCT_URL'] = os.environ['LLAMA_THINKING_URL']\nimport yaml\n_c = yaml.safe_load(open('configs/thesis_models.yaml')); _c['backends']['llama_instruct']['max_concurrency'] = PARALLEL\n"
                     "yaml.safe_dump(_c, open('configs/thesis_models.yaml', 'w'), sort_keys=False, allow_unicode=True)\n") + queue
        title = f"vmmu-mm-{tag}"; KD = ROOT / f"kaggle_kernel_mm{tag}"; KD.mkdir(exist_ok=True)
        cells = [md(f"# Multi-model check: {m['key']} on the 917 Chấm items (docs/plan_da_mo_hinh.md)"), code(config)] + [copy.deepcopy(base["cells"][i]) for i in range(2, 12)] + [md("## Queue"), code(queue % (rows, m["prefix"]))]
        json.dump({"cells": cells, "metadata": base["metadata"], "nbformat": 4, "nbformat_minor": 5}, open(KD / f"{title}.ipynb", "w"), ensure_ascii=False, indent=1)
        json.dump({"id": f"hongminhquyn/{title}", "title": title, "code_file": f"{title}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
                   "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["hongminhquyn/vmmu-mm-bundle"], "kernel_sources": [], "competition_sources": []}, open(KD / "kernel-metadata.json", "w"), indent=1)
    print(B.name, round(sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6), "MB;", len(rows), "items")


if __name__ == "__main__":
    main()
