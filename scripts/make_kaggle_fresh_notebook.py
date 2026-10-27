"""Build the Kaggle notebooks for docs/fresh_prereg.md: one sampled trace (T 0.6, top_p 0.95, seed 3408 = E9/E10 SC1 settings)
per fresh item, run E11/thinking/SC1, chunks of 30, fixed shuffled order (seed 2026).
Kernels: vmmu-fresh-a / vmmu-fresh-b (960 held-out MMMU-Pro items not in E9/E10, two halves), vmmu-fresh-vn (200 VMMU `T` items).
Dataset: vmmu-fresh-bundle (kaggle_bundle_fresh: code with SC1 + parquets filtered to exactly these 1,160 items; older bundles are subsets). Same setup cells as make_kaggle_sampling_notebook.py.
Usage: python scripts/make_kaggle_fresh_notebook.py
"""
import copy
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
base = json.load(open(ROOT / "notebooks/Thesis_Kaggle_Runner.ipynb"))
RUNS = ROOT / "results/thesis/runs"


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def done(run):
    return {json.loads(l)["sample_id"] for l in open(RUNS / run / "predictions.jsonl", encoding="utf-8")}


CONFIG = """# ===== CONFIG: sampled decoding on fresh items (docs/fresh_prereg.md) =====
PARALLEL = 2
KV_TYPE = 'f16'
SNAPSHOT_MIN = 10
CTX_PER_SLOT = 18432
DEADLINE_HOURS = {H}
LLAMA_TAG = 'b11053'
HF_REPO = 'Qwen/Qwen3-VL-8B-Thinking-GGUF'
MODEL_FILE, MMPROJ_FILE = 'Qwen3VL-8B-Thinking-Q4_K_M.gguf', 'mmproj-Qwen3VL-8B-Thinking-F16.gguf'
PORTS = [8080, 8081]
CHUNK = 30
"""

QUEUE = """# Fixed shuffled order (seed 2026, docs/fresh_prereg.md); one sampled trace each (SC1 = T 0.6, top_p 0.95, seed 3408)
import csv
ROWS = %r
PREFIX = %r
print('items', len(ROWS))
os.makedirs('results/thesis/sets', exist_ok=True)
fields = list(ROWS[0].keys())
os.environ['THESIS_SERVER_TAG'] = f'kaggle-t4x2-{KV_TYPE}-p{PARALLEL}-{LLAMA_TAG}'
for c in range(0, len(ROWS), CHUNK):
    if remaining_s() < 900:
        print('deadline'); break
    name = f'{PREFIX}{c // CHUNK + 1}'
    with open(f'results/thesis/sets/{name}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows([dict(r, set=name) for r in ROWS[c:c + CHUNK]])
    print(f'=== {name} | {remaining_s()/3600:.1f} h left ===')
    cli(f'run-intervention --exp E11 --set {name} --name SC1 --model thinking'); save_outputs(verbose=False)
save_outputs(verbose=False)
"""

held = open(ROOT / "results/thesis/viega/logprob_pilot/mmmu_heldout_ids.txt").read().split()
old = done("E9/thinking/SC1") | done("E10/thinking/SC1")
mf = {r["sample_id"]: r for r in csv.DictReader(open(ROOT / "results/thesis/sets/MF.csv", encoding="utf-8"))}
fresh = [mf[s] for s in held if s not in old]
vn = list(csv.DictReader(open(ROOT / "results/thesis/sets/T.csv", encoding="utf-8")))
assert len(fresh) == 960 and len(vn) == 200, (len(fresh), len(vn))
random.Random(2026).shuffle(fresh); random.Random(2026).shuffle(vn)
JOBS = [("vmmu-fresh-a", fresh[:480], "FA_K", 9.5), ("vmmu-fresh-b", fresh[480:], "FB_K", 9.5), ("vmmu-fresh-vn", vn, "FV_K", 4.5)]

for slug, rows, prefix, hours in JOBS:
    cells = [md(f"# ViEGA — {slug}: sampled decoding on {len(rows)} fresh items, Kaggle T4×2\n\nPre-registered in `docs/fresh_prereg.md`."),
             code(CONFIG.replace("{H}", f"{hours:.2f}"))]
    for i in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
        cells.append(copy.deepcopy(base["cells"][i]))
    cells += [md("## Queue"), code(QUEUE % ([dict(r) for r in rows], prefix))]
    nb = {"cells": cells, "metadata": base["metadata"], "nbformat": 4, "nbformat_minor": 5}
    kd = ROOT / "kaggle_kernel_fresh" / slug
    kd.mkdir(parents=True, exist_ok=True)
    json.dump(nb, open(kd / f"{slug}.ipynb", "w"), ensure_ascii=False, indent=1)
    meta = {"id": f"hongminhquyn/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": ["hongminhquyn/vmmu-fresh-bundle"], "kernel_sources": [], "competition_sources": []}
    json.dump(meta, open(kd / "kernel-metadata.json", "w"), indent=1)
    print("wrote", kd, len(rows), "items", hours, "h")
