"""Build the Kaggle notebook + kernel metadata for self-consistency (docs/sc_plan_FROZEN.md): Qwen3-VL-8B-Thinking,
SC1-SC4 on the LM held-out items in complete chunks of 40. Reuses the setup cells of notebooks/Thesis_Kaggle_Runner.ipynb.
Usage: python scripts/make_kaggle_sc_notebook.py [--session N]
"""
import argparse
import copy
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--session", type=int, default=1)
ap.add_argument("--hours", type=float, default=11.3)  # session deadline (capped by remaining weekly quota)
a = ap.parse_args()
ROOT = Path(__file__).resolve().parent.parent
base = json.load(open(ROOT / "notebooks/Thesis_Kaggle_Runner.ipynb"))
SLUG = "vmmu-self-consistency"


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


CONFIG = """# ===== CONFIG: self-consistency (docs/sc_plan_FROZEN.md) =====
PARALLEL = 2
KV_TYPE = 'f16'
SNAPSHOT_MIN = 10
CTX_PER_SLOT = 18432
DEADLINE_HOURS = {H}
LLAMA_TAG = 'b11053'
HF_REPO = 'Qwen/Qwen3-VL-8B-Thinking-GGUF'
MODEL_FILE, MMPROJ_FILE = 'Qwen3VL-8B-Thinking-Q4_K_M.gguf', 'mmproj-Qwen3VL-8B-Thinking-F16.gguf'
PORTS = [8080, 8081]
CHUNK = 40
"""

QUEUE = """# complete chunks of 40 LM items, SC1..SC4 each, before moving on (only complete chunks are scored)
import csv
rows = list(csv.DictReader(open('results/thesis/sets/LM.csv', encoding='utf-8')))
fields = list(rows[0].keys())
os.environ['THESIS_SERVER_TAG'] = f'kaggle-t4x2-{KV_TYPE}-p{PARALLEL}-{LLAMA_TAG}'
for c in range(0, len(rows), CHUNK):
    name = f'SC_K{c // CHUNK + 1}'
    with open(f'results/thesis/sets/{name}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows([dict(r, set=name) for r in rows[c:c + CHUNK]])
    for k in range(1, 5):
        if remaining_s() < 900:
            break
        print(f'=== {name} SC{k} | {remaining_s()/3600:.1f} h left ===')
        cli(f'run-intervention --exp E9 --set {name} --name SC{k} --model thinking'); save_outputs(verbose=False)
    if remaining_s() < 900:
        print('deadline'); break
save_outputs(verbose=False)
"""

CONFIG = CONFIG.replace("{H}", f"{a.hours:.2f}")
cells = [md("# ViEGA — self-consistency (SC1–SC4) on held-out MMMU-Pro, Kaggle T4×2\n\nPre-registered in `docs/sc_plan_FROZEN.md`. Resumes across sessions."),
         code(CONFIG)]
for i in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
    cells.append(copy.deepcopy(base["cells"][i]))
cells += [md("## Queue"), code(QUEUE)]
nb = {"cells": cells, "metadata": base["metadata"], "nbformat": 4, "nbformat_minor": 5}
kd = ROOT / "kaggle_kernel_sc"
kd.mkdir(exist_ok=True)
json.dump(nb, open(kd / f"{SLUG}.ipynb", "w"), ensure_ascii=False, indent=1)
json.dump(nb, open(ROOT / "notebooks/Thesis_Kaggle_SC.ipynb", "w"), ensure_ascii=False, indent=1)
meta = {"id": f"hongminhquyn/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["hongminhquyn/vmmu-second-model-bundle"],
        "kernel_sources": [f"hongminhquyn/{SLUG}"] if a.session > 1 else [], "competition_sources": []}
json.dump(meta, open(kd / "kernel-metadata.json", "w"), indent=1)
print("wrote", kd, "session", a.session)
