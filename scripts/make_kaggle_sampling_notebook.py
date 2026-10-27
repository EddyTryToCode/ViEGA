"""Build the Kaggle notebook for docs/sampling_prereg.md: one sampled trace (T 0.6, top_p 0.95, seed 3408 = E9 SC1 settings)
per LM item not already in E9, run E10/thinking/SC1, chunks of 30. Same setup cells and bundle as make_kaggle_sc_notebook.py.
Usage: python scripts/make_kaggle_sampling_notebook.py
"""
import argparse
import copy
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--session", type=int, default=1)
ap.add_argument("--hours", type=float, default=5.0)  # session deadline (capped by remaining weekly quota)
a = ap.parse_args()
ROOT = Path(__file__).resolve().parent.parent
base = json.load(open(ROOT / "notebooks/Thesis_Kaggle_Runner.ipynb"))
SLUG = "vmmu-sampling"


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


CONFIG = """# ===== CONFIG: sampled decoding (docs/sampling_prereg.md) =====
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

E9_IDS = ["MMMUPro_test_Accounting_208", "MMMUPro_test_Accounting_256", "MMMUPro_test_Accounting_380", "MMMUPro_test_Agriculture_102", "MMMUPro_test_Agriculture_165", "MMMUPro_test_Agriculture_262", "MMMUPro_test_Agriculture_39", "MMMUPro_test_Agriculture_69", "MMMUPro_test_Architecture_and_Engineering_146", "MMMUPro_test_Architecture_and_Engineering_416", "MMMUPro_test_Art_107", "MMMUPro_test_Art_139", "MMMUPro_test_Art_147", "MMMUPro_test_Art_Theory_45", "MMMUPro_test_Basic_Medical_Science_148", "MMMUPro_test_Basic_Medical_Science_253", "MMMUPro_test_Basic_Medical_Science_291", "MMMUPro_test_Basic_Medical_Science_95", "MMMUPro_test_Biology_132", "MMMUPro_test_Biology_138", "MMMUPro_test_Biology_318", "MMMUPro_test_Biology_8", "MMMUPro_test_Chemistry_447", "MMMUPro_test_Clinical_Medicine_128", "MMMUPro_test_Clinical_Medicine_232", "MMMUPro_test_Clinical_Medicine_235", "MMMUPro_test_Clinical_Medicine_69", "MMMUPro_test_Computer_Science_198", "MMMUPro_test_Computer_Science_309", "MMMUPro_test_Computer_Science_367", "MMMUPro_test_Computer_Science_39", "MMMUPro_test_Computer_Science_69", "MMMUPro_test_Design_112", "MMMUPro_test_Design_119", "MMMUPro_test_Design_146", "MMMUPro_test_Design_56", "MMMUPro_test_Diagnostics_and_Laboratory_Medicine_131", "MMMUPro_test_Diagnostics_and_Laboratory_Medicine_76", "MMMUPro_test_Diagnostics_and_Laboratory_Medicine_9", "MMMUPro_test_Economics_105", "MMMUPro_test_Economics_108", "MMMUPro_test_Economics_157", "MMMUPro_test_Electronics_147", "MMMUPro_test_Electronics_149", "MMMUPro_test_Electronics_159", "MMMUPro_test_Electronics_174", "MMMUPro_test_Electronics_49", "MMMUPro_test_Energy_and_Power_349", "MMMUPro_test_Energy_and_Power_375", "MMMUPro_test_Finance_211", "MMMUPro_test_Finance_38", "MMMUPro_test_Geography_114", "MMMUPro_test_Geography_150", "MMMUPro_test_Geography_160", "MMMUPro_test_Geography_398", "MMMUPro_test_History_1", "MMMUPro_test_Literature_23", "MMMUPro_test_Literature_25", "MMMUPro_test_Literature_47", "MMMUPro_test_Literature_96", "MMMUPro_test_Literature_97", "MMMUPro_test_Manage_126", "MMMUPro_test_Marketing_161", "MMMUPro_test_Marketing_87", "MMMUPro_test_Materials_121", "MMMUPro_test_Materials_314", "MMMUPro_test_Materials_415", "MMMUPro_test_Materials_423", "MMMUPro_test_Math_16", "MMMUPro_test_Math_165", "MMMUPro_test_Math_436", "MMMUPro_test_Mechanical_Engineering_275", "MMMUPro_test_Mechanical_Engineering_55", "MMMUPro_test_Pharmacy_201", "MMMUPro_test_Pharmacy_410", "MMMUPro_test_Pharmacy_414", "MMMUPro_test_Physics_224", "MMMUPro_test_Physics_243", "MMMUPro_test_Physics_253", "MMMUPro_test_Physics_353", "MMMUPro_test_Physics_406", "MMMUPro_test_Physics_98", "MMMUPro_test_Psychology_163", "MMMUPro_test_Psychology_21", "MMMUPro_test_Psychology_220", "MMMUPro_test_Psychology_285", "MMMUPro_test_Psychology_63", "MMMUPro_test_Sociology_26", "MMMUPro_test_Sociology_52", "MMMUPro_validation_Accounting_29", "MMMUPro_validation_Accounting_7", "MMMUPro_validation_Agriculture_23", "MMMUPro_validation_Architecture_and_Engineering_27", "MMMUPro_validation_Art_13", "MMMUPro_validation_Art_Theory_16", "MMMUPro_validation_Art_Theory_4", "MMMUPro_validation_Biology_24", "MMMUPro_validation_Biology_27", "MMMUPro_validation_Biology_28", "MMMUPro_validation_Chemistry_12", "MMMUPro_validation_Clinical_Medicine_13", "MMMUPro_validation_Clinical_Medicine_22", "MMMUPro_validation_Clinical_Medicine_5", "MMMUPro_validation_Computer_Science_29", "MMMUPro_validation_Design_15", "MMMUPro_validation_Economics_28", "MMMUPro_validation_Energy_and_Power_27", "MMMUPro_validation_Energy_and_Power_6", "MMMUPro_validation_Finance_5", "MMMUPro_validation_Geography_1", "MMMUPro_validation_History_6", "MMMUPro_validation_Literature_28", "MMMUPro_validation_Literature_3", "MMMUPro_validation_Marketing_15", "MMMUPro_validation_Marketing_26", "MMMUPro_validation_Marketing_3", "MMMUPro_validation_Materials_14", "MMMUPro_validation_Materials_2", "MMMUPro_validation_Materials_20", "MMMUPro_validation_Mechanical_Engineering_22", "MMMUPro_validation_Mechanical_Engineering_23", "MMMUPro_validation_Mechanical_Engineering_5", "MMMUPro_validation_Pharmacy_14", "MMMUPro_validation_Pharmacy_27", "MMMUPro_validation_Physics_14", "MMMUPro_validation_Psychology_16", "MMMUPro_validation_Psychology_19", "MMMUPro_validation_Psychology_26", "MMMUPro_validation_Sociology_22", "MMMUPro_validation_Sociology_4"]
QUEUE = """# LM items not in E9, original order, chunks of 30; one sampled trace each (SC1 overrides = T 0.6, top_p 0.95, seed 3408)
import csv
E9 = set(%r)
rows = [r for r in csv.DictReader(open('results/thesis/sets/LM.csv', encoding='utf-8')) if r['sample_id'] not in E9]
print('items', len(rows))
fields = list(rows[0].keys())
os.environ['THESIS_SERVER_TAG'] = f'kaggle-t4x2-{KV_TYPE}-p{PARALLEL}-{LLAMA_TAG}'
for c in range(0, len(rows), CHUNK):
    if remaining_s() < 900:
        print('deadline'); break
    name = f'RS_K{c // CHUNK + 1}'
    with open(f'results/thesis/sets/{name}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows([dict(r, set=name) for r in rows[c:c + CHUNK]])
    print(f'=== {name} | {remaining_s()/3600:.1f} h left ===')
    cli(f'run-intervention --exp E10 --set {name} --name SC1 --model thinking'); save_outputs(verbose=False)
save_outputs(verbose=False)
""" % E9_IDS

CONFIG = CONFIG.replace("{H}", f"{a.hours:.2f}")
cells = [md("# ViEGA — sampled decoding on 270 held-out MMMU-Pro items, Kaggle T4×2\n\nPre-registered in `docs/sampling_prereg.md`."),
         code(CONFIG)]
for i in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
    cells.append(copy.deepcopy(base["cells"][i]))
cells += [md("## Queue"), code(QUEUE)]
nb = {"cells": cells, "metadata": base["metadata"], "nbformat": 4, "nbformat_minor": 5}
kd = ROOT / "kaggle_kernel_sampling"
kd.mkdir(exist_ok=True)
json.dump(nb, open(kd / f"{SLUG}.ipynb", "w"), ensure_ascii=False, indent=1)
meta = {"id": f"hongminhquyn/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["hongminhquyn/vmmu-second-model-bundle"],
        "kernel_sources": [f"hongminhquyn/{SLUG}"] if a.session > 1 else [], "competition_sources": []}
json.dump(meta, open(kd / "kernel-metadata.json", "w"), indent=1)
print("wrote", kd, "session", a.session)
