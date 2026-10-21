"""Bundle + Kaggle notebook for the pre-registered Dò-trước test on unused VMMU items (docs/vmmu_pre_routing_prereg.md).

Bundle (kaggle_bundle_pre/): src/, scripts/extract_states.py, full_vqa subset (unused VMMU + 30 gate items of set T),
baseline records without reasoning (runs/BASE/thinking/C0), E3 records for the gate, the frozen probe and the bf16
reference risks of the gate items. Notebook (kaggle_kernel_pre/): HF fp16 over both T4s, prompt only (--pre-only),
smoke gate on the 30 T items, then the full run with a stall watchdog; output is one zip.
Run: python scripts/make_kaggle_pre_notebook.py
"""
from __future__ import annotations

import base64
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.thesis import data, paths  # noqa: E402
from src.thesis.probe_api import RiskProbe  # noqa: E402

SLUG = "vmmu-pre-routing"
B = ROOT / "kaggle_bundle_pre"
KD = ROOT / "kaggle_kernel_pre"
STRIP = ("reasoning_content", "raw_output", "answer_raw", "content")


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main() -> None:
    if B.exists():
        shutil.rmtree(B)
    base = {r["sample_id"]: r for r in jl(paths.BASELINE_THINKING_PREDICTIONS)}
    used = set()
    for s in "HXTF":
        used |= {r["sample_id"] for r in data.read_set(s)}
    pool = [s for s in base if s not in used]
    e3 = {r["sample_id"]: r for r in jl(paths.RUNS_DIR / "E3/thinking/C0/predictions.jsonl")}
    gate = random.Random(0).sample(sorted(e3), 30)

    shutil.copytree(ROOT / "src", B / "src", ignore=shutil.ignore_patterns("__pycache__", "notebook_generators"))
    (B / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts/extract_states.py", B / "scripts/extract_states.py")
    (B / "configs").mkdir()
    shutil.copy(paths.MODELS_CONFIG, B / "configs/thesis_models.yaml")
    for run, recs, ids in (("BASE/thinking/C0", base, pool), ("E3/thinking/C0", e3, gate)):
        d = B / "results/thesis/runs" / run
        d.mkdir(parents=True)
        with open(d / "predictions.jsonl", "w", encoding="utf-8") as f:
            for s in ids:
                f.write(json.dumps({k: v for k, v in recs[s].items() if k not in STRIP}, ensure_ascii=False) + "\n")
    dd = B / "data/data"
    dd.mkdir(parents=True)
    tables = [pq.read_table(f, filters=[("ID", "in", pool + gate)]) for f in data.parquet_files("full_vqa")]
    pq.write_table(pa.concat_tables(tables), dd / "full_vqa-00000-of-00001.parquet")

    probe = RiskProbe.load("do_truoc")
    ref = {}
    for s in gate:
        z = np.load(paths.RESULTS_DIR / "viega/probe/states/E3__thinking__C0" / f"{s}.npz")
        meta = json.loads(str(z["meta"]))
        ref[s] = float(probe.risk(z["H"][0, meta["layers"].index(probe.layer)].astype(np.float32)))
    g = B / "gate"
    g.mkdir()
    json.dump(ref, open(g / "ref_risk_bf16.json", "w"), indent=0)
    shutil.copy(paths.RESULTS_DIR / "viega/probe_export/do_truoc.npz", g / "do_truoc.npz")
    with open(g / "jobs_gate.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"run": "E3/thinking/C0", "sid": s, "frame": "Đáp án: {"}, ensure_ascii=False) + "\n" for s in gate)
    with open(g / "jobs_main.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"run": "BASE/thinking/C0", "sid": s, "frame": "Đáp án: {"}, ensure_ascii=False) + "\n" for s in pool)
    json.dump({"title": "vmmu-pre-routing-bundle", "id": "hongminhquyn/vmmu-pre-routing-bundle", "licenses": [{"name": "other"}]},
              open(B / "dataset-metadata.json", "w"))
    size = sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6
    print(f"bundle {B}: pool {len(pool)}, gate {len(gate)}, {size:.0f} MB")

    cells = []
    code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
    cells.append({"cell_type": "markdown", "metadata": {}, "source": "# Dò-trước trên phần VMMU chưa dùng (docs/vmmu_pre_routing_prereg.md)\n"
                  "HF fp16 trên 2×T4, chỉ đọc đề (`--pre-only`). Cổng 30 câu trước, rồi chạy hết. Kết quả: `/kaggle/working/states_vmmu_pre.zip`."})
    b64 = base64.b64encode((ROOT / "scripts/extract_states.py").read_bytes()).decode()
    code(f"EXTRACT_B64 = '{b64}'\n" + """import os, glob, json, shutil, subprocess, time, signal, zipfile, base64
T0 = time.time(); DEADLINE_H = 6.0; STALL_S = 600
cands = glob.glob('/kaggle/input/**/scripts/extract_states.py', recursive=True)
assert cands, 'bundle not found'
BUNDLE = os.path.dirname(os.path.dirname(cands[0])); WORK = '/tmp/vmmu'
shutil.copytree(BUNDLE, WORK, dirs_exist_ok=True); os.chdir(WORK)
open('scripts/extract_states.py', 'wb').write(base64.b64decode(EXTRACT_B64))  # embedded: the dataset copy may lag a version
assert 'pre_only=False' in open('scripts/extract_states.py').read()
os.environ['HF_HOME'] = '/tmp/hf'
print(subprocess.run('nvidia-smi --query-gpu=index,name,memory.total --format=csv; df -h /tmp | tail -1', shell=True, capture_output=True, text=True).stdout)
print(subprocess.run('pip install -q "transformers==5.16.1" accelerate 2>&1 | tail -2', shell=True, capture_output=True, text=True).stdout)
import torch; print('bf16 supported natively:', torch.cuda.is_bf16_supported())""")
    code("""env = dict(os.environ, VMMU_ROOT=WORK)
def run_watched(jobs_file, out, tag):
    jobs = [json.loads(l) for l in open(jobs_file)]
    have = lambda: {os.path.basename(f)[:-4] for f in glob.glob(f'{out}/*/*.npz')}
    skipped = []
    while True:
        rest = [j for j in jobs if j['sid'] not in have() and j['sid'] not in skipped]
        if not rest or time.time() - T0 > DEADLINE_H * 3600: break
        jf = f'/tmp/{tag}_rest.jsonl'; open(jf, 'w').writelines(json.dumps(j, ensure_ascii=False) + '\\n' for j in rest)
        p = subprocess.Popen(f'python scripts/extract_states.py {jf} {out} 0 1 --model Qwen/Qwen3-VL-8B-Thinking --dtype float16 --device auto --pre-only',
                             shell=True, start_new_session=True, env=env, stdout=open(f'/kaggle/working/extract_{tag}.log', 'a'), stderr=subprocess.STDOUT)
        last_n, last_t = len(have()), time.time()
        while p.poll() is None:
            time.sleep(20); n = len(have())
            if n > last_n: last_n, last_t = n, time.time()
            if time.time() - T0 > DEADLINE_H * 3600 or (time.time() - last_t > STALL_S and n > 0):
                stuck = next((j['sid'] for j in rest if j['sid'] not in have()), None)
                os.killpg(p.pid, signal.SIGKILL); skipped.append(stuck); print('stall/deadline, skipped', stuck); break
            if n % 100 == 0 and n: print(f'{tag}: {n}/{len(jobs)} | {(time.time()-T0)/60:.0f} min', flush=True)
        if p.poll() is not None and p.returncode not in (0, None) and len(have()) == last_n: break
    print(f'{tag}: {len(have())}/{len(jobs)} files, skipped {skipped}')
    print(open(f'/kaggle/working/extract_{tag}.log').read()[-1500:])""")
    code("""# smoke gate (docs/vmmu_pre_routing_prereg.md): T4 vs reference Dò-trước risk on 30 items of set T
import numpy as np
run_watched('gate/jobs_gate.jsonl', '/tmp/states_gate', 'gate')
z = np.load('gate/do_truoc.npz'); meta = json.loads(str(z['meta']))
w = z['coef'] / z['scale']; b = float(z['intercept'] - (z['coef'] * z['mean'] / z['scale']).sum())
ref = json.load(open('gate/ref_risk_bf16.json')); a, r = [], []
for f in glob.glob('/tmp/states_gate/*/*.npz'):
    s = os.path.basename(f)[:-4]; zz = np.load(f); m = json.loads(str(zz['meta']))
    h = zz['H'][0, m['layers'].index(meta['layer'])].astype(np.float32)
    a.append(1 / (1 + np.exp(-(h @ w + b)))); r.append(ref[s])
a, r = np.array(a), np.array(r)
corr = float(np.corrcoef(a, r)[0, 1]) if len(a) > 2 else 0.0; mad = float(np.abs(a - r).mean()) if len(a) else 1.0
GATE_OK = len(a) >= 28 and corr >= 0.98 and mad <= 0.03
print(f'gate: n={len(a)} pearson={corr:.4f} mean_abs_diff={mad:.4f} ->', 'GATE_OK' if GATE_OK else 'GATE_FAIL')
json.dump({'n': len(a), 'pearson': corr, 'mean_abs_diff': mad, 'ok': GATE_OK}, open('/kaggle/working/gate.json', 'w'))""")
    code("""if GATE_OK:
    run_watched('gate/jobs_main.jsonl', '/tmp/states_vmmu_pre', 'main')
with zipfile.ZipFile('/kaggle/working/states_vmmu_pre.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
    for d in ('/tmp/states_vmmu_pre', '/tmp/states_gate'):
        for f in glob.glob(f'{d}/*/*.npz'):
            zf.write(f, os.path.relpath(f, '/tmp'))
print('zip written', os.path.getsize('/kaggle/working/states_vmmu_pre.zip') / 1e6, 'MB; total', (time.time() - T0) / 60, 'min')""")
    KD.mkdir(exist_ok=True)
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(KD / f"{SLUG}.ipynb", "w"), ensure_ascii=False, indent=1)
    json.dump({"id": f"hongminhquyn/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
               "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
               "dataset_sources": ["hongminhquyn/vmmu-pre-routing-bundle"], "kernel_sources": [], "competition_sources": []},
              open(KD / "kernel-metadata.json", "w"), indent=1)
    print("wrote", KD)


if __name__ == "__main__":
    main()
