"""Bundle and notebooks for the Kaggle part of docs/plan_01_11.md. Nothing is pushed by this script.
  kaggle_bundle_d/   source, E11 sampled traces (1,126) with page images, gate items
  kaggle_kernel_d/   vmmu-d-e11: stored-state gate, then re-read the 1,126 sampled traces with extract_states.py (2xT4, fp16)
  kaggle_kernel_e/   vmmu-e-bench: generate A-OKVQA validation traces with benchmark_traces.py (2xT4, fp16), resumable through the same output zip
python scripts/make_gpu_bundles_01_11.py
"""
from __future__ import annotations

import base64
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import make_gpu_bundles_30_10 as b  # noqa: E402
from src.thesis import paths  # noqa: E402
from src.thesis.probe_api import RiskProbe  # noqa: E402

FRAME, V = b.FRAME, b.V
SCRIPTS = ("extract_states.py", "benchmark_traces.py")


def nb(slug, title, code_cells, out_dir, sources, internet=True):
    cells = [{"cell_type": "markdown", "metadata": {}, "source": title}] + [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c} for c in code_cells]
    out_dir.mkdir(exist_ok=True)
    json.dump({"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}, open(out_dir / f"{slug}.ipynb", "w"), ensure_ascii=False, indent=1)
    json.dump({"id": f"hongminhquyn/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": internet,
               "machine_shape": "NvidiaTeslaT4", "dataset_sources": sources, "kernel_sources": [], "competition_sources": []}, open(out_dir / "kernel-metadata.json", "w"), indent=1)


def setup(marker):
    enc = {f: base64.b64encode((ROOT / "scripts" / f).read_bytes()).decode() for f in SCRIPTS}
    return f"ENC = {json.dumps(enc)}\n" + f"""import os, glob, json, shutil, subprocess, time, signal, zipfile, base64
import numpy as np
T0 = time.time()
cands = glob.glob('/kaggle/input/**/{marker}', recursive=True)
assert cands, 'bundle not found'
BUNDLE = os.path.dirname(cands[0]); WORK = '/tmp/vmmu'
shutil.copytree(BUNDLE, WORK, dirs_exist_ok=True); os.chdir(WORK)
for f, b in ENC.items(): open('scripts/' + f, 'wb').write(base64.b64decode(b))
os.environ['HF_HOME'] = '/tmp/hf'
print(subprocess.run('nvidia-smi --query-gpu=index,name,memory.total --format=csv', shell=True, capture_output=True, text=True).stdout)
print(subprocess.run('pip install -q "transformers==5.16.1" accelerate datasets 2>&1 | tail -2', shell=True, capture_output=True, text=True).stdout)
env = dict(os.environ, VMMU_ROOT=WORK, PYTHONPATH=WORK)
LOG = '/kaggle/working/run.log'
def zip_out(OUT, name):
    with zipfile.ZipFile(f'/kaggle/working/{{name}}.zip', 'w', zipfile.ZIP_STORED) as zf:
        for f in glob.glob(f'{{OUT}}/**/*.npz', recursive=True):
            zf.write(f, os.path.relpath(f, os.path.dirname(OUT)))
def supervise(cmd, OUT, name, deadline_h, stall_s):
    p = subprocess.Popen(cmd, shell=True, start_new_session=True, env=env, stdout=open(LOG, 'a'), stderr=subprocess.STDOUT)
    count = lambda: len(glob.glob(f'{{OUT}}/**/*.npz', recursive=True))
    last_n, last_t, last_zip = count(), time.time(), time.time()
    while p.poll() is None:
        time.sleep(20); n = count()
        if n > last_n: last_n, last_t = n, time.time()
        if time.time() - last_zip > 900: zip_out(OUT, name); last_zip = time.time()
        if time.time() - T0 > deadline_h * 3600 or time.time() - last_t > stall_s:
            os.killpg(p.pid, signal.SIGKILL); print('stopped: deadline or stall', n, flush=True); return False
    return True"""


def main():
    B = ROOT / "kaggle_bundle_d"
    e11 = b.jl(paths.RUNS_DIR / "E11/thinking/SC1/predictions.jsonl")
    pilot = b.ids_file("mmmu_pilot_ids.txt")
    gate = random.Random(3407).sample(pilot, 30)
    jobs = [{"run": "E11/thinking/SC1", "sid": s, "frame": FRAME} for s, r in e11.items() if (r.get("reasoning_content") or "").strip()]
    random.Random(1).shuffle(jobs)
    b.common(B, list(dict.fromkeys(gate + [j["sid"] for j in jobs])))
    b.write_runs(B, {"E11/thinking/SC1": list(e11), "E4/thinking/C0": gate}, with_reasoning=True)
    for f in SCRIPTS:
        (B / "scripts" / f).write_bytes((ROOT / "scripts" / f).read_bytes())
    b.jobs_file(B / "jobs_e11.jsonl", jobs)
    b.jobs_file(B / "jobs_gate.jsonl", [{"run": "E4/thinking/C0", "sid": s, "frame": FRAME} for s in gate])
    probe = RiskProbe.load("do_truoc"); ref = {}
    for s in gate:
        z = np.load(V / "probe/states/E4__thinking__C0" / f"{s}.npz")
        ref[s] = float(probe.risk(z["H"][0, json.loads(str(z["meta"]))["layers"].index(probe.layer)].astype(np.float32)))
    (B / "gate").mkdir(exist_ok=True)
    json.dump(ref, open(B / "gate/ref_risk_bf16.json", "w"))
    (B / "gate/do_truoc.npz").write_bytes((V / "probe_export/do_truoc.npz").read_bytes())
    ids = json.load(open(V / "probe/aokvqa_val_ids.json"))
    random.Random(3407).shuffle(ids)
    b.jobs_file(B / "jobs_aokvqa.jsonl", [{"bench": "aokvqa", "id": s} for s in ids])
    json.dump({"title": "vmmu-d-bundle", "id": "hongminhquyn/vmmu-d-bundle", "licenses": [{"name": "other"}]}, open(B / "dataset-metadata.json", "w"))
    print(B.name, len(jobs), "traces", round(sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6), "MB")
    src = ["hongminhquyn/vmmu-d-bundle"]
    gate_cell = """z = np.load('gate/do_truoc.npz'); meta = json.loads(str(z['meta'])); w = z['coef'] / z['scale']; b = float(z['intercept'] - (z['coef'] * z['mean'] / z['scale']).sum())
ref = json.load(open('gate/ref_risk_bf16.json')); OUT = '/tmp/states_e11'; a, r = [], []
supervise('python scripts/extract_states.py jobs_gate.jsonl /tmp/states_gate 0 1 --dtype float16 --device auto', '/tmp/states_gate', 'gate', 1.0, 900)
for s, v in ref.items():
    f = f'/tmp/states_gate/E4__thinking__C0/{s}.npz'
    if os.path.exists(f):
        zz = np.load(f); m = json.loads(str(zz['meta'])); h = zz['H'][0, m['layers'].index(meta['layer'])].astype(np.float32)
        a.append(1 / (1 + np.exp(-(h @ w + b)))); r.append(v)
a, r = np.array(a), np.array(r); corr = float(np.corrcoef(a, r)[0, 1]) if len(a) > 2 else 0.0; mad = float(np.abs(a - r).mean()) if len(a) else 1.0
GATE = dict(n=len(a), pearson=corr, mean_abs_diff=mad, ok=bool(len(a) >= 28 and corr >= 0.98 and mad <= 0.03)); print('GATE', GATE, flush=True)
json.dump(GATE, open('/kaggle/working/gate.json', 'w')); assert GATE['ok'], 'gate failed'"""
    nb("vmmu-d-e11", "# Re-read the 1,126 sampled traces (docs/plan_01_11.md)\nStops at the gate if stored Dò-trước risk is not reproduced.",
       [setup("jobs_e11.jsonl"), gate_cell, """for attempt in range(6):
    done = supervise('python scripts/extract_states.py jobs_e11.jsonl /tmp/states_e11 0 1 --dtype float16 --device auto', '/tmp/states_e11', 'states_e11', 8.0, 900)
    if done or time.time() - T0 > 8.0 * 3600: break
zip_out('/tmp/states_e11', 'states_e11'); print(len(glob.glob('/tmp/states_e11/**/*.npz', recursive=True)), 'states', round((time.time() - T0) / 60), 'min'); print(open(LOG).read()[-800:])"""], ROOT / "kaggle_kernel_d", src)
    nb("vmmu-e-bench", "# A-OKVQA validation traces (docs/plan_01_11.md)\nGreedy HF fp16 on 2xT4, one stream. Output zip is rewritten every 15 minutes.",
       [setup("jobs_aokvqa.jsonl"), """for attempt in range(6):
    done = supervise('python scripts/benchmark_traces.py jobs_aokvqa.jsonl /tmp/bench 0 1 --dtype float16 --device auto --max-new 12000', '/tmp/bench', 'bench', 11.0, 1200)
    if done or time.time() - T0 > 11.0 * 3600: break
zip_out('/tmp/bench', 'bench'); print(len(glob.glob('/tmp/bench/**/*.npz', recursive=True)), 'traces', round((time.time() - T0) / 60), 'min'); print(open(LOG).read()[-1500:])"""], ROOT / "kaggle_kernel_e", src)
    print("wrote kernels")


if __name__ == "__main__":
    main()
