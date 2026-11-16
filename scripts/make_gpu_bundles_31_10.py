"""Jobs and bundles for the GPU part of docs/plan_31_10.md (31/10/2026). Development data only.
  results/thesis/viega/probe/jobs_readcheck.jsonl  test 2 on Modal: 300 items (pilot 150, VMMU H 100, X 50), seed 3407
  kaggle_bundle_c/ + kaggle_kernel_c/              tests 1 and 4 on Kaggle 2xT4, 1,160 traces: pooled start of the trace, vision tower, page embeddings
python scripts/make_gpu_bundles_31_10.py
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
from src.thesis import data, paths  # noqa: E402
from src.thesis.probe_api import RiskProbe  # noqa: E402

FRAME, V = b.FRAME, b.V


def dev():
    pilot = b.ids_file("mmmu_pilot_ids.txt")
    H, X = ([r["sample_id"] for r in data.read_set(k)] for k in "HX")
    forbidden = set(b.ids_file("mmmu_heldout_ids.txt")) | {r["sample_id"] for r in data.read_set("T")}
    assert not forbidden & set(pilot + H + X)
    e4 = b.jl(paths.RUNS_DIR / "E4/thinking/C0/predictions.jsonl")
    return [s for s in pilot if s in e4], H, X


def main():
    pilot, H, X = dev()
    r = random.Random(3407)
    rows = [{"run": "E4/thinking/C0", "sid": s} for s in r.sample(pilot, 150)] + [{"run": "E1/thinking/C0", "sid": s} for s in r.sample(H, 100)] + [{"run": "E5/thinking/C0", "sid": s} for s in r.sample(X, 50)]
    r.shuffle(rows)
    b.jobs_file(V / "probe/jobs_readcheck.jsonl", rows)
    print("readcheck jobs", len(rows))

    B = ROOT / "kaggle_bundle_c"
    jobs = [{"run": "E4/thinking/C0", "sid": s, "frame": FRAME} for s in pilot] + [{"run": "E1/thinking/C0", "sid": s, "frame": FRAME} for s in H] + [{"run": "E5/thinking/C0", "sid": s, "frame": FRAME} for s in X]
    random.Random(0).shuffle(jobs)
    b.common(B, [j["sid"] for j in jobs])
    b.write_runs(B, {"E4/thinking/C0": pilot, "E1/thinking/C0": H, "E5/thinking/C0": X}, with_reasoning=True)
    for f in ("extract_prefix.py", "extract_page_embeddings.py"):
        (B / "scripts" / f).write_bytes((ROOT / "scripts" / f).read_bytes())
    b.jobs_file(B / "jobs_prefix.jsonl", jobs)
    gate = jobs[:30]
    probe = RiskProbe.load("do_truoc")
    ref = {}
    for j in gate:
        z = np.load(V / "probe/states" / j["run"].replace("/", "__") / f"{j['sid']}.npz")
        ref[j["sid"]] = float(probe.risk(z["H"][0, json.loads(str(z["meta"]))["layers"].index(probe.layer)].astype(np.float32)))
    (B / "gate").mkdir(exist_ok=True)
    json.dump(ref, open(B / "gate/ref_risk_bf16.json", "w"))
    (B / "gate/do_truoc.npz").write_bytes((V / "probe_export/do_truoc.npz").read_bytes())
    json.dump({"title": "vmmu-c-bundle", "id": "hongminhquyn/vmmu-c-bundle", "licenses": [{"name": "other"}]}, open(B / "dataset-metadata.json", "w"))
    print(B.name, len(jobs), "traces", round(sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6), "MB")
    kernel()


def kernel():
    KD = ROOT / "kaggle_kernel_c"
    KD.mkdir(exist_ok=True)
    slug = "vmmu-c-prefix"
    enc = {f: base64.b64encode((ROOT / "scripts" / f).read_bytes()).decode() for f in ("extract_states.py", "extract_prefix.py", "extract_page_embeddings.py")}
    cells = []
    code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
    cells.append({"cell_type": "markdown", "metadata": {}, "source": "# Tests 1 and 4 of docs/plan_31_10.md\nPage embeddings, then pooled start of the trace on 1,160 stored traces. HF fp16 on 2xT4. Stops at the gate if the stored Dò-trước risk is not reproduced."})
    code(f"ENC = {json.dumps(enc)}\n" + """import os, glob, json, shutil, subprocess, time, signal, zipfile, base64
import numpy as np
T0 = time.time(); DEADLINE_H = 6.0; STALL_S = 600
cands = glob.glob('/kaggle/input/**/jobs_prefix.jsonl', recursive=True)
assert cands, 'bundle not found'
BUNDLE = os.path.dirname(cands[0]); WORK = '/tmp/vmmu'
shutil.copytree(BUNDLE, WORK, dirs_exist_ok=True); os.chdir(WORK)
for f, b in ENC.items(): open('scripts/' + f, 'wb').write(base64.b64decode(b))
os.environ['HF_HOME'] = '/tmp/hf'
print(subprocess.run('nvidia-smi --query-gpu=index,name,memory.total --format=csv', shell=True, capture_output=True, text=True).stdout)
print(subprocess.run('pip install -q "transformers==5.16.1" accelerate 2>&1 | tail -2', shell=True, capture_output=True, text=True).stdout)
env = dict(os.environ, VMMU_ROOT=WORK, PYTHONPATH=WORK)""")
    code("""# page embeddings (control): cannot harm the rest if they fail
for name, model in (('siglip', 'google/siglip-base-patch16-384'), ('clip', 'openai/clip-vit-large-patch14-336')):
    r = subprocess.run(f'python scripts/extract_page_embeddings.py jobs_prefix.jsonl /kaggle/working/page_{name}.npz --model {model}', shell=True, env=env, capture_output=True, text=True)
    print(name, r.stdout[-300:], r.stderr[-400:])
print(f'{(time.time()-T0)/60:.0f} min')""")
    code("""OUT = '/tmp/states_prefix'
jobs = [json.loads(l) for l in open('jobs_prefix.jsonl')]
key = lambda j: (j['run'].replace('/', '__'), j['sid'])
have = lambda: {(os.path.basename(os.path.dirname(f)), os.path.basename(f)[:-4]) for f in glob.glob(f'{OUT}/*/*.npz')}
LOG = '/kaggle/working/extract_prefix.log'
def run_jobs(jobs_now, deadline_h):
    skipped = []
    while True:
        rest = [j for j in jobs_now if key(j) not in have() and key(j) not in skipped]
        if not rest or time.time() - T0 > deadline_h * 3600: break
        jf = '/tmp/rest.jsonl'; open(jf, 'w').writelines(json.dumps(j, ensure_ascii=False) + '\\n' for j in rest)
        p = subprocess.Popen(f'python scripts/extract_prefix.py {jf} {OUT} --dtype float16 --device auto', shell=True, start_new_session=True, env=env, stdout=open(LOG, 'a'), stderr=subprocess.STDOUT)
        last_n, last_t, last_zip = len(have()), time.time(), time.time()
        while p.poll() is None:
            time.sleep(20); n = len(have())
            if n > last_n: last_n, last_t = n, time.time()
            if time.time() - last_zip > 900: zip_out(); last_zip = time.time()
            if time.time() - T0 > deadline_h * 3600 or (time.time() - last_t > STALL_S and n > 0):
                stuck = next((key(j) for j in rest if key(j) not in have()), None)
                os.killpg(p.pid, signal.SIGKILL); skipped.append(stuck); print('stall/deadline, skipped', stuck, flush=True); break
        if p.poll() is not None and p.returncode not in (0, None) and len(have()) == last_n: break
    return skipped
def zip_out():
    with zipfile.ZipFile('/kaggle/working/states_prefix.zip', 'w', zipfile.ZIP_STORED) as zf:
        for f in glob.glob(f'{OUT}/*/*.npz'):
            zf.write(f, os.path.relpath(f, '/tmp'))
gate = jobs[:30]
run_jobs(gate, 0.6)
z = np.load('gate/do_truoc.npz'); meta = json.loads(str(z['meta'])); w = z['coef'] / z['scale']; b = float(z['intercept'] - (z['coef'] * z['mean'] / z['scale']).sum())
ref = json.load(open('gate/ref_risk_bf16.json')); a, r = [], []
for j in gate:
    f = f"{OUT}/{key(j)[0]}/{j['sid']}.npz"
    if os.path.exists(f):
        zz = np.load(f); m = json.loads(str(zz['meta'])); h = zz['H0'][m['layers'].index(meta['layer'])].astype(np.float32)
        a.append(1 / (1 + np.exp(-(h @ w + b)))); r.append(ref[j['sid']])
a, r = np.array(a), np.array(r); corr = float(np.corrcoef(a, r)[0, 1]) if len(a) > 2 else 0.0; mad = float(np.abs(a - r).mean()) if len(a) else 1.0
GATE = dict(n=len(a), pearson=corr, mean_abs_diff=mad, ok=bool(len(a) >= 28 and corr >= 0.98 and mad <= 0.03)); print('GATE', GATE, flush=True)
json.dump(GATE, open('/kaggle/working/gate.json', 'w'))
print(open(LOG).read()[-1500:])
assert GATE['ok'], 'gate failed'""")
    code("""skipped = run_jobs(jobs, DEADLINE_H)
print(f'prefix: {len(have())}/{len(jobs)} traces, skipped {skipped}, {(time.time()-T0)/60:.0f} min')
print(open(LOG).read()[-800:])
zip_out(); print('zip', os.path.getsize('/kaggle/working/states_prefix.zip') / 1e6, 'MB')""")
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(KD / f"{slug}.ipynb", "w"), ensure_ascii=False, indent=1)
    json.dump({"id": f"hongminhquyn/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
               "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["hongminhquyn/vmmu-c-bundle"], "kernel_sources": [], "competition_sources": []},
              open(KD / "kernel-metadata.json", "w"), indent=1)
    print("wrote", KD)


if __name__ == "__main__":
    main()
