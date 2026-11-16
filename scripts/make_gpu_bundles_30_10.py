"""Bundles for the GPU part of docs/plan_30_10.md (29/10/2026).

  modal_bundle_b/   B1 (pooled pre-generation states, train 1,159 + held-out 1,330) and B2 (blank image, held-out 1,330 + VMMU T 200),
                    run by scripts/modal_extract.py on Modal L4 (bf16, same dtype as the stored probe training states).
  kaggle_bundle_b3/ B3 (states after thinking for the 490 sampled traces of E9; the 41 items with both right and wrong samples first),
                    run by the notebook kaggle_kernel_b3/ on Kaggle 2xT4 (fp16, device auto, as the earlier Kaggle extractions).
Each bundle holds src/, configs/, the predictions it needs (no reasoning text unless the job reads the trace), a parquet subset with
only the needed page images, scripts/extract_states.py and the job lists. Gate jobs: 30 held-out MMMU-Pro items whose stored `pre`
state must be reproduced (Dò-trước risk correlation >= 0.98, mean abs diff <= 0.03), as in docs/vmmu_pre_routing_prereg.md.
python scripts/make_gpu_bundles_30_10.py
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

KEEP = ("sample_id", "id", "subject", "ground_truth", "parsed_answer", "is_correct", "correct", "prompt_tokens",
        "completion_tokens", "condition", "set", "exp")
FRAME = "Đáp án: {"
V = paths.RESULTS_DIR / "viega"


def jl(p):
    return {json.loads(l)["sample_id"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


def ids_file(name):
    return [l.strip() for l in open(V / "logprob_pilot" / name) if l.strip()]


def write_runs(B, runs, with_reasoning=False):
    keep = KEEP + (("reasoning_content",) if with_reasoning else ())
    for run, ids in runs.items():
        recs = jl(paths.RUNS_DIR / run / "predictions.jsonl")
        d = B / "results/thesis/runs" / run
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "predictions.jsonl", "w", encoding="utf-8") as f:
            for s in ids:
                if s in recs:
                    f.write(json.dumps({k: v for k, v in recs[s].items() if k in keep}, ensure_ascii=False) + "\n")


def common(B, sids):
    if B.exists():
        shutil.rmtree(B)
    shutil.copytree(ROOT / "src", B / "src", ignore=shutil.ignore_patterns("__pycache__", "notebook_generators"))
    (B / "configs").mkdir()
    shutil.copy(paths.MODELS_CONFIG, B / "configs/thesis_models.yaml")
    (B / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/extract_states.py", B / "scripts/extract_states.py")
    dd = B / "data/data"
    dd.mkdir(parents=True)
    vm = sorted({s for s in sids if not s.startswith(data.MMMU_PRO_PREFIX)})
    mm = sorted({s for s in sids if s.startswith(data.MMMU_PRO_PREFIX)})
    if vm:
        pq.write_table(pa.concat_tables([pq.read_table(f, filters=[("ID", "in", vm)]) for f in data.parquet_files("full_vqa")]),
                       dd / "full_vqa-00000-of-00001.parquet")
    if mm:
        pq.write_table(pa.concat_tables([pq.read_table(f, filters=[("ID", "in", mm)]) for f in data.parquet_files(data.MMMU_PRO_SPLIT)]),
                       dd / f"{data.MMMU_PRO_SPLIT}-00000-of-00001.parquet")


def gate_ref(B, gate_ids):
    """Reference Dò-trước risks on the stored bf16 states for the gate items, + the probe file."""
    probe = RiskProbe.load("do_truoc")
    ref = {}
    for s in gate_ids:
        z = np.load(V / "probe/states/E4__thinking__C0" / f"{s}.npz")
        m = json.loads(str(z["meta"]))
        ref[s] = float(probe.risk(z["H"][0, m["layers"].index(probe.layer)].astype(np.float32)))
    (B / "gate").mkdir(exist_ok=True)
    json.dump(ref, open(B / "gate/ref_risk_bf16.json", "w"))
    shutil.copy(V / "probe_export/do_truoc.npz", B / "gate/do_truoc.npz")


def jobs_file(path, jobs):
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs)


def bundle_b():
    B = ROOT / "modal_bundle_b"
    pilot, held = ids_file("mmmu_pilot_ids.txt"), ids_file("mmmu_heldout_ids.txt")
    H, X, T = ([r["sample_id"] for r in data.read_set(k)] for k in "HXT")
    e4 = jl(paths.RUNS_DIR / "E4/thinking/C0/predictions.jsonl")
    common(B, pilot + held + H + X + T)
    write_runs(B, {"E4/thinking/C0": [s for s in pilot + held if s in e4], "E1/thinking/C0": H, "E5/thinking/C0": X, "E3/thinking/C0": T})
    b1 = [{"run": "E4/thinking/C0", "sid": s, "frame": FRAME} for s in pilot + held if s in e4] + \
         [{"run": "E1/thinking/C0", "sid": s, "frame": FRAME} for s in H] + [{"run": "E5/thinking/C0", "sid": s, "frame": FRAME} for s in X]
    b2 = [{"run": "E4/thinking/C0", "sid": s, "frame": FRAME} for s in held if s in e4] + [{"run": "E3/thinking/C0", "sid": s, "frame": FRAME} for s in T]
    random.Random(0).shuffle(b1); random.Random(1).shuffle(b2)
    gate = sorted(s for s in held if s in e4)[:30]
    gate_ref(B, gate)
    jobs_file(B / "jobs_b1.jsonl", b1); jobs_file(B / "jobs_b2.jsonl", b2)
    jobs_file(B / "gate/jobs_gate.jsonl", [{"run": "E4/thinking/C0", "sid": s, "frame": FRAME} for s in gate])
    size = sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6
    print(f"{B.name}: B1 {len(b1)} jobs, B2 {len(b2)} jobs, gate {len(gate)}, {size:.0f} MB")


def bundle_b3():
    B = ROOT / "kaggle_bundle_b3"
    runs = {f"E9/thinking/SC{k}": None for k in range(1, 5)}
    recs = {r: jl(paths.RUNS_DIR / r / "predictions.jsonl") for r in runs}
    outcome = {}
    for r, rs in recs.items():
        for s, x in rs.items():
            if (x.get("reasoning_content") or "").strip():
                outcome.setdefault(s, set()).add(bool(x["is_correct"]))
    mixed = {s for s, v in outcome.items() if len(v) > 1}
    jobs = [{"run": r, "sid": s, "frame": FRAME} for r, rs in recs.items() for s, x in rs.items() if (x.get("reasoning_content") or "").strip()]
    random.Random(0).shuffle(jobs)
    jobs.sort(key=lambda j: j["sid"] not in mixed)  # stable: the 41 mixed items first
    sids = sorted(outcome)
    common(B, sids)
    write_runs(B, {r: list(rs) for r, rs in recs.items()}, with_reasoning=True)
    jobs_file(B / "jobs_b3.jsonl", jobs)
    json.dump({"title": "vmmu-b3-bundle", "id": "hongminhquyn/vmmu-b3-bundle", "licenses": [{"name": "other"}]},
              open(B / "dataset-metadata.json", "w"))
    size = sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6
    print(f"{B.name}: {len(jobs)} traces ({sum(j['sid'] in mixed for j in jobs)} of the {len(mixed)} mixed items first), {size:.0f} MB")
    return B


def kernel_b3():
    KD = ROOT / "kaggle_kernel_b3"
    KD.mkdir(exist_ok=True)
    slug = "vmmu-b3-within-item"
    b64 = base64.b64encode((ROOT / "scripts/extract_states.py").read_bytes()).decode()
    cells = []
    code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
    cells.append({"cell_type": "markdown", "metadata": {}, "source": "# B3 (docs/plan_30_10.md): states after thinking for the E9 sampled traces\n"
                  "HF fp16 on 2xT4. Deadline 2.2 h (GPU quota). Output: `/kaggle/working/states_b3.zip`."})
    code(f"EXTRACT_B64 = '{b64}'\n" + """import os, glob, json, shutil, subprocess, time, signal, zipfile, base64
T0 = time.time(); DEADLINE_H = 2.2; STALL_S = 600
cands = glob.glob('/kaggle/input/**/scripts/extract_states.py', recursive=True)
assert cands, 'bundle not found'
BUNDLE = os.path.dirname(os.path.dirname(cands[0])); WORK = '/tmp/vmmu'
shutil.copytree(BUNDLE, WORK, dirs_exist_ok=True); os.chdir(WORK)
open('scripts/extract_states.py', 'wb').write(base64.b64decode(EXTRACT_B64))
os.environ['HF_HOME'] = '/tmp/hf'
print(subprocess.run('nvidia-smi --query-gpu=index,name,memory.total --format=csv', shell=True, capture_output=True, text=True).stdout)
print(subprocess.run('pip install -q "transformers==5.16.1" accelerate 2>&1 | tail -2', shell=True, capture_output=True, text=True).stdout)""")
    code("""env = dict(os.environ, VMMU_ROOT=WORK)
OUT = '/tmp/states_b3'
jobs = [json.loads(l) for l in open('jobs_b3.jsonl')]
key = lambda j: (j['run'].replace('/', '__'), j['sid'])
have = lambda: {(os.path.basename(os.path.dirname(f)), os.path.basename(f)[:-4]) for f in glob.glob(f'{OUT}/*/*.npz')}
skipped = []
def zip_out():
    with zipfile.ZipFile('/kaggle/working/states_b3.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in glob.glob(f'{OUT}/*/*.npz'):
            zf.write(f, os.path.relpath(f, '/tmp'))
while True:
    rest = [j for j in jobs if key(j) not in have() and key(j) not in skipped]
    if not rest or time.time() - T0 > DEADLINE_H * 3600: break
    jf = '/tmp/b3_rest.jsonl'; open(jf, 'w').writelines(json.dumps(j, ensure_ascii=False) + '\\n' for j in rest)
    p = subprocess.Popen(f'python scripts/extract_states.py {jf} {OUT} 0 1 --model Qwen/Qwen3-VL-8B-Thinking --dtype float16 --device auto',
                         shell=True, start_new_session=True, env=env, stdout=open('/kaggle/working/extract_b3.log', 'a'), stderr=subprocess.STDOUT)
    last_n, last_t, last_zip = len(have()), time.time(), time.time()
    while p.poll() is None:
        time.sleep(20); n = len(have())
        if n > last_n: last_n, last_t = n, time.time()
        if time.time() - last_zip > 900: zip_out(); last_zip = time.time()
        if time.time() - T0 > DEADLINE_H * 3600 or (time.time() - last_t > STALL_S and n > 0):
            stuck = next((key(j) for j in rest if key(j) not in have()), None)
            os.killpg(p.pid, signal.SIGKILL); skipped.append(stuck); print('stall/deadline, skipped', stuck, flush=True); break
    if p.poll() is not None and p.returncode not in (0, None) and len(have()) == last_n: break
print(f'B3: {len(have())}/{len(jobs)} traces, skipped {skipped}, {(time.time()-T0)/60:.0f} min')
print(open('/kaggle/working/extract_b3.log').read()[-1500:])
zip_out(); print('zip', os.path.getsize('/kaggle/working/states_b3.zip') / 1e6, 'MB')""")
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(KD / f"{slug}.ipynb", "w"), ensure_ascii=False, indent=1)
    json.dump({"id": f"hongminhquyn/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
               "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
               "dataset_sources": ["hongminhquyn/vmmu-b3-bundle"], "kernel_sources": [], "competition_sources": []},
              open(KD / "kernel-metadata.json", "w"), indent=1)
    print("wrote", KD)


if __name__ == "__main__":
    bundle_b(); bundle_b3(); kernel_b3()
