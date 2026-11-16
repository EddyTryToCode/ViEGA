"""Experiment 7 of docs/plan_02_11.md on Modal: gate, then two containers read the asked traces. bf16, the dtype of the stored states of these sets. Also the dry run of the re-read path for experiment 5.
  python scripts/make_modal_ask_02_11.py
  modal run --detach scripts/modal_ask_02_11.py
  modal volume get viega-i-out states_ask results/thesis/viega/probe/     # afterwards
L40S is left out on purpose: it costs more than twice as much.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
image = (modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.8.0", "torchvision==0.23.0", "transformers==5.16.1", "accelerate", "pillow", "pyarrow", "numpy", "pyyaml", "huggingface_hub[hf_transfer]").env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/hf", "VMMU_ROOT": "/root/vmmu"}).add_local_dir(ROOT / "modal_bundle_i", "/root/vmmu", copy=True))
hf = modal.Volume.from_name("viega-hf", create_if_missing=True); imgs = modal.Volume.from_name("viega-b-data"); out = modal.Volume.from_name("viega-i-out", create_if_missing=True)
app = modal.App("viega-ask-i", image=image); VOLS = {"/hf": hf, "/out": out, "/vdata": imgs}; GPUS = ["L4", "A10G"]


def _extract(jobs: str, dst: str, shard: int, n_shards: int) -> str:
    os.makedirs("/root/vmmu/data", exist_ok=True)
    if not os.path.exists("/root/vmmu/data/data"):
        os.symlink("/vdata/data", "/root/vmmu/data/data")
    stop = threading.Event()

    def committer():
        while not stop.wait(300):
            out.commit()

    threading.Thread(target=committer, daemon=True).start()
    p = subprocess.run(["python", "/root/vmmu/scripts/extract_full_02_11.py", jobs, dst, str(shard), str(n_shards), "--dtype", "bfloat16", "--device", "cuda"], cwd="/root/vmmu", capture_output=True, text=True)
    stop.set(); out.commit(); hf.commit(); return p.stdout[-1500:] + "\n" + p.stderr[-1500:]


@app.function(gpu=GPUS, volumes=VOLS, timeout=3600)
def gate() -> dict:
    import numpy as np
    log = _extract("/root/vmmu/jobs_gate.jsonl", "/out/states_gate_i", 0, 1)
    z = np.load("/root/vmmu/gate/do_truoc.npz"); meta = json.loads(str(z["meta"])); w = z["coef"] / z["scale"]; b = float(z["intercept"] - (z["coef"] * z["mean"] / z["scale"]).sum()); ref = json.load(open("/root/vmmu/gate/ref_risk_bf16.json")); a, r = [], []
    for f in Path("/out/states_gate_i").glob("*/*.npz"):
        zz = np.load(f); m = json.loads(str(zz["meta"])); h = zz["H"][0, m["layers"].index(meta["layer"])].astype(np.float32); a.append(1 / (1 + np.exp(-(h @ w + b)))); r.append(ref[f.name[:-4]])
    a, r = np.array(a), np.array(r); corr = float(np.corrcoef(a, r)[0, 1]) if len(a) > 2 else 0.0; mad = float(np.abs(a - r).mean()) if len(a) else 1.0; res = dict(n=int(len(a)), pearson=corr, mean_abs_diff=mad, ok=bool(len(a) >= 28 and corr >= .98 and mad <= .03)); json.dump(res, open("/out/gate_i.json", "w")); out.commit(); res["log_tail"] = log[-800:]; return res


@app.function(gpu=GPUS, volumes=VOLS, timeout=4 * 3600)
def work(shard: int) -> str:
    t0 = time.time(); log = _extract("/root/vmmu/jobs_ask.jsonl", "/out/states_ask", shard, 2); return f"shard {shard}: {len(list(Path('/out/states_ask').glob('*/*.npz')))} files, {(time.time() - t0) / 60:.0f} min\n{log[-500:]}"


@app.function(gpu=GPUS, volumes=VOLS, timeout=4 * 3600)
def work2(shard: int) -> str:
    t0 = time.time(); log = _extract("/root/vmmu/jobs_ask2.jsonl", "/out/states_ask2", shard, 2); return f"shard {shard}: {len(list(Path('/out/states_ask2').glob('*/*.npz')))} files, {(time.time() - t0) / 60:.0f} min\n{log[-500:]}"


@app.local_entrypoint()
def second():
    for c in [work2.spawn(0), work2.spawn(1)]:
        print(c.get(), flush=True)


@app.local_entrypoint()
def main():
    g = gate.remote(); print("GATE", json.dumps({k: v for k, v in g.items() if k != "log_tail"}))
    if not g["ok"]:
        print(g["log_tail"]); return
    for c in [work.spawn(0), work.spawn(1)]:
        print(c.get())
