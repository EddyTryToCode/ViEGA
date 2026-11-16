"""B1 + B2 of docs/plan_30_10.md on Modal L4: pre-generation states with pooled readouts (B1) and with a blank page image (B2).

HF transformers bf16 (the dtype of the stored probe training states), one 8B model per L4. Code bundle: modal_bundle_b/ (built by
scripts/make_gpu_bundles_30_10.py); page images: ~40 MB parquet shards in the Modal volume "viega-b-data" (/data), uploaded
file by file with retries because one 1.8 GB upload kept failing on a flaky connection (29/10). Gate first: the 30 gate items must reproduce the stored Dò-trước risks (Pearson >= 0.98,
mean abs diff <= 0.03); only then B1 (2 shards) and B2 run in parallel. States go to the Modal volume "viega-b-out".
  modal run --detach scripts/modal_extract.py          # gate, then the three containers
  modal volume get viega-b-out / results/thesis/viega/probe/   # afterwards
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
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "transformers==5.16.1", "accelerate", "pillow", "pyarrow", "numpy", "pyyaml",
                 "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/hf", "VMMU_ROOT": "/root/vmmu"})
    .add_local_dir(ROOT / "modal_bundle_b", "/root/vmmu", copy=True)
)
hf = modal.Volume.from_name("viega-hf", create_if_missing=True)
imgs = modal.Volume.from_name("viega-b-data")
out = modal.Volume.from_name("viega-b-out", create_if_missing=True)
app = modal.App("viega-extract-b", image=image)
VOLS = {"/hf": hf, "/out": out, "/vdata": imgs}
GPUS = ["L4", "A10G", "L40S"]  # L4 sat unscheduled for over an hour on 29/10; any 24 GB+ card holds the 8B model in bf16


def _extract(jobs: str, dst: str, shard: int, n_shards: int, flags: list, limit: int = 0) -> str:
    os.makedirs("/root/vmmu/data", exist_ok=True)
    if not os.path.exists("/root/vmmu/data/data"):
        os.symlink("/vdata/data", "/root/vmmu/data/data")
    cmd = ["python", "/root/vmmu/scripts/extract_states.py", jobs, dst, str(shard), str(n_shards), "--model", "Qwen/Qwen3-VL-8B-Thinking",
           "--dtype", "bfloat16", "--device", "cuda", "--pre-only"] + flags + (["--limit", str(limit)] if limit else [])
    stop = threading.Event()

    def committer():
        while not stop.wait(300):
            out.commit()

    th = threading.Thread(target=committer, daemon=True)
    th.start()
    p = subprocess.run(cmd, cwd="/root/vmmu", capture_output=True, text=True)
    stop.set()
    out.commit()
    hf.commit()
    return (p.stdout[-2000:] + "\n" + p.stderr[-2000:])


@app.function(gpu=GPUS, volumes=VOLS, timeout=3600)
def gate() -> dict:
    import numpy as np
    log = _extract("/root/vmmu/gate/jobs_gate.jsonl", "/out/states_gate_b", 0, 1, ["--pool"])
    z = np.load("/root/vmmu/gate/do_truoc.npz")
    meta = json.loads(str(z["meta"]))
    w = z["coef"] / z["scale"]
    b = float(z["intercept"] - (z["coef"] * z["mean"] / z["scale"]).sum())
    ref = json.load(open("/root/vmmu/gate/ref_risk_bf16.json"))
    a, r = [], []
    for f in Path("/out/states_gate_b").glob("*/*.npz"):
        zz = np.load(f)
        m = json.loads(str(zz["meta"]))
        h = zz["H"][0, m["layers"].index(meta["layer"])].astype(np.float32)
        a.append(1 / (1 + np.exp(-(h @ w + b)))); r.append(ref[f.name[:-4]])
    a, r = np.array(a), np.array(r)
    corr = float(np.corrcoef(a, r)[0, 1]) if len(a) > 2 else 0.0
    mad = float(np.abs(a - r).mean()) if len(a) else 1.0
    res = {"n": int(len(a)), "pearson": corr, "mean_abs_diff": mad, "ok": bool(len(a) >= 28 and corr >= 0.98 and mad <= 0.03)}
    json.dump(res, open("/out/gate_b.json", "w")); out.commit()
    res["log_tail"] = log[-800:]
    return res


@app.function(gpu=GPUS, volumes=VOLS, timeout=5 * 3600)
def work(jobs: str, dst: str, shard: int, n_shards: int, flags: list) -> str:
    t0 = time.time()
    log = _extract(jobs, dst, shard, n_shards, flags)
    n = len(list(Path(dst).glob("*/*.npz")))
    return f"{dst} shard {shard}: {n} files in volume, {(time.time() - t0) / 60:.0f} min\n{log[-600:]}"


@app.local_entrypoint()
def main():
    g = gate.remote()
    print("GATE", json.dumps({k: v for k, v in g.items() if k != "log_tail"}))
    if not g["ok"]:
        print(g["log_tail"])
        return
    calls = [work.spawn("/root/vmmu/jobs_b1.jsonl", "/out/states_pool", 0, 2, ["--pool"]),
             work.spawn("/root/vmmu/jobs_b1.jsonl", "/out/states_pool", 1, 2, ["--pool"]),
             work.spawn("/root/vmmu/jobs_b2.jsonl", "/out/states_blank", 0, 1, ["--blank"])]
    for c in calls:
        print(c.get())
