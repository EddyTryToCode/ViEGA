"""Test 2 of docs/plan_31_10.md on Modal: read-then-check and start-of-thinking divergence, 300 development items.
Code: modal_bundle_b/ (src, configs, stored predictions) + scripts/readcheck.py, scripts/extract_states.py; page images in the volume "viega-b-data".
  modal run scripts/modal_readcheck.py --stage gate    # 12 items, prints two samples and the time per item
  modal run --detach scripts/modal_readcheck.py --stage full
  modal volume get viega-b-out readcheck results/thesis/viega/probe/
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
    .add_local_file(ROOT / "scripts/readcheck.py", "/root/vmmu/scripts/readcheck.py", copy=True)
    .add_local_file(ROOT / "scripts/extract_states.py", "/root/vmmu/scripts/extract_states.py", copy=True)
    .add_local_file(ROOT / "results/thesis/viega/probe/jobs_readcheck.jsonl", "/root/vmmu/jobs_readcheck.jsonl", copy=True)
)
hf = modal.Volume.from_name("viega-hf", create_if_missing=True)
imgs = modal.Volume.from_name("viega-b-data")
out = modal.Volume.from_name("viega-b-out", create_if_missing=True)
app = modal.App("viega-readcheck", image=image)
VOLS = {"/hf": hf, "/out": out, "/vdata": imgs}
GPUS = ["L4", "A10G", "L40S"]


def _run(dst: str, shard: int, n_shards: int, limit: int = 0) -> str:
    os.makedirs("/root/vmmu/data", exist_ok=True)
    if not os.path.exists("/root/vmmu/data/data"):
        os.symlink("/vdata/data", "/root/vmmu/data/data")
    cmd = ["python", "/root/vmmu/scripts/readcheck.py", "/root/vmmu/jobs_readcheck.jsonl", dst, str(shard), str(n_shards)] + (["--limit", str(limit)] if limit else [])
    stop = threading.Event()

    def committer():
        while not stop.wait(300):
            out.commit()

    threading.Thread(target=committer, daemon=True).start()
    env = dict(os.environ, PYTHONPATH="/root/vmmu")
    p = subprocess.run(cmd, cwd="/root/vmmu", capture_output=True, text=True, env=env)
    stop.set(); out.commit()
    return p.stdout[-1500:] + "\n" + p.stderr[-1500:]


@app.function(gpu=GPUS, volumes=VOLS, timeout=3600)
def gate() -> dict:
    t0 = time.time()
    log = _run("/out/readcheck_gate", 0, 1, 12)
    fs = sorted(Path("/out/readcheck_gate").glob("*.json"))
    samples = []
    for f in fs[:2]:
        d = json.load(open(f))
        samples.append({"sid": d["sid"], "read_clean": d["read"][0]["text"][:400], "read_noisy": d["read"][1]["text"][:400], "think_clean": d["think"][0]["text"][:200], "think_noisy": d["think"][1]["text"][:200],
                        "n_read": [len(d["read"][0]["ids"]), len(d["read"][1]["ids"])], "n0": [d["n_pre_read"], d["n_pre_think"], d["llama_prompt_tokens"]]})
    gpu = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
    return {"n": len(fs), "min": round((time.time() - t0) / 60, 1), "gpu": gpu, "samples": samples, "log": log[-1500:]}


@app.function(gpu=GPUS, volumes=VOLS, timeout=5 * 3600)
def work(shard: int, n_shards: int) -> str:
    log = _run("/out/readcheck", shard, n_shards)
    return f"shard {shard}: {len(list(Path('/out/readcheck').glob('*.json')))} files\n{log[-400:]}"


@app.local_entrypoint()
def main(stage: str = "gate"):
    if stage == "gate":
        print(json.dumps(gate.remote(), ensure_ascii=False, indent=1))
        return
    for c in [work.spawn(0, 2), work.spawn(1, 2)]:
        print(c.get())
