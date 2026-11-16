"""Runs scripts/make_modal_ask1_02_11.py jobs on Modal, two containers, bf16. modal run --detach scripts/modal_ask1_02_11.py"""
from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
image = (modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.8.0", "torchvision==0.23.0", "transformers==5.16.1", "accelerate", "pillow", "pyarrow", "numpy", "pyyaml", "huggingface_hub[hf_transfer]").env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/hf", "VMMU_ROOT": "/root/vmmu"}).add_local_dir(ROOT / "modal_bundle_k", "/root/vmmu", copy=True))
hf = modal.Volume.from_name("viega-hf"); imgs = modal.Volume.from_name("viega-b-data"); out = modal.Volume.from_name("viega-k-out", create_if_missing=True); app = modal.App("viega-ask-k", image=image)


@app.function(gpu=["L4", "A10G"], volumes={"/hf": hf, "/out": out, "/vdata": imgs}, timeout=4 * 3600)
def work(shard: int) -> str:
    os.makedirs("/root/vmmu/data", exist_ok=True)
    if not os.path.exists("/root/vmmu/data/data"):
        os.symlink("/vdata/data", "/root/vmmu/data/data")
    stop = threading.Event(); threading.Thread(target=lambda: [out.commit() for _ in iter(lambda: stop.wait(240), True)], daemon=True).start()
    p = subprocess.run(["python", "scripts/extract_full_02_11.py", "jobs_ask1.jsonl", "/out/states_ask1", str(shard), "2", "--dtype", "bfloat16", "--device", "cuda"], cwd="/root/vmmu", capture_output=True, text=True); stop.set(); out.commit(); return p.stdout[-600:] + p.stderr[-400:]


@app.local_entrypoint()
def main():
    for c in [work.spawn(0), work.spawn(1)]:
        print(c.get(), flush=True)
