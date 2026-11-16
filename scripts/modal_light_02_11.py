"""Experiments 8 and 9 of docs/plan_02_11_phuluc.md on Modal, section 2. L4 or A10G only. Stops by itself when the jobs end.
  python scripts/make_modal_light_02_11.py
  modal run --detach scripts/modal_light_02_11.py
  modal volume get viega-j-out states_2b results/thesis/viega/probe/ ; same for states_4b_pre and judge
"""
from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
image = (modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.8.0", "torchvision==0.23.0", "transformers==5.16.1", "accelerate", "pillow", "pyarrow", "numpy", "pyyaml", "huggingface_hub[hf_transfer]").env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/hf", "VMMU_ROOT": "/root/vmmu"}).add_local_dir(ROOT / "modal_bundle_j", "/root/vmmu", copy=True))
hf = modal.Volume.from_name("viega-hf", create_if_missing=True); imgs = modal.Volume.from_name("viega-b-data"); out = modal.Volume.from_name("viega-j-out", create_if_missing=True)
app = modal.App("viega-light-j", image=image); VOLS = {"/hf": hf, "/out": out, "/vdata": imgs}; GPUS = ["L4", "A10G"]


def _run(cmd):
    os.makedirs("/root/vmmu/data", exist_ok=True)
    if not os.path.exists("/root/vmmu/data/data"):
        os.symlink("/vdata/data", "/root/vmmu/data/data")
    stop = threading.Event()
    threading.Thread(target=lambda: [out.commit() for _ in iter(lambda: stop.wait(240), True)], daemon=True).start()
    p = subprocess.run(cmd, cwd="/root/vmmu", capture_output=True, text=True); stop.set(); out.commit(); hf.commit(); return p.stdout[-1200:] + "\n" + p.stderr[-800:]


@app.function(gpu=GPUS, volumes=VOLS, timeout=3 * 3600)
def pre(model: str, dst: str, shard: int, n: int) -> str:
    return _run(["python", "scripts/extract_full_02_11.py", "jobs_pre.jsonl", f"/out/{dst}", str(shard), str(n), "--model", model, "--dtype", "bfloat16", "--device", "cuda"])


@app.function(gpu=GPUS, volumes=VOLS, timeout=3 * 3600)
def judge(shard: int, n: int) -> str:
    return _run(["python", "scripts/judge_traces_02_11.py", "jobs_judge.jsonl", "/out/judge", str(shard), str(n)])


@app.local_entrypoint()
def main():
    calls = [pre.spawn("Qwen/Qwen3-VL-2B-Thinking", "states_2b", 0, 1), pre.spawn("Qwen/Qwen3-VL-4B-Thinking", "states_4b_pre", 0, 1), judge.spawn(0, 2), judge.spawn(1, 2)]
    for c in calls:
        print(c.get(), flush=True)
