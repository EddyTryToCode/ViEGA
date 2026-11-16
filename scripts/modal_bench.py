"""Benchmark traces on Modal (docs/plan_01_11.md). Code: modal_bundle_b/ + scripts/benchmark_traces.py + scripts/extract_states.py.
  modal run --detach scripts/modal_bench.py --jobs results/thesis/viega/probe/jobs_bench_smoke.jsonl --tag bench_smoke --containers 1 --deadline-min 35 --max-new 6000
  modal volume get viega-b-out <tag> results/thesis/viega/probe/
"""
from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "transformers==5.16.1", "accelerate", "pillow", "pyarrow", "numpy", "pyyaml", "datasets",
                 "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/hf", "VMMU_ROOT": "/root/vmmu"})
    .add_local_dir(ROOT / "modal_bundle_b", "/root/vmmu", copy=True)
    .add_local_file(ROOT / "scripts/benchmark_traces.py", "/root/vmmu/scripts/benchmark_traces.py", copy=True)
    .add_local_file(ROOT / "scripts/extract_states.py", "/root/vmmu/scripts/extract_states.py", copy=True)
)
hf = modal.Volume.from_name("viega-hf", create_if_missing=True)
out = modal.Volume.from_name("viega-b-out", create_if_missing=True)
app = modal.App("viega-bench", image=image)
VOLS = {"/hf": hf, "/out": out}
GPUS = ["A10G", "L4", "L40S"]


@app.function(gpu=GPUS, volumes=VOLS, timeout=6 * 3600)
def work(jobs: str, tag: str, shard: int, n_shards: int, deadline_min: float, max_new: int) -> str:
    Path("/tmp/jobs.jsonl").write_text(jobs, encoding="utf-8")
    stop = threading.Event()

    def committer():
        while not stop.wait(120):
            out.commit()

    threading.Thread(target=committer, daemon=True).start()
    cmd = ["python", "/root/vmmu/scripts/benchmark_traces.py", "/tmp/jobs.jsonl", f"/out/{tag}", str(shard), str(n_shards), "--deadline-min", str(deadline_min), "--max-new", str(max_new)]
    p = subprocess.run(cmd, cwd="/root/vmmu", capture_output=True, text=True, env=dict(os.environ, PYTHONPATH="/root/vmmu"))
    stop.set(); out.commit()
    return p.stdout[-3000:] + "\n" + p.stderr[-1500:]


@app.local_entrypoint()
def main(jobs: str, tag: str, containers: int = 1, deadline_min: float = 35, max_new: int = 6000):
    text = Path(jobs).read_text(encoding="utf-8")
    for c in [work.spawn(text, tag, i, containers, deadline_min, max_new) for i in range(containers)]:
        print(c.get())
