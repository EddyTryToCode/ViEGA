"""Sampled traces for the test split of docs/benchmark_02_11.md on Modal: llama.cpp and the model of every earlier run, inside the container, so no local machine or web gateway is involved.
Same engine, file and sampling as E11 and E12 (Q4_K_M, F16 mmproj, f16 KV, SC1 = temperature 0.6, top_p 0.95). Four slots per GPU for throughput. Fixed shuffled order, so a stopped run is a random sample.
  modal run --detach scripts/modal_gen_test_02_11.py
  modal app stop --yes viega-gen-t     # stop paying
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
LLAMA_TAG, PARALLEL, CTX, DEADLINE_H, CHUNK = "b11053", 4, 18432, 9.0, 24
MODEL_FILE, MMPROJ_FILE = "Qwen3VL-8B-Thinking-Q4_K_M.gguf", "mmproj-Qwen3VL-8B-Thinking-F16.gguf"; PATCH = ROOT / "patches" / "llama-b11053-viega-hidden.patch"
image = (modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11").apt_install("git", "cmake", "build-essential", "libcurl4-openssl-dev", "libgomp1").pip_install("huggingface_hub[hf_transfer]==0.36.0").add_local_file(PATCH, "/opt/viega.patch", copy=True)
         .run_commands(f"git clone --depth 1 --branch {LLAMA_TAG} https://github.com/ggml-org/llama.cpp /opt/llama.cpp", "cd /opt/llama.cpp && git apply /opt/viega.patch", "cd /opt/llama.cpp && cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES='86;89' -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined && cmake --build build -j 16 --target llama-server")
         .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"}).pip_install("httpx", "pyyaml", "pandas", "numpy", "pyarrow", "pillow", "tqdm", "scikit-learn").add_local_dir(ROOT / "modal_bundle_t", "/root/vmmu", copy=True))
models = modal.Volume.from_name("viega-models"); tdata = modal.Volume.from_name("viega-t-data"); out = modal.Volume.from_name("viega-t-out", create_if_missing=True); app = modal.App("viega-gen-t", image=image)


@app.function(gpu=["L4", "A10G"], volumes={"/models": models, "/vdata": tdata, "/out": out}, timeout=11 * 3600)
def gen(shard: int, n: int, limit: int = 0) -> str:
    t0 = time.time(); os.chdir("/root/vmmu"); os.makedirs("data", exist_ok=True); os.makedirs("results/thesis/sets", exist_ok=True)
    if not os.path.exists("data/data"):
        os.symlink("/vdata/data", "data/data")
    srv = subprocess.Popen(["/opt/llama.cpp/build/bin/llama-server", "-m", f"/models/{MODEL_FILE}", "--mmproj", f"/models/{MMPROJ_FILE}", "-ngl", "99", "-fa", "on", "--ctx-size", str(PARALLEL * CTX), "--parallel", str(PARALLEL), "-ctk", "f16", "-ctv", "f16", "--host", "127.0.0.1", "--port", "8080", "-n", "16384", "--seed", "3407", "--temp", "0"], stdout=open("/tmp/server.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(600):
        try:
            if urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2).status == 200:
                break
        except Exception:
            time.sleep(2)
    env = dict(os.environ, LLAMA_THINKING_URL="http://127.0.0.1:8080", THESIS_SERVER_TAG=f"modal-l4-f16-p{PARALLEL}-{LLAMA_TAG}", PYTHONPATH="/root/vmmu"); rows = json.load(open("manifest.json"))[shard::n]; rows = rows[:limit] if limit else rows; dst = f"/out/shard{shard}"; os.makedirs(dst, exist_ok=True); run = "results/thesis/runs/E13/thinking/SC1"; os.makedirs(run, exist_ok=True)
    if os.path.exists(f"{dst}/predictions.jsonl"):
        shutil.copy(f"{dst}/predictions.jsonl", f"{run}/predictions.jsonl")
    log = []
    for c in range(0, len(rows), CHUNK):
        if time.time() - t0 > DEADLINE_H * 3600:
            log.append("deadline"); break
        name = f"T{shard}_{c // CHUNK}"; w = rows[c:c + CHUNK]
        with open(f"results/thesis/sets/{name}.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(w[0].keys())); wr.writeheader(); wr.writerows([dict(r, set=name) for r in w])
        p = subprocess.run(["python", "-m", "src.thesis.cli", "run-intervention", "--exp", "E13", "--set", name, "--name", "SC1", "--model", "thinking"], env=env, capture_output=True, text=True)
        if p.returncode:
            log.append(p.stderr[-700:])
        for f in ("predictions.jsonl", "errors.jsonl", "run_config.yaml"):
            if os.path.exists(f"{run}/{f}"):
                shutil.copy(f"{run}/{f}", f"{dst}/{f}")
        shutil.copy("/tmp/server.log", f"{dst}/server.log") if c == 0 else None; out.commit(); n_done = sum(1 for _ in open(f"{run}/predictions.jsonl")) if os.path.exists(f"{run}/predictions.jsonl") else 0; print(json.dumps(dict(shard=shard, chunk=c // CHUNK, done=n_done, minutes=round((time.time() - t0) / 60, 1), tail=log[-1:][:1])), flush=True)
    srv.terminate(); return f"shard {shard}: done in {(time.time() - t0) / 60:.0f} min; {log[-2:]}"


@app.local_entrypoint()
def main(limit: int = 0):
    for c in [gen.spawn(0, 2, limit), gen.spawn(1, 2, limit)]:
        print(c.get(), flush=True)
