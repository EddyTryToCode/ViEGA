"""Gemma 4 12B answers the test sets of docs/gemma_02_11_lock.md, most uncertain first. Fixed wall-clock deadline keeps the spend inside what is left.
  modal run --detach scripts/modal_gemma_test_02_11.py
  modal app stop --yes viega-gemma-t     # stop paying
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
LLAMA_TAG, PARALLEL, CTX, DEADLINE_H, CHUNK = "b11053", 6, 10240, 2.45, 24; MODEL_FILE, MMPROJ_FILE, REPO = "gemma-4-12b-it-Q4_K_M.gguf", "mmproj-F16.gguf", "unsloth/gemma-4-12b-it-GGUF"; PATCH = ROOT / "patches" / "llama-b11053-viega-hidden.patch"
image = (modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11").apt_install("git", "cmake", "build-essential", "libcurl4-openssl-dev", "libgomp1").pip_install("huggingface_hub[hf_transfer]==0.36.0").add_local_file(PATCH, "/opt/viega.patch", copy=True)
         .run_commands(f"git clone --depth 1 --branch {LLAMA_TAG} https://github.com/ggml-org/llama.cpp /opt/llama.cpp", "cd /opt/llama.cpp && git apply /opt/viega.patch", "cd /opt/llama.cpp && cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES='86;89' -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined && cmake --build build -j 16 --target llama-server")
         .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"}).pip_install("httpx", "pyyaml", "pandas", "numpy", "pyarrow", "pillow", "tqdm", "scikit-learn").add_local_dir(ROOT / "modal_bundle_w", "/root/vmmu", copy=True))
models = modal.Volume.from_name("viega-models"); vdata = modal.Volume.from_name("viega-v-data"); out = modal.Volume.from_name("viega-v-out", create_if_missing=True); app = modal.App("viega-gemma-t", image=image)


@app.function(volumes={"/models": models}, timeout=1800)
def fetch() -> str:
    from huggingface_hub import hf_hub_download
    for f in (MODEL_FILE, MMPROJ_FILE):
        hf_hub_download(REPO, f, local_dir="/models/gemma")
    models.commit(); return "ok"


@app.function(gpu=["L4"], volumes={"/models": models, "/vdata": vdata, "/out": out}, timeout=int(DEADLINE_H * 3600) + 900)
def gen(shard: int, n: int) -> str:
    t0 = time.time(); os.chdir("/root/vmmu"); os.makedirs("data", exist_ok=True); os.makedirs("results/thesis/sets", exist_ok=True)
    if not os.path.exists("data/data"):
        os.symlink("/vdata/data", "data/data")
    srv = subprocess.Popen(["/opt/llama.cpp/build/bin/llama-server", "-m", f"/models/gemma/{MODEL_FILE}", "--mmproj", f"/models/gemma/{MMPROJ_FILE}", "-ngl", "99", "--ctx-size", str(PARALLEL * CTX), "--parallel", str(PARALLEL), "-b", "4096", "-ub", "4096", "--host", "127.0.0.1", "--port", "8080", "--seed", "3407", "--temp", "0"], stdout=open("/tmp/server.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(600):
        if srv.poll() is not None:
            raise RuntimeError(open("/tmp/server.log").read()[-1500:])
        try:
            if urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2).status == 200:
                break
        except Exception:
            time.sleep(2)
    env = dict(os.environ, LLAMA_THINKING_URL="http://127.0.0.1:8080", THESIS_SERVER_TAG="modal-l4-gemma4-q4km", PYTHONPATH="/root/vmmu"); rows = json.load(open("manifest_test.json"))[shard::n]; dst = f"/out/shard{shard}"; os.makedirs(dst, exist_ok=True); run = "results/thesis/runs/E16/gemma4/SC1"; os.makedirs(run, exist_ok=True)
    if os.path.exists(f"{dst}/predictions.jsonl"):
        shutil.copy(f"{dst}/predictions.jsonl", f"{run}/predictions.jsonl")
    import csv
    for c in range(0, len(rows), CHUNK):
        if time.time() - t0 > DEADLINE_H * 3600:
            break
        if srv.poll() is not None:
            shutil.copy("/tmp/server.log", f"{dst}/server_crash.log"); out.commit(); raise RuntimeError("server died")
        name = f"W{shard}_{c // CHUNK}"; w = rows[c:c + CHUNK]
        with open(f"results/thesis/sets/{name}.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(w[0].keys())); wr.writeheader(); wr.writerows([dict(r, set=name) for r in w])
        p = subprocess.run([sys.executable, "-m", "src.thesis.cli", "run-intervention", "--exp", "E16", "--set", name, "--name", "SC1", "--model", "gemma4"], env=env, capture_output=True, text=True)
        for f in ("predictions.jsonl", "errors.jsonl"):
            if os.path.exists(f"{run}/{f}"):
                shutil.copy(f"{run}/{f}", f"{dst}/{f}")
        out.commit(); done = sum(1 for _ in open(f"{run}/predictions.jsonl")) if os.path.exists(f"{run}/predictions.jsonl") else 0; print(json.dumps(dict(shard=shard, chunk=c // CHUNK, done=done, minutes=round((time.time() - t0) / 60, 1), err=p.stderr[-200:] if p.returncode else "")), flush=True)
    srv.terminate(); return f"shard {shard}: {(time.time() - t0) / 60:.0f} min"


@app.local_entrypoint()
def main():
    print(fetch.remote(), flush=True)
    for c in [gen.spawn(0, 2), gen.spawn(1, 2)]:
        print(c.get(), flush=True)
