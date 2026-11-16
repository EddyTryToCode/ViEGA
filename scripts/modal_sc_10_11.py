"""Self-consistency check (docs/plan_sc_10_11.md, hash in docs/plan_sc_10_11.sha256): one more sampled trace (SC2, seed 3409) of Qwen3-VL-8B-Thinking
on the VMMU items of the Chấm split, same engine, file, prompt and sampling as the 02/11 test traces (scripts/modal_gen_test_02_11.py).
Two L4 containers split the fixed shuffled order (results/thesis/viega/mm_order_08_11.json); each stops taking items after 55 min and is killed at 68 min (budget ~2 USD).
  python scripts/modal_sc_10_11.py --bundle          # builds modal_bundle_sc/
  modal run --detach scripts/modal_sc_10_11.py
  modal app stop --yes viega-sc                     # stop paying
"""
from __future__ import annotations

import csv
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
LLAMA_TAG, PARALLEL, CTX, CHUNK = "b11053", 4, 18432, 8
STOP_TAKING_S, KILL_S = 55 * 60, 68 * 60
MODEL_FILE, MMPROJ_FILE = "Qwen3VL-8B-Thinking-Q4_K_M.gguf", "mmproj-Qwen3VL-8B-Thinking-F16.gguf"; PATCH = ROOT / "patches" / "llama-b11053-viega-hidden.patch"
B = ROOT / "modal_bundle_sc"


def bundle():
    if B.exists():
        shutil.rmtree(B)
    shutil.copytree(ROOT / "src", B / "src", ignore=shutil.ignore_patterns("__pycache__", "notebook_generators")); (B / "configs").mkdir(); shutil.copy(ROOT / "configs/thesis_models.yaml", B / "configs/thesis_models.yaml")
    order = [s for s in json.load(open(ROOT / "results/thesis/viega/mm_order_08_11.json")) if not s.startswith("EXAMSV")]
    subj = {s: s.split("_")[0] for s in order}
    man = [{"sample_id": s, "set": "", "subject": subj[s], "visual_type": "", "question_type": "", "baseline_correct": "", "stratum": subj[s], "inclusion_prob": ""} for s in order]
    json.dump(man, open(B / "manifest.json", "w")); print(B.name, len(man), "VMMU items")


if __name__ == "__main__" and "--bundle" in sys.argv:
    bundle(); sys.exit(0)

image = (modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11").apt_install("git", "cmake", "build-essential", "libcurl4-openssl-dev", "libgomp1").pip_install("huggingface_hub[hf_transfer]==0.36.0").add_local_file(PATCH, "/opt/viega.patch", copy=True)
         .run_commands(f"git clone --depth 1 --branch {LLAMA_TAG} https://github.com/ggml-org/llama.cpp /opt/llama.cpp", "cd /opt/llama.cpp && git apply /opt/viega.patch", "cd /opt/llama.cpp && cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES='86;89' -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined && cmake --build build -j 16 --target llama-server")
         .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"}).pip_install("httpx", "pyyaml", "pandas", "numpy", "pyarrow", "pillow", "tqdm", "scikit-learn").add_local_dir(B, "/root/vmmu", copy=True))
models = modal.Volume.from_name("viega-models"); tdata = modal.Volume.from_name("viega-t-data"); out = modal.Volume.from_name("viega-sc-out", create_if_missing=True); app = modal.App("viega-sc", image=image)


@app.function(gpu="L4", volumes={"/models": models, "/vdata": tdata, "/out": out}, timeout=KILL_S)
def gen(shard: int, n: int) -> str:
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
    env = dict(os.environ, LLAMA_THINKING_URL="http://127.0.0.1:8080", THESIS_SERVER_TAG=f"modal-l4-f16-p{PARALLEL}-{LLAMA_TAG}", PYTHONPATH="/root/vmmu"); rows = json.load(open("manifest.json"))[shard::n]; dst = f"/out/shard{shard}"; os.makedirs(dst, exist_ok=True); run = "results/thesis/runs/E22/thinking/SC2"; os.makedirs(run, exist_ok=True)
    log = [f"server up after {time.time() - t0:.0f} s"]
    for c in range(0, len(rows), CHUNK):
        if time.time() - t0 > STOP_TAKING_S:
            log.append("deadline"); break
        name = f"S{shard}_{c // CHUNK}"; w = rows[c:c + CHUNK]
        with open(f"results/thesis/sets/{name}.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(w[0].keys())); wr.writeheader(); wr.writerows([dict(r, set=name) for r in w])
        p = subprocess.run(["python", "-m", "src.thesis.cli", "run-intervention", "--exp", "E22", "--set", name, "--name", "SC2", "--model", "thinking"], env=env, capture_output=True, text=True)
        if p.returncode:
            log.append(p.stderr[-700:])
        for f in ("predictions.jsonl", "errors.jsonl", "run_config.yaml"):
            if os.path.exists(f"{run}/{f}"):
                shutil.copy(f"{run}/{f}", f"{dst}/{f}")
        out.commit(); n_done = sum(1 for _ in open(f"{run}/predictions.jsonl")) if os.path.exists(f"{run}/predictions.jsonl") else 0
        print(json.dumps(dict(shard=shard, chunk=c // CHUNK, done=n_done, minutes=round((time.time() - t0) / 60, 1), tail=log[-1:])), flush=True)
    srv.terminate(); return f"shard {shard}: {(time.time() - t0) / 60:.0f} min; {log[:1] + log[-2:]}"


@app.local_entrypoint()
def main():
    for c in [gen.spawn(0, 2), gen.spawn(1, 2)]:
        print(c.get(), flush=True)
