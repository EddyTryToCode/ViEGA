"""Patched llama-server (patches/llama-b11053-viega-hidden.patch) on a Modal GPU, exposed as a web endpoint.

Same engine as every Kaggle run (llama.cpp b11053, Qwen3-VL-8B-Thinking Q4_K_M + F16 mmproj, f16 KV, 2 slots x 18,432,
-n 16384, seed 3407); the patch adds the layer states of the last prompt token to the first streamed chunk
("viega_hidden"), so the agent senses from the very prefill that thinks (docs/agent_live2_prereg.md).
Only llama-server runs remotely: the orchestrator, the probes and the Gemini key stay on the local machine.
Access: llama-server --api-key from the Modal secret "viega-llama" (LLAMA_API_KEY, a random token, not a provider key).

  modal deploy scripts/modal_llama.py        # URL: https://<workspace>--viega-llama-serve0.modal.run (and serve1)
  modal app stop viega-llama                 # stop paying
Env (deploy time): VIEGA_GPU (default L4). Two endpoints serve0/serve1 = two GPUs, like the two T4 of Kaggle.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

LLAMA_TAG = "b11053"
HF_REPO = "Qwen/Qwen3-VL-8B-Thinking-GGUF"
MODEL_FILE, MMPROJ_FILE = "Qwen3VL-8B-Thinking-Q4_K_M.gguf", "mmproj-Qwen3VL-8B-Thinking-F16.gguf"
LAYERS = "6,12,16,20,24,28,32"   # HF hidden_states indices stored by extract_states.py, minus 36 (final norm side)
PARALLEL, CTX_PER_SLOT, KV, N_PREDICT = 2, 18432, "f16", 16384
GPU = os.environ.get("VIEGA_GPU", "L4")
PATCH = Path(__file__).resolve().parent.parent / "patches" / "llama-b11053-viega-hidden.patch"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "cmake", "build-essential", "libcurl4-openssl-dev", "libgomp1")
    .pip_install("huggingface_hub[hf_transfer]==0.36.0")
    .add_local_file(PATCH, "/opt/viega.patch", copy=True)
    .run_commands(
        f"git clone --depth 1 --branch {LLAMA_TAG} https://github.com/ggml-org/llama.cpp /opt/llama.cpp",
        "cd /opt/llama.cpp && git apply /opt/viega.patch",
        # sm_86 A10, sm_89 L4/L40S (fewer archs = faster build); libcuda.so.1 comes from the host driver at run time
        "cd /opt/llama.cpp && cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF "
        "-DCMAKE_CUDA_ARCHITECTURES='86;89' -DCMAKE_BUILD_TYPE=Release "
        "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined "
        "&& cmake --build build -j 16 --target llama-server",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)
models = modal.Volume.from_name("viega-models", create_if_missing=True)
app = modal.App("viega-llama", image=image)


@app.function(volumes={"/models": models}, timeout=3600)
def download() -> list:
    from huggingface_hub import hf_hub_download
    out = [hf_hub_download(HF_REPO, f, local_dir="/models") for f in (MODEL_FILE, MMPROJ_FILE)]
    models.commit()
    return [(p, os.path.getsize(p)) for p in out]


def _start() -> None:
    cmd = ["/opt/llama.cpp/build/bin/llama-server", "-m", f"/models/{MODEL_FILE}", "--mmproj", f"/models/{MMPROJ_FILE}",
           "-ngl", "99", "-fa", "on", "--ctx-size", str(PARALLEL * CTX_PER_SLOT), "--parallel", str(PARALLEL),
           "-ctk", KV, "-ctv", KV, "--host", "0.0.0.0", "--port", "8080", "-n", str(N_PREDICT), "--seed", "3407",
           "--temp", "0", "--api-key", os.environ["LLAMA_API_KEY"]]
    env = dict(os.environ, VIEGA_CAPTURE_LAYERS=LAYERS)
    subprocess.Popen(cmd, env=env)


SERVE = dict(gpu=GPU, volumes={"/models": models}, secrets=[modal.Secret.from_name("viega-llama")], max_containers=1,
             scaledown_window=300, timeout=24 * 3600)


@app.function(**SERVE)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=8080, startup_timeout=900)
def serve0():
    _start()


@app.function(**SERVE)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=8080, startup_timeout=900)
def serve1():
    _start()
