#!/usr/bin/env bash
# Runs ON the rented GPU machine (Vast.ai, image nvidia/cuda:12.4.1-devel-ubuntu22.04). Idempotent.
# Builds llama.cpp at the baseline tag (b11053) for the detected GPU arch, installs the Python deps of the
# runner, downloads Qwen3-VL-8B-Thinking Q4_K_M + mmproj F16 (same files as the baseline / Kaggle runs).
set -euo pipefail
W=/workspace; LLAMA_TAG=b11053; HF_REPO=Qwen/Qwen3-VL-8B-Thinking-GGUF
mkdir -p $W/models
export DEBIAN_FRONTEND=noninteractive
command -v cmake >/dev/null && command -v git >/dev/null && command -v pip3 >/dev/null || {
  apt-get update -qq && apt-get install -y -qq git cmake build-essential python3-pip python3-venv rsync tmux curl >/dev/null; }
pip3 install -q pyarrow pandas numpy pillow httpx pyyaml tqdm scipy huggingface_hub hf_transfer
if [ ! -x $W/llama.cpp/build/bin/llama-server ]; then
  ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
  [ -d $W/llama.cpp ] || git clone -q --depth 1 --branch $LLAMA_TAG https://github.com/ggml-org/llama.cpp $W/llama.cpp
  cd $W/llama.cpp
  cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$ARCH -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > $W/cmake.log 2>&1
  cmake --build build -j "$(nproc)" --target llama-server >> $W/cmake.log 2>&1
fi
$W/llama.cpp/build/bin/llama-server --version 2>&1 | tail -2
cd $W/models
HF_HUB_ENABLE_HF_TRANSFER=1 python3 - <<PY
from huggingface_hub import hf_hub_download
for f in ("Qwen3VL-8B-Thinking-Q4_K_M.gguf", "mmproj-Qwen3VL-8B-Thinking-F16.gguf"):
    print(hf_hub_download("$HF_REPO", f, local_dir="$W/models"))
PY
nvidia-smi --query-gpu=index,name,memory.total --format=csv
echo SETUP_OK
