#!/usr/bin/env bash
# Start one llama-server per GPU (ports 8080, 8081, ...). Same sampling/KV settings as the Kaggle runs
# (f16 KV, 2 slots, seed 3407, temp 0). Context sized so I7 (24k thinking budget, max_tokens 28672) fits,
# so one server config serves every job of this machine.
set -euo pipefail
W=/workspace; PARALLEL=${PARALLEL:-2}; CTX_PER_SLOT=${CTX_PER_SLOT:-31744}; NPRED=${NPRED:-28672}
pkill -f llama-server || true; sleep 2
N=$(nvidia-smi -L | wc -l); URLS=""
for g in $(seq 0 $((N-1))); do
  port=$((8080+g))
  CUDA_VISIBLE_DEVICES=$g nohup $W/llama.cpp/build/bin/llama-server -m $W/models/Qwen3VL-8B-Thinking-Q4_K_M.gguf \
    --mmproj $W/models/mmproj-Qwen3VL-8B-Thinking-F16.gguf -ngl 99 -fa on --ctx-size $((PARALLEL*CTX_PER_SLOT)) \
    --parallel $PARALLEL -ctk f16 -ctv f16 --host 127.0.0.1 --port $port -n $NPRED --seed 3407 --temp 0 \
    > $W/server_$port.log 2>&1 &
  URLS="$URLS${URLS:+,}http://127.0.0.1:$port"
done
for g in $(seq 0 $((N-1))); do
  port=$((8080+g))
  for i in $(seq 1 300); do curl -sf http://127.0.0.1:$port/health >/dev/null && break; sleep 2; done
  curl -sf http://127.0.0.1:$port/health >/dev/null || { tail -40 $W/server_$port.log; exit 1; }
  echo "server $port ready"
done
echo "export LLAMA_THINKING_URL=$URLS" > $W/servers.env
echo "export THESIS_SERVER_TAG=vast-$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr -d ' ' | tr 'A-Z' 'a-z')x$N-f16-p$PARALLEL-b11053" >> $W/servers.env
cd $W/vmmu && python3 - <<PY
import yaml
cfg = yaml.safe_load(open('configs/thesis_models.yaml'))
cfg['backends']['llama_thinking']['max_concurrency'] = $PARALLEL
yaml.safe_dump(cfg, open('configs/thesis_models.yaml', 'w'), sort_keys=False, allow_unicode=True)
PY
cat $W/servers.env; nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
