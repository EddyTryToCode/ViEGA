#!/usr/bin/env bash
# Shared queue runner (sourced after JOBS is defined): GPU/server watchdog + resume-safe job loop.
[ -n "${ONLY:-}" ] && JOBS=("$ONLY")
healthy() {  # every GPU visible and every llama-server answering
  nvidia-smi -L 2>&1 | grep -q -i error && return 1
  for u in ${LLAMA_THINKING_URL//,/ }; do curl -sf $u/health >/dev/null || return 1; done
}
watchdog() {  # kill the running job as soon as a GPU/server dies (otherwise every item just logs an error)
  while sleep 60; do healthy || { echo "$(date -u +%FT%TZ) GPU_FAULT" >> $W/queue.log; pkill -f "src.thesis.cli"; exit 1; }; done
}
for j in "${JOBS[@]}"; do
  healthy || { echo "$(date -u +%FT%TZ) GPU_FAULT - queue stopped before: $j" >> $W/queue.log; exit 1; }
  echo "$(date -u +%FT%TZ) START $j" >> $W/queue.log
  watchdog & WD=$!
  python3 -m src.thesis.cli $j >> $W/cli.log 2>&1; rc=$?
  kill $WD 2>/dev/null
  grep -q GPU_FAULT $W/queue.log && exit 1
  echo "$(date -u +%FT%TZ) END rc=$rc $j" >> $W/queue.log
done
echo "$(date -u +%FT%TZ) QUEUE_DONE" >> $W/queue.log
