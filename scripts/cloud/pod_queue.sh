#!/usr/bin/env bash
# Job queue for the rented machine, in priority order. Resume-safe: re-running skips finished items.
# Run inside tmux:  tmux new -d -s q 'bash /workspace/vmmu/scripts/cloud/pod_queue.sh'
# Progress: /workspace/queue.log (one line per job) + results/thesis/progress.json.
W=/workspace; cd $W/vmmu; source $W/servers.env
JOBS=(
  # G1 - finish H (dev set for the ViEGA policy)
  "run-intervention --exp E2 --set H --name I5 --model thinking --tool-model thinking --correct-only"
  "run-intervention --exp E2 --set H --name I7 --model thinking --budget-exhausted-only --ref-run E1/thinking/C0"
  # G3 - held-out test set T (natural outcome mix; never used to write rules)
  "run-condition --exp E3 --set T --condition C0 --model thinking"
  "run-intervention --exp E3 --set T --name I5 --model thinking --tool-model thinking"
  "run-intervention --exp E3 --set T --name I7 --model thinking --budget-exhausted-only --ref-run E3/thinking/C0"
  # G4 - MMMU-Pro vision (generalisation beyond VMMU)
  "run-condition --exp E4 --set M --condition C0 --model thinking"
  "run-intervention --exp E4 --set M --name I5 --model thinking --tool-model thinking"
  "run-intervention --exp E4 --set M --name I7 --model thinking --budget-exhausted-only --ref-run E4/thinking/C0"
  # G2 - same-hardware reference / rerun stability on H; then leftovers
  "run-condition --exp E1R --set H --condition C0 --model thinking"
  "run-intervention --exp E2 --set H --name I2 --model thinking --failures-only"
)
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
  python3 -m src.thesis.cli $j >> $W/cli.log 2>&1
  kill $WD 2>/dev/null
  grep -q GPU_FAULT $W/queue.log && exit 1
  echo "$(date -u +%FT%TZ) END rc=$? $j" >> $W/queue.log
done
echo "$(date -u +%FT%TZ) QUEUE_DONE" >> $W/queue.log
