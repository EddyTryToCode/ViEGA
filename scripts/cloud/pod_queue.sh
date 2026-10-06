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
for j in "${JOBS[@]}"; do
  echo "$(date -u +%FT%TZ) START $j" >> $W/queue.log
  python3 -m src.thesis.cli $j >> $W/cli.log 2>&1
  echo "$(date -u +%FT%TZ) END rc=$? $j" >> $W/queue.log
done
echo "$(date -u +%FT%TZ) QUEUE_DONE" >> $W/queue.log
