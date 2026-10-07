#!/usr/bin/env bash
# One-shot MMMU-Pro full run (07/10, pre-registered in docs/mmmu_pro_prereg.md), then the remaining F diagnosis.
# H auto-variant C1/C2/C4 jobs cancelled to keep the budget for this run.
W=/workspace; cd $W/vmmu; source $W/servers.env
JOBS=(
  "run-condition --exp E4 --set MF --condition C0 --model thinking"
  "run-condition --exp E1F --set F --condition C0 --model thinking"
  "run-condition --exp E1F --set F --condition C1 --source auto --model thinking"
  "run-condition --exp E1F --set F --condition C3 --source auto --model thinking"
  "run-condition --exp E1F --set F --condition C2 --source auto --model thinking"
  "run-condition --exp E1F --set F --condition C4 --source auto --model thinking"
)
source $W/vmmu/scripts/cloud/queue_lib.sh
