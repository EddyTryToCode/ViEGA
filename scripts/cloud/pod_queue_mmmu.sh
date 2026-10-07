#!/usr/bin/env bash
# One-shot MMMU-Pro full run (docs/mmmu_pro_prereg.md) + confirmatory V3 test (I5 on budget-exhausted MF items),
# then the remaining F diagnosis (C2/C4-auto cancelled on 07/10 to fund the V3 test).
W=/workspace; cd $W/vmmu; source $W/servers.env
JOBS=(
  "run-condition --exp E4 --set MF --condition C0 --model thinking"
  "run-intervention --exp E4 --set MF --name I5 --model thinking --tool-model thinking --budget-exhausted-only --ref-run E4/thinking/C0"
  "run-condition --exp E1F --set F --condition C0 --model thinking"
  "run-condition --exp E1F --set F --condition C1 --source auto --model thinking"
  "run-condition --exp E1F --set F --condition C3 --source auto --model thinking"
)
source $W/vmmu/scripts/cloud/queue_lib.sh
