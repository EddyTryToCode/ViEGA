#!/usr/bin/env bash
# Self-consistency pilot (07/10): 5 sampled answers (temperature 0.6, top_p 0.95, seed 3407+k) on TR
# (top-30% V1-risk items of held-out T). Majority vote and sample agreement are computed offline.
W=/workspace; cd $W/vmmu; source $W/servers.env
JOBS=(
  "run-intervention --exp E6 --set TR --name SC1 --model thinking"
  "run-intervention --exp E6 --set TR --name SC2 --model thinking"
  "run-intervention --exp E6 --set TR --name SC3 --model thinking"
  "run-intervention --exp E6 --set TR --name SC4 --model thinking"
  "run-intervention --exp E6 --set TR --name SC5 --model thinking"
)
source $W/vmmu/scripts/cloud/queue_lib.sh
