#!/usr/bin/env bash
# Experience-memory pilot (07/10): Qwen + retrieved past escalations (I8) vs + random past escalations (I9) on TR
# (top-30% V1-risk items of held-out T). Runs in parallel with the main queue.
W=/workspace; cd $W/vmmu; source $W/servers.env
JOBS=(
  "run-intervention --exp E6 --set TR --name I8 --model thinking"
  "run-intervention --exp E6 --set TR --name I9 --model thinking"
)
source $W/vmmu/scripts/cloud/queue_lib.sh
