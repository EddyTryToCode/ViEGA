#!/usr/bin/env bash
# Phase 3 (07/10): ViEGA V3 tier-1 "perception offloading" — Qwen reasons over a cheap model's (Gemini Flash-Lite)
# image description, no image (= C3 with auto variants). Dev H runs in phase 2 (G-4); this adds held-out T.
W=/workspace; cd $W/vmmu; source $W/servers.env
JOBS=(
  "run-condition --exp E3 --set T --condition C3 --source auto --model thinking"
)
source $W/vmmu/scripts/cloud/queue_lib.sh
