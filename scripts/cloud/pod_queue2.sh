#!/usr/bin/env bash
# Phase 2 (07/10): ViEGA on the full benchmark + more actions for the router + deeper diagnosis. Priority order.
W=/workspace; cd $W/vmmu; source $W/servers.env
JOBS=(
  # B. ViEGA on all of VMMU: the V0 policy acts only on budget-exhausted items, so these are the only new runs needed.
  #    X = 550 budget-exhausted items outside H (dev) and T (test). C0 rerun = paired control ("is it I5 or just a retry?").
  "run-intervention --exp E5 --set X --name I5 --model thinking --tool-model thinking"
  "run-condition --exp E5 --set X --condition C0 --model thinking"
  # P4. Counterfactual ladder on F (200 failures, auto variants): diagnosed failures 65 -> 265.
  "run-condition --exp E1F --set F --condition C0 --model thinking"
  "run-condition --exp E1F --set F --condition C1 --source auto --model thinking"
  "run-condition --exp E1F --set F --condition C3 --source auto --model thinking"
  "run-condition --exp E1F --set F --condition C2 --source auto --model thinking"
  "run-condition --exp E1F --set F --condition C4 --source auto --model thinking"
  # P3. Auto variants on H: fidelity vs human variants (can the ladder scale without human descriptions?).
  "run-condition --exp E1 --set H --condition C3 --source auto --model thinking"
  "run-condition --exp E1 --set H --condition C1 --source auto --model thinking"
  "run-condition --exp E1 --set H --condition C2 --source auto --model thinking"
  "run-condition --exp E1 --set H --condition C4 --source auto --model thinking"
  # G-2 moved last on 07/10 (V0-self was null at scale; these are lower priority and can be cancelled).
  # Router actions I3 (self-OCR, reuses cached OCR) and I4 (self-zoom, ViCrop-style) on dev H and test T.
  "run-intervention --exp E2 --set H --name I3 --model thinking --tool-model thinking"
  "run-intervention --exp E2 --set H --name I4 --model thinking --tool-model thinking"
  "run-intervention --exp E3 --set T --name I3 --model thinking --tool-model thinking"
  "run-intervention --exp E3 --set T --name I4 --model thinking --tool-model thinking"
)
source $W/vmmu/scripts/cloud/queue_lib.sh
