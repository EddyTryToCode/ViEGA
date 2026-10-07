#!/usr/bin/env bash
# Phase 2 (07/10): ViEGA on the full benchmark + more actions for the router + deeper diagnosis. Priority order.
W=/workspace; cd $W/vmmu; source $W/servers.env
JOBS=(
  # B. ViEGA on all of VMMU: the V0 policy acts only on budget-exhausted items, so these are the only new runs needed.
  #    X = 550 budget-exhausted items outside H (dev) and T (test). C0 rerun = paired control ("is it I5 or just a retry?").
  "run-intervention --exp E5 --set X --name I5 --model thinking --tool-model thinking"
  "run-condition --exp E5 --set X --condition C0 --model thinking"
  # V3 tier-1 (07/10, moved up): Qwen reasons over Gemini Flash-Lite descriptions, no image — dev H then held-out T.
  "run-condition --exp E1 --set H --condition C3 --source auto --model thinking"
  "run-condition --exp E3 --set T --condition C3 --source auto --model thinking"
  # P4. Counterfactual ladder on F (200 failures, auto variants): diagnosed failures 65 -> 265.
  "run-condition --exp E1F --set F --condition C0 --model thinking"
  "run-condition --exp E1F --set F --condition C1 --source auto --model thinking"
  "run-condition --exp E1F --set F --condition C3 --source auto --model thinking"
  "run-condition --exp E1F --set F --condition C2 --source auto --model thinking"
  "run-condition --exp E1F --set F --condition C4 --source auto --model thinking"
  # P3. Auto variants on H: fidelity vs human variants (can the ladder scale without human descriptions?).
  "run-condition --exp E1 --set H --condition C1 --source auto --model thinking"
  "run-condition --exp E1 --set H --condition C2 --source auto --model thinking"
  "run-condition --exp E1 --set H --condition C4 --source auto --model thinking"
  # G-2 (I3/I4) cancelled on 07/10 to save budget (V0-self null at scale; see docs/viega_policy_v1.md).
)
source $W/vmmu/scripts/cloud/queue_lib.sh
