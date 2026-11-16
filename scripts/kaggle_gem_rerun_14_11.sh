#!/usr/bin/env bash
# Wait for a free Kaggle GPU slot (the 4B states kernel), push the Gemma rerun, then chain it to its states (docs/plan_khac_ho_14_11_lech.md).
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"; K=/home/host/miniconda3/envs/vmmu-thesis/bin/kaggle; LOG=results/thesis/viega/chain_mm_14_11.log
until st=$($K kernels status hongminhquyn/vmmu-mms14-m4r 2>&1); echo "$st" | grep -qE 'KernelWorkerStatus\.(COMPLETE|ERROR|CANCEL)'; do sleep 120; done
sleep 60; $K kernels push -p kaggle_kernel_mmgem 2>&1 | tail -1 | tee -a $LOG
sleep 120; bash scripts/kaggle_chain_mm_14_11.sh vmmu-mm-gem gem
