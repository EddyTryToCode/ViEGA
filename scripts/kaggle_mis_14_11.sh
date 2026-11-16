#!/usr/bin/env bash
# Ministral replaces Gemma (docs/plan_khac_ho_14_11_lech.md): wait until the Gemma session is stopped (frees a GPU slot), push the
# Ministral generation kernel, then chain it to its states.
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"; K=/home/host/miniconda3/envs/vmmu-thesis/bin/kaggle; LOG=results/thesis/viega/chain_mm_14_11.log
until st=$($K kernels status hongminhquyn/vmmu-mm-gem 2>&1); echo "$st" | grep -qE 'KernelWorkerStatus\.(COMPLETE|ERROR|CANCEL)'; do sleep 60; done
echo "$(date -u +%FT%TZ) [mis] gemma session ended: $st" | tee -a $LOG
sleep 60; $K kernels push -p kaggle_kernel_mmmis 2>&1 | tail -1 | tee -a $LOG
sleep 120; bash scripts/kaggle_chain_mm_14_11.sh vmmu-mm-mis mis
