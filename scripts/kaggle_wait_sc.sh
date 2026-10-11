#!/usr/bin/env bash
# One-off (10/10): SC session 1 was pushed while 4B session 2 runs; wait for it and pull its output (network-error tolerant).
REPO=$(cd "$(dirname "$0")/.." && pwd); cd $REPO; PY=/home/host/miniconda3/envs/vmmu-thesis/bin/python; K=/home/host/miniconda3/envs/vmmu-thesis/bin/kaggle
LOG=$REPO/scripts/kaggle_chain.log; say() { echo "$(date -u +%FT%TZ) [sc] $*" | tee -a $LOG; }
until st=$($K kernels status hongminhquyn/vmmu-self-consistency 2>&1); echo "$st" | grep -qE 'KernelWorkerStatus\.(COMPLETE|ERROR|CANCEL)'; do sleep 300; done
say "$st"; d=$REPO/results/thesis/kaggle_out/vmmu-self-consistency_s1; mkdir -p $d
for i in $(seq 1 20); do $K kernels output hongminhquyn/vmmu-self-consistency -p $d > $d/download.log 2>&1 && break; sleep 120; done
[ -d $d/thesis_runs ] && $PY scripts/merge_runs.py $d/thesis_runs 2>&1 | tail -1 | tee -a $LOG
say "pulled SC s1: $(ls $d | tr '\n' ' ')"
