#!/usr/bin/env bash
# Wait for a 4B session (arg: session number), pull ALL output pages, copy into the probe dir.
REPO=$(cd "$(dirname "$0")/.." && pwd); cd $REPO; PY=/home/host/miniconda3/envs/vmmu-thesis/bin/python; K=/home/host/miniconda3/envs/vmmu-thesis/bin/kaggle
LOG=$REPO/scripts/kaggle_chain.log; PD=results/thesis/viega/probe; say() { echo "$(date -u +%FT%TZ) [4b-s$1] $*" | tee -a $LOG; }
sleep 300
until st=$($K kernels status hongminhquyn/vmmu-second-model-4b 2>&1); echo "$st" | grep -qE 'KernelWorkerStatus\.(COMPLETE|ERROR|CANCEL)'; do sleep 300; done
say "$st"; d=$REPO/results/thesis/kaggle_out/vmmu-second-model-4b_s$1; mkdir -p $d
for i in $(seq 1 20); do $PY scripts/kaggle_output_all.py hongminhquyn/vmmu-second-model-4b $d > $d/download.log 2>&1 && break; sleep 120; done
[ -d $d/thesis_runs ] && $PY scripts/merge_runs.py $d/thesis_runs 2>&1 | tail -1 | tee -a $LOG
[ -f $d/lp_4b.json ] && cp $d/lp_4b.json $PD/lp_4b.json
[ -d $d/states_4b ] && mkdir -p $PD/states_4b && cp -r $d/states_4b/. $PD/states_4b/
say "pulled: $(ls $d | tr '\n' ' ') | p_after $($PY -c "import json; print(len(json.load(open('$PD/lp_4b.json'))))") | states $(find $PD/states_4b -name '*.npz' 2>/dev/null | wc -l)"
