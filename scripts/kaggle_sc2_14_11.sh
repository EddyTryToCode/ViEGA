#!/usr/bin/env bash
# docs/plan_sc_14_11.md: push the SC2 completion only once the GLM states kernel runs (priority) and the Ministral states kernel is done.
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"; PY=/home/host/miniconda3/envs/vmmu-thesis/bin/python; K=/home/host/miniconda3/envs/vmmu-thesis/bin/kaggle
LOG=results/thesis/viega/chain_mm_14_11.log; OUT=results/thesis/kaggle_out; say() { echo "$(date -u +%FT%TZ) [sc2] $*" | tee -a $LOG; }
st() { $K kernels status hongminhquyn/$1 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*'; }
until [[ "$(st vmmu-mms14-mis)" =~ COMPLETE|ERROR|CANCEL ]] && [[ "$(st vmmu-mms14-glm)" =~ RUNNING|COMPLETE|ERROR|CANCEL ]]; do sleep 300; done
say "slots: mis states $(st vmmu-mms14-mis), glm states $(st vmmu-mms14-glm)"
$K kernels push -p kaggle_kernel_mmsc2 2>&1 | tail -1 | tee -a $LOG; sleep 600
until [[ "$(st vmmu-mm-sc2)" =~ COMPLETE|ERROR|CANCEL ]]; do sleep 300; done; say "vmmu-mm-sc2: $(st vmmu-mm-sc2)"
mkdir -p $OUT/vmmu-mm-sc2; for i in $(seq 1 20); do $PY scripts/kaggle_output_all.py hongminhquyn/vmmu-mm-sc2 $OUT/vmmu-mm-sc2 > $OUT/vmmu-mm-sc2/download.log 2>&1 && break; sleep 120; done
[ -d $OUT/vmmu-mm-sc2/thesis_runs ] && $PY scripts/merge_runs.py $OUT/vmmu-mm-sc2/thesis_runs 2>&1 | tail -1 | tee -a $LOG
for g in $OUT/vmmu-mm-sc2/gate_*.json; do [ -f "$g" ] && say "gate $(cat $g)"; done
say "SC2 new traces: $(wc -l < results/thesis/runs/E22/thinking/SC2/predictions.jsonl 2>/dev/null)"
