#!/usr/bin/env bash
# Local chain (10/10): when a Kaggle kernel finishes, pull its output, merge, and immediately push the next job:
#   4B not complete -> next 4B session; 4B complete -> self-consistency (sessions repeat until all LM chunks or stopped).
# Log: scripts/kaggle_chain.log. Stop by killing this script.
REPO=$(cd "$(dirname "$0")/.." && pwd); cd $REPO; PY=/home/host/miniconda3/envs/vmmu-thesis/bin/python; K=/home/host/miniconda3/envs/vmmu-thesis/bin/kaggle
LOG=$REPO/scripts/kaggle_chain.log; PD=results/thesis/viega/probe; MAX_SC_SESSIONS=${MAX_SC_SESSIONS:-1}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $LOG; }
wait_done() {  # <slug>
  while true; do
    s=$($K kernels status hongminhquyn/$1 2>&1)
    echo "$s" | grep -qiE "complete|error|cancel" && { say "$1: $s"; return; }
    sleep 600
  done
}
pull() {  # <slug> <session>
  d=$REPO/results/thesis/kaggle_out/$1_s$2; mkdir -p $d
  $K kernels output hongminhquyn/$1 -p $d > $d/download.log 2>&1
  [ -d $d/thesis_runs ] && $PY scripts/merge_runs.py $d/thesis_runs 2>&1 | tail -1 | tee -a $LOG
  [ -f $d/lp_4b.json ] && cp $d/lp_4b.json $PD/lp_4b.json
  [ -d $d/states_4b ] && mkdir -p $PD/states_4b && cp -r $d/states_4b/. $PD/states_4b/
  say "pulled $1 s$2: $(ls $d | tr '\n' ' ')"
}
count() { [ -f "$1" ] && grep -c . "$1" || echo 0; }

s=1
wait_done vmmu-second-model-4b; pull vmmu-second-model-4b $s
while true; do
  n_gen=$(count results/thesis/runs/E8/thinking4b/C0/predictions.jsonl)
  n_lp=$($PY -c "import json; print(len(json.load(open('$PD/lp_4b.json'))))" 2>/dev/null || echo 0)
  n_st=$(find $PD/states_4b -name '*.npz' 2>/dev/null | wc -l)
  say "4B status: answers $n_gen/800, p_after $n_lp, states $n_st"
  if [ "$n_gen" -ge 800 ] && [ "$n_lp" -ge 790 ] && [ "$n_st" -ge 790 ]; then break; fi
  s=$((s + 1)); [ $s -gt 4 ] && { say "4B still incomplete after 4 sessions - stop"; exit 1; }
  $PY scripts/make_kaggle_4b_notebook.py --session $s >> $LOG 2>&1
  (cd kaggle_kernel_4b && $K kernels push -p . 2>&1 | tail -1 | tee -a $LOG)
  sleep 120; wait_done vmmu-second-model-4b; pull vmmu-second-model-4b $s
done
say "4B complete -> self-consistency"
for t in $(seq 1 $MAX_SC_SESSIONS); do
  $PY scripts/make_kaggle_sc_notebook.py --session $t >> $LOG 2>&1
  (cd kaggle_kernel_sc && $K kernels push -p . 2>&1 | tail -1 | tee -a $LOG)
  sleep 120; wait_done vmmu-self-consistency; pull vmmu-self-consistency $t
done
say "CHAIN_DONE"
