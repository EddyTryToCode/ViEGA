#!/usr/bin/env bash
# Local chain (10/10): when a Kaggle kernel finishes, pull its output, merge, and immediately push the next job:
#   4B not complete -> next 4B session; 4B complete -> score 4B once, then self-consistency sessions until quota is used.
# Survives network drops (status/download errors are retried, never read as "finished"). Restartable:
#   S4B=<4B session now running>  SKIP_4B=1 (4B already complete)  USED_H=<quota hours already used>  T_RUN=<epoch the running kernel started>
# Log: scripts/kaggle_chain.log. Stop by killing this script.
REPO=$(cd "$(dirname "$0")/.." && pwd); cd $REPO; PY=/home/host/miniconda3/envs/vmmu-thesis/bin/python; K=/home/host/miniconda3/envs/vmmu-thesis/bin/kaggle
LOG=$REPO/scripts/kaggle_chain.log; PD=results/thesis/viega/probe
QUOTA_H=${QUOTA_H:-30}; USED_H=${USED_H:-0}; T_RUN=${T_RUN:-$(date +%s)}; MAX_SC_SESSIONS=${MAX_SC_SESSIONS:-3}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $LOG; }
wait_done() {  # <slug>; only the real kernel states end the wait, anything else (network errors) is retried
  while true; do
    s=$($K kernels status hongminhquyn/$1 2>&1)
    if echo "$s" | grep -qE 'KernelWorkerStatus\.(COMPLETE|ERROR|CANCEL)'; then
      USED_H=$(awk -v u=$USED_H -v t=$T_RUN -v n=$(date +%s) 'BEGIN{printf "%.2f", u + (n - t) / 3600}')
      say "$1: $s | quota used ~${USED_H} h"; return
    fi
    echo "$s" | grep -q KernelWorkerStatus || say "status check failed (retrying): $(echo $s | head -c 150)"
    sleep 300
  done
}
pull() {  # <slug> <session>; retried until the download succeeds
  d=$REPO/results/thesis/kaggle_out/$1_s$2; mkdir -p $d
  for i in $(seq 1 20); do
    $K kernels output hongminhquyn/$1 -p $d > $d/download.log 2>&1 && [ -n "$(ls $d | grep -v download.log)" ] && break
    say "download failed (try $i): $(tail -c 150 $d/download.log)"; sleep 120
  done
  [ -d $d/thesis_runs ] && $PY scripts/merge_runs.py $d/thesis_runs 2>&1 | tail -1 | tee -a $LOG
  [ -f $d/lp_4b.json ] && cp $d/lp_4b.json $PD/lp_4b.json
  [ -d $d/states_4b ] && mkdir -p $PD/states_4b && cp -r $d/states_4b/. $PD/states_4b/
  say "pulled $1 s$2: $(ls $d | tr '\n' ' ')"
}
push() {  # <kernel dir>; retried on network errors
  for i in $(seq 1 20); do
    out=$(cd $1 && $K kernels push -p . 2>&1); say "push $1: $(echo "$out" | tail -1)"
    echo "$out" | grep -qi "successfully" && { T_RUN=$(date +%s); return 0; }
    sleep 120
  done
  return 1
}
hours_left() { awk -v q=$QUOTA_H -v u=$USED_H 'BEGIN{h = q - u - 0.7; if (h > 11.3) h = 11.3; printf "%.2f", h}'; }
count() { [ -f "$1" ] && grep -c . "$1" || echo 0; }

if [ -z "$SKIP_4B" ]; then
  s=${S4B:-1}
  wait_done vmmu-second-model-4b; pull vmmu-second-model-4b $s
  while true; do
    n_gen=$(count results/thesis/runs/E8/thinking4b/C0/predictions.jsonl)
    n_lp=$($PY -c "import json; print(len(json.load(open('$PD/lp_4b.json'))))" 2>/dev/null || echo 0)
    n_st=$(find $PD/states_4b -name '*.npz' 2>/dev/null | wc -l)
    say "4B status: answers $n_gen/800, p_after $n_lp, states $n_st"
    if [ "$n_gen" -ge 800 ] && [ "$n_lp" -ge 790 ] && [ "$n_st" -ge 790 ]; then break; fi
    s=$((s + 1)); h=$(hours_left)
    [ $s -gt 4 ] && { say "4B still incomplete after 4 sessions - stop"; exit 1; }
    awk -v h=$h 'BEGIN{exit !(h < 3)}' && { say "only ${h} h quota left - stop"; exit 1; }
    $PY scripts/make_kaggle_4b_notebook.py --session $s --hours $h >> $LOG 2>&1
    push kaggle_kernel_4b || exit 1
    sleep 120; wait_done vmmu-second-model-4b; pull vmmu-second-model-4b $s
  done
  say "4B complete -> pre-registered scoring (once), then self-consistency"
  $PY scripts/analyze_second_model.py > scripts/second_model_scoring.log 2>&1; say "analyze_second_model exit $?"
fi
for t in $(seq 1 $MAX_SC_SESSIONS); do
  h=$(hours_left)
  awk -v h=$h 'BEGIN{exit !(h < 1.5)}' && { say "only ${h} h quota left - no more SC sessions"; break; }
  $PY scripts/make_kaggle_sc_notebook.py --session $t --hours $h >> $LOG 2>&1
  push kaggle_kernel_sc || break
  sleep 120; wait_done vmmu-self-consistency; pull vmmu-self-consistency $t
done
say "CHAIN_DONE (run scripts/analyze_sc.py once to score self-consistency)"
