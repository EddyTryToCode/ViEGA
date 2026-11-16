#!/usr/bin/env bash
# docs/plan_khac_ho_14_11.md: wait for a generation kernel, merge its traces, then read the states of the models that passed the
# generation gate (one Kaggle states kernel), and pull the states into results/thesis/viega/probe/states_mm14/.
# bash scripts/kaggle_chain_mm_14_11.sh vmmu-mm-glm glm      |   bash scripts/kaggle_chain_mm_14_11.sh vmmu-mm-gem4b gem m4r
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"
PY=/home/host/miniconda3/envs/vmmu-thesis/bin/python; K=/home/host/miniconda3/envs/vmmu-thesis/bin/kaggle
GEN=$1; shift; TAGS="$*"; LOG=results/thesis/viega/chain_mm_14_11.log; OUT=results/thesis/kaggle_out
say() { echo "$(date -u +%FT%TZ) [$GEN] $*" | tee -a "$LOG"; }
wait_kernel() { until st=$($K kernels status hongminhquyn/$1 2>&1); echo "$st" | grep -qE 'KernelWorkerStatus\.(COMPLETE|ERROR|CANCEL)'; do sleep 300; done; say "$1: $st"; }
pull() { mkdir -p "$OUT/$1"; for i in $(seq 1 20); do $PY scripts/kaggle_output_all.py hongminhquyn/$1 "$OUT/$1" > "$OUT/$1/download.log" 2>&1 && break; sleep 120; done; }

wait_kernel "$GEN"; pull "$GEN"
[ -d "$OUT/$GEN/thesis_runs" ] && $PY scripts/merge_runs.py "$OUT/$GEN/thesis_runs" 2>&1 | tail -2 | tee -a "$LOG"
for g in "$OUT/$GEN"/gate_*.json; do [ -f "$g" ] && say "gen gate $(basename $g): $(cat $g)"; done
for r in E23/glm46v/SC1 E24/gemma4/SC1 E25/ministral/SC1 E20/thinking4b/SC1; do f=results/thesis/runs/$r/predictions.jsonl; [ -f $f ] && say "$r: $(wc -l < $f) traces"; done

ok=""
for t in $TAGS; do
  case $t in
    glm) gf="$OUT/$GEN/gate_E23_glm46v_SC1.json" ;;
    gem) gf="$OUT/$GEN/gate_E24_gemma4_SC1.json" ;;
    m4r) gf="$OUT/$GEN/gate_E20_thinking4b_SC1.json" ;;
    mis) gf="$OUT/$GEN/gate_E25_ministral_SC1.json" ;;
  esac
  if [ -f "$gf" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open('$gf'))['ok'] else 1)"; then ok="$ok $t"; else say "$t: generation gate failed or missing, no states"; fi
done
ok=$(echo $ok); [ -z "$ok" ] && { say "nothing to read"; exit 0; }
slug="vmmu-mms14-$(echo $ok | tr ' ' '-')"; bdir="kaggle_bundle_mms14_$(echo $ok | tr ' ' '_')"; kdir="kaggle_kernel_mms14_$(echo $ok | tr ' ' '_')"
$PY scripts/make_kaggle_states_mm_14_11.py $ok 2>&1 | tail -4 | tee -a "$LOG"
$K datasets create -p "$bdir" --dir-mode zip 2>&1 | tail -1 | tee -a "$LOG"
until $K datasets status hongminhquyn/$slug-bundle 2>&1 | grep -qi ready; do sleep 30; done
$K kernels push -p "$kdir" 2>&1 | tail -1 | tee -a "$LOG"
sleep 600; wait_kernel "$slug"; pull "$slug"
for t in $ok; do
  [ -f "$OUT/$slug/gate_$t.json" ] && say "states gate $t: $(cat $OUT/$slug/gate_$t.json)"
  z="$OUT/$slug/states_$t.zip"; [ -f "$z" ] && { mkdir -p results/thesis/viega/probe/states_mm14; (cd results/thesis/viega/probe/states_mm14 && unzip -oq "$REPO/$z"); }
  say "states $t: $(find results/thesis/viega/probe/states_mm14/states_$t -name '*.npz' 2>/dev/null | wc -l) files"
done
say "done"
