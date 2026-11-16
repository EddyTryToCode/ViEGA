#!/usr/bin/env bash
# After the Gemma generation kernel ends, re-push the GLM states kernel (bundle with bare-letter answers) and pull its states.
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"; PY=/home/host/miniconda3/envs/vmmu-thesis/bin/python; K=/home/host/miniconda3/envs/vmmu-thesis/bin/kaggle
LOG=results/thesis/viega/chain_mm_14_11.log; OUT=results/thesis/kaggle_out; say() { echo "$(date -u +%FT%TZ) [glm-states] $*" | tee -a $LOG; }
# (no longer waits for Gemma: two sessions may run at once)
sleep 60; $K kernels push -p kaggle_kernel_mms14_glm 2>&1 | tail -1 | tee -a $LOG; sleep 600
until st=$($K kernels status hongminhquyn/vmmu-mms14-glm 2>&1); echo "$st" | grep -qE 'KernelWorkerStatus\.(COMPLETE|ERROR|CANCEL)'; do sleep 300; done; say "$st"
rm -rf $OUT/vmmu-mms14-glm; mkdir -p $OUT/vmmu-mms14-glm
for i in $(seq 1 20); do $PY scripts/kaggle_output_all.py hongminhquyn/vmmu-mms14-glm $OUT/vmmu-mms14-glm > $OUT/vmmu-mms14-glm/download.log 2>&1 && break; sleep 120; done
[ -f $OUT/vmmu-mms14-glm/gate_glm.json ] && say "states gate glm: $(cat $OUT/vmmu-mms14-glm/gate_glm.json)"
z=$OUT/vmmu-mms14-glm/states_glm.zip; [ -f $z ] && { mkdir -p results/thesis/viega/probe/states_mm14; (cd results/thesis/viega/probe/states_mm14 && unzip -oq "$REPO/$z"); }
say "states glm: $(find results/thesis/viega/probe/states_mm14/states_glm -name '*.npz' 2>/dev/null | wc -l) files"
