#!/usr/bin/env bash
# Recovery for scripts/kaggle_finish_fresh.sh (if this session died): wait for vmmu-fresh-vn (NO re-push), pull, merge, score once.
REPO=$(cd "$(dirname "$0")/.." && pwd); cd $REPO; PY=/home/host/miniconda3/envs/vmmu-thesis/bin/python; K=/home/host/miniconda3/envs/vmmu-thesis/bin/kaggle
[ -f results/thesis/tables/viega/fresh.md ] && { echo "already scored: results/thesis/tables/viega/fresh.md"; exit 0; }
until $K kernels status hongminhquyn/vmmu-fresh-vn 2>&1 | grep -qE 'KernelWorkerStatus\.(COMPLETE|ERROR|CANCEL)'; do sleep 300; done
d=results/thesis/kaggle_out/vmmu-fresh-vn_s1; mkdir -p $d
for i in $(seq 1 20); do $K kernels output hongminhquyn/vmmu-fresh-vn -p $d > $d/download.log 2>&1 && break; sleep 120; done
[ -d $d/thesis_runs ] || (cd $d && unzip -oq thesis_runs.zip); $PY scripts/merge_runs.py $d/thesis_runs 2>&1 | tail -1
P=results/thesis/runs/E11/thinking/SC1/predictions.jsonl; nv=$(grep -vc MMMUPro_ $P); nm=$(grep -c MMMUPro_ $P); echo "MMMU-Pro $nm, VMMU $nv"
[ $nv -ge 100 ] && [ $nm -ge 800 ] || { echo "NOT SCORING: too few records"; exit 1; }
$PY scripts/analyze_fresh.py 2>&1 | tee results/thesis/kaggle_out/analyze_fresh_run1.log | tail -40
