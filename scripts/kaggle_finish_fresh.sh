#!/usr/bin/env bash
# 25/10 (docs/fresh_prereg.md): pull vmmu-fresh-a when done; at 00:00 (+07) 26/10 push vmmu-fresh-vn; pull it; then score ONCE.
REPO=$(cd "$(dirname "$0")/.." && pwd); cd $REPO; PY=/home/host/miniconda3/envs/vmmu-thesis/bin/python; K=/home/host/miniconda3/envs/vmmu-thesis/bin/kaggle
fin() { $K kernels status hongminhquyn/$1 2>&1 | grep -qE 'KernelWorkerStatus\.(COMPLETE|ERROR|CANCEL)'; }
pull() {
  d=$REPO/results/thesis/kaggle_out/$1_s1; mkdir -p $d
  for i in $(seq 1 20); do $K kernels output hongminhquyn/$1 -p $d > $d/download.log 2>&1 && break; sleep 120; done
  [ -d $d/thesis_runs ] || { [ -f $d/thesis_runs.zip ] && (cd $d && unzip -oq thesis_runs.zip); }
  [ -d $d/thesis_runs ] && $PY scripts/merge_runs.py $d/thesis_runs 2>&1 | tail -2
  echo "$(date -u +%FT%TZ) pulled $1: $(wc -l < results/thesis/runs/E11/thinking/SC1/predictions.jsonl) E11 records"
}
until fin vmmu-fresh-a; do sleep 300; done; pull vmmu-fresh-a
start=$(date -d '2026-10-26 00:00 +0700' +%s); while [ $(date +%s) -lt $start ]; do sleep 60; done
for i in $(seq 1 12); do $K kernels push -p kaggle_kernel_fresh/vmmu-fresh-vn 2>&1 | tail -1 | tee -a /dev/stderr | grep -q successfully && break; sleep 300; done
echo "$(date -u +%FT%TZ) pushed vmmu-fresh-vn"; sleep 120
until fin vmmu-fresh-vn; do echo "$(date -u +%FT%TZ) $($K kernels status hongminhquyn/vmmu-fresh-vn 2>&1)"; sleep 300; done; pull vmmu-fresh-vn
nv=$(grep -vc "MMMUPro_" results/thesis/runs/E11/thinking/SC1/predictions.jsonl); nm=$(grep -c "MMMUPro_" results/thesis/runs/E11/thinking/SC1/predictions.jsonl)
echo "MMMU-Pro $nm, VMMU $nv"; [ $nv -ge 100 ] && [ $nm -ge 800 ] || { echo "NOT SCORING: too few records, check kernels"; exit 1; }
$PY scripts/analyze_fresh.py > results/thesis/kaggle_out/analyze_fresh_run1.log 2>&1; echo "$(date -u +%FT%TZ) scored (exit $?)"
echo DONE
