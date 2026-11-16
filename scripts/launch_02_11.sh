#!/usr/bin/env bash
# docs/plan_02_11.md, section 10. Locks the plan, uploads the two bundles, pushes the two notebooks. Run only after confirming the Kaggle quota: at least 9 hours left for both, at least 6.2 for `g`.
# bash scripts/launch_02_11.sh both   or   bash scripts/launch_02_11.sh g
set -u
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate vmmu-thesis
MODE=${1:-}; [ "$MODE" = both ] || [ "$MODE" = g ] || { echo "usage: launch_02_11.sh both|g"; exit 1; }
LOCK=docs/plan_02_11.sha256; LOG=results/thesis/viega/launch_02_11.log
[ -f "$LOCK" ] || { sha256sum docs/plan_02_11.md > "$LOCK"; date -Iseconds >> "$LOCK"; }
head -1 "$LOCK" | sha256sum -c - || { echo "plan changed after locking; add a dated appendix instead"; exit 1; }
kaggle datasets create -p kaggle_bundle_g --dir-mode zip 2>&1 | tail -1 | tee -a "$LOG"
[ "$MODE" = both ] && kaggle datasets create -p kaggle_bundle_h --dir-mode zip 2>&1 | tail -1 | tee -a "$LOG"
until kaggle datasets status hongminhquyn/vmmu-g-bundle 2>&1 | grep -qi ready; do sleep 30; done
[ "$MODE" = both ] && until kaggle datasets status hongminhquyn/vmmu-h-bundle 2>&1 | grep -qi ready; do sleep 30; done
kaggle kernels push -p kaggle_kernel_g 2>&1 | tail -1 | tee -a "$LOG"
[ "$MODE" = both ] && kaggle kernels push -p kaggle_kernel_h 2>&1 | tail -1 | tee -a "$LOG"
sleep 60; kaggle kernels status hongminhquyn/vmmu-g-layers 2>&1 | tail -1 | tee -a "$LOG"
[ "$MODE" = both ] && kaggle kernels status hongminhquyn/vmmu-h-evidence 2>&1 | tail -1 | tee -a "$LOG"
date -Iseconds | tee -a "$LOG"
