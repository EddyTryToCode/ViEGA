#!/usr/bin/env bash
# docs/plan_01_11.md, section 9. Experiment 1 was locked and scored earlier. Uploads the Kaggle bundle, pushes the E11 re-read and the fresh Vietnamese traces (docs/plan_01_11_phuluc.md).
set -u
cd "$(dirname "$0")/.."
source ~/miniconda3/etc/profile.d/conda.sh; conda activate vmmu-thesis
LOG=results/thesis/viega/launch_01_11.log
[ -f docs/plan_01_11.sha256 ] && [ -f results/thesis/tables/viega/prereg_01_11.md ] || { echo "experiment 1 not scored yet"; exit 1; }
kaggle datasets create -p kaggle_bundle_d --dir-mode zip 2>&1 | tail -2 | tee -a "$LOG"
kaggle datasets create -p kaggle_bundle_e12 --dir-mode zip 2>&1 | tail -2 | tee -a "$LOG"
until kaggle datasets status hongminhquyn/vmmu-d-bundle 2>&1 | grep -qi ready && kaggle datasets status hongminhquyn/vmmu-e12-bundle 2>&1 | grep -qi ready; do sleep 30; done
kaggle kernels push -p kaggle_kernel_d 2>&1 | tail -1 | tee -a "$LOG"
kaggle kernels push -p kaggle_kernel_e12 2>&1 | tail -1 | tee -a "$LOG"
kaggle kernels status hongminhquyn/vmmu-d-e11 2>&1 | tail -1 | tee -a "$LOG"
kaggle kernels status hongminhquyn/vmmu-e12 2>&1 | tail -1 | tee -a "$LOG"
