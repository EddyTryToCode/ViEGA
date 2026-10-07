#!/usr/bin/env bash
# Local overnight chain for the one-shot MMMU-Pro run (docs/mmmu_pro_prereg.md):
# wait for Qwen A0 on all MF items -> pull -> select Gemini set (frozen rule) -> Gemini (spend cap) -> analyze.
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd $REPO; PY=/home/host/miniconda3/envs/vmmu-thesis/bin/python
LOG=$REPO/scripts/cloud/mmmu_overnight.log; host=142.112.39.215; port=62774
echo "$(date -u +%FT%TZ) start" >> $LOG
while true; do
  n=$(ssh -p $port -o LogLevel=ERROR root@$host 'grep -c . /workspace/vmmu/results/thesis/runs/E4/thinking/C0/predictions.jsonl' 2>/dev/null)
  echo "$(date -u +%FT%TZ) qwen A0 on MMMU-Pro: ${n:-?}/1730" >> $LOG
  [ "${n:-0}" -ge 1730 ] && break
  sleep 600
done
bash scripts/cloud/vast_sync.sh pull $host $port >> $LOG 2>&1
$PY scripts/mmmu_pro.py select >> $LOG 2>&1 || { echo "select failed" >> $LOG; exit 1; }
GOOGLE_CAP_USD=8.5 $PY -m src.thesis.cli run-condition --exp E4 --set MG --condition C0 --model gemini_flash >> $LOG 2>&1
GOOGLE_CAP_USD=8.5 $PY -m src.thesis.cli run-condition --exp E4 --set MG --condition C0 --model gemini_flash >> $LOG 2>&1  # retry pass for transient errors
$PY scripts/validate_runs.py | tail -8 >> $LOG 2>&1
$PY scripts/mmmu_pro.py analyze >> $LOG 2>&1
echo "$(date -u +%FT%TZ) DONE" >> $LOG
