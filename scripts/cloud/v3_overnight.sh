#!/usr/bin/env bash
# Wait until the pod finished the I5-on-MMMU-Pro job, then pull and run the pre-registered V3 analysis.
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd $REPO; PY=/home/host/miniconda3/envs/vmmu-thesis/bin/python
LOG=$REPO/scripts/cloud/v3_overnight.log; host=142.112.39.215; port=62774
while ! ssh -p $port -o LogLevel=ERROR root@$host 'grep -q "END rc=.* --exp E4 --set MF --name I5" /workspace/queue.log' 2>/dev/null; do
  echo "$(date -u +%FT%TZ) waiting for I5 on MMMU-Pro" >> $LOG; sleep 900
done
bash scripts/cloud/vast_sync.sh pull $host $port >> $LOG 2>&1
$PY scripts/analyze_v3_mmmu.py >> $LOG 2>&1
echo "$(date -u +%FT%TZ) DONE" >> $LOG
