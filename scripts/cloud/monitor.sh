#!/usr/bin/env bash
# Local watcher. Every INTERVAL s: pull + merge + integrity check, re-score the frozen ViEGA policy,
# log remaining credit. When the pod queue reports QUEUE_DONE: final pull + analysis, then STOP (not destroy) the instance.
# Usage: monitor.sh <instance-id> <host> <port>     (log: scripts/cloud/monitor.log)
id=$1; host=$2; port=$3; INTERVAL=${INTERVAL:-2700}; REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=/home/host/miniconda3/envs/vmmu-thesis/bin/python; V=~/.local/bin/vastai
while true; do
  echo "=== $(date -u +%FT%TZ) pull"
  bash $REPO/scripts/cloud/vast_sync.sh pull $host $port 2>&1 | grep -E "merged|FAIL|WARN:|START|END|QUEUE|GPU_FAULT|RESTART"
  (cd $REPO && $PY scripts/analyze_viega.py > /dev/null 2>&1 && echo "analysis -> results/thesis/tables/viega/summary.md")
  credit=$($V show user --raw 2>/dev/null | python3 -c "import json,sys; print(round(json.load(sys.stdin).get('credit',0),2))")
  echo "credit \$$credit"
  python3 -c "import sys; sys.exit(0 if float('${credit:-0}') < 1.5 else 1)" && echo "!! LOW CREDIT (<\$1.5) - top up or the instance will be stopped by Vast"
  # done = last queue line is QUEUE_DONE and no queue (or chained waiter) is alive in tmux
  if ssh -p $port -o LogLevel=ERROR root@$host 'tail -1 /workspace/queue.log | grep -q QUEUE_DONE && ! tmux ls >/dev/null 2>&1' 2>/dev/null; then
    bash $REPO/scripts/cloud/vast_sync.sh pull $host $port 2>&1 | grep -E "merged|FAIL"
    (cd $REPO && $PY scripts/analyze_viega.py > /dev/null 2>&1)
    $V stop instance $id && echo "QUEUE_DONE -> instance $id stopped at $(date -u +%FT%TZ)"; break
  fi
  sleep $INTERVAL
done
