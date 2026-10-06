#!/usr/bin/env bash
# Local: pull + merge + validate every INTERVAL s; when the pod queue is done, pull once more and STOP
# (not destroy) the instance so billing drops to storage only. Usage: monitor.sh <instance-id> <host> <port>
id=$1; host=$2; port=$3; INTERVAL=${INTERVAL:-2700}; REPO=$(cd "$(dirname "$0")/../.." && pwd)
while true; do
  echo "=== $(date -u +%FT%TZ) pull"; bash $REPO/scripts/cloud/vast_sync.sh pull $host $port 2>&1 | grep -v -E "Welcome|Have fun"
  if ssh -p $port root@$host 'grep -q QUEUE_DONE /workspace/queue.log' 2>/dev/null; then
    bash $REPO/scripts/cloud/vast_sync.sh pull $host $port 2>&1 | tail -4
    ~/.local/bin/vastai stop instance $id && echo "QUEUE_DONE -> instance $id stopped"; break
  fi
  sleep $INTERVAL
done
