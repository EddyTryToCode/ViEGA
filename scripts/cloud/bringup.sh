#!/usr/bin/env bash
# Local: bring a freshly created Vast instance to "queue running". Usage: bringup.sh <instance-id>
set -euo pipefail
id=$1; V=~/.local/bin/vastai; REPO=$(cd "$(dirname "$0")/../.." && pwd)
for i in $(seq 1 60); do
  st=$($V show instance $id --raw | python3 -c "import json,sys; print(json.load(sys.stdin).get('actual_status'))")
  [ "$st" = running ] && break; sleep 15
done
url=$($V ssh-url $id); host=${url#ssh://root@}; port=${host##*:}; host=${host%:*}
echo "$id" > $REPO/scripts/cloud/.instance_id; echo "ssh $host:$port"
S="ssh -p $port -o StrictHostKeyChecking=accept-new -o LogLevel=ERROR -o ConnectTimeout=20 root@$host"
for i in $(seq 1 20); do $S true 2>/dev/null && break; sleep 10; done
$S 'export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq rsync tmux git cmake build-essential python3-pip curl >/dev/null 2>&1; mkdir -p /workspace'
scp -q -P $port -o LogLevel=ERROR $REPO/scripts/cloud/pod_setup.sh root@$host:/workspace/
$S 'cd /workspace && nohup bash pod_setup.sh > setup.log 2>&1 &'
bash $REPO/scripts/cloud/vast_sync.sh push $host $port 2>&1 | grep -E "bundle|sent|error" || true
for i in $(seq 1 90); do $S 'grep -q SETUP_OK /workspace/setup.log' && break; sleep 20; done
$S 'tail -4 /workspace/setup.log; cd /workspace/llama.cpp && git tag --points-at HEAD'
$S 'cd /workspace/vmmu && bash scripts/cloud/pod_servers.sh 2>&1 | tail -5'
$S 'tmux new -d -s q "bash /workspace/vmmu/scripts/cloud/pod_queue.sh"; sleep 30; cat /workspace/queue.log'
nohup setsid bash $REPO/scripts/cloud/monitor.sh $id $host $port > $REPO/scripts/cloud/monitor.log 2>&1 < /dev/null &
echo "BRINGUP_OK $id $host $port"
