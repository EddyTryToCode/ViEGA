#!/usr/bin/env bash
# One-shot health check of the rented machine. Usage: bash scripts/cloud/status.sh [instance-id]
id=${1:-$(cat "$(dirname "$0")/.instance_id" 2>/dev/null)}; V=~/.local/bin/vastai
info=$($V show instance $id --raw 2>/dev/null)
read -r st host port dph <<<"$(echo "$info" | python3 -c "
import json,sys; d=json.load(sys.stdin)
p=(d.get('ports') or {}).get('22/tcp',[{}])[0].get('HostPort','')
print(d.get('actual_status'), d.get('public_ipaddr'), p, round(d.get('dph_total') or 0,3))")"
credit=$($V show user --raw 2>/dev/null | python3 -c "import json,sys; print(round(json.load(sys.stdin).get('credit',0),2))")
echo "Instance $id: $st | \$$dph/h | credit left \$$credit"
[ "$st" = "running" ] || { echo "!! instance is not running"; exit 1; }
ssh -p $port -o ConnectTimeout=15 -o LogLevel=ERROR root@$host '
python3 - <<PY
import json,datetime as dt
try:
    p=json.load(open("/workspace/vmmu/results/thesis/progress.json"))
    age=(dt.datetime.now(dt.timezone.utc)-dt.datetime.fromisoformat(p["utc"])).total_seconds()
    d,n,t=p["desc"],p["done"],p["total"]
    print(f"Job hien tai: {d}  {n}/{t}  (cap nhat {age/60:.0f} phut truoc)")
    if age>1800: print("!! progress has not moved for >30 min")
except Exception as e: print("progress: n/a", e)
PY
echo "--- hang doi:"; grep -E "START|END|QUEUE_DONE|GPU_FAULT" /workspace/queue.log | tail -4
echo "--- GPU:"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
tmux has-session -t q 2>/dev/null && echo "tmux queue: dang chay" || echo "tmux queue: KHONG chay"
pgrep -c llama-server | xargs echo "llama-server processes:"'
pgrep -f "monitor.sh $id" >/dev/null && echo "Auto-pull monitor (may ban): dang chay" || echo "Auto-pull monitor (may ban): KHONG chay"
