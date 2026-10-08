#!/usr/bin/env bash
# Local orchestrator for the probe night (docs/probe_plan_FROZEN.md). Usage: probe_night.sh "<P1 offer ids>" "<P2 offer ids | none>"  (space-separated, tried in order)
#   P1 = new 2x3090 instance (llama.cpp b11053, pod_setup.sh): black-box signals + L1 -> hard stop after P1_HOURS
#        (the old instance 54418643 could not be restarted on 08/10: its GPUs were rented out while stopped)
#   P2 = new single big GPU (HF bf16): hidden-state extraction              -> hard stop after P2_HOURS (none = skip)
#   local: Gemini Flash on the 518 MMMU-Pro items without an answer (spend cap = ledger + GEMINI_EXTRA)
# Pods are STOPPED (not destroyed) when done or at the deadline; destroying P2 is left to the user.
set -u
P1_OFFERS=$1; P2_OFFERS=$2; P1_HOURS=${P1_HOURS:-7}; P2_HOURS=${P2_HOURS:-5}; GEMINI_EXTRA=${GEMINI_EXTRA:-3.5}
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd $REPO; PY=/home/host/miniconda3/envs/vmmu-thesis/bin/python; V=~/.local/bin/vastai
LOG=$REPO/scripts/cloud/probe_night.log; PD=results/thesis/viega/probe; mkdir -p $PD/states
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $LOG; }
SSHO="-o StrictHostKeyChecking=accept-new -o LogLevel=ERROR -o ConnectTimeout=20 -o ServerAliveInterval=30"
rent() {  # rent "<offers>" <image> <disk> <label> -> sets RID RH RP; an offer whose box is not reachable by ssh in ~10 min is destroyed
  RID=""
  for off in $1; do
    if [[ $off == adopt:* ]]; then id=${off#adopt:}; say "$4: adopting existing instance $id"
    else
      id=$($V create instance $off --image $2 --disk $3 --ssh --direct --label $4 --raw 2>>$LOG | $PY -c "import json,sys; print(json.load(sys.stdin)['new_contract'])" 2>/dev/null)
      [ -z "$id" ] && { say "$4: offer $off unavailable"; continue; }
      say "$4: created $id from offer $off"
    fi
    for i in $(seq 1 120); do  # up to 30 min: big images can take long to pull
      st=$($V show instance $id --raw 2>/dev/null | $PY -c "import json,sys; print(json.load(sys.stdin).get('actual_status'))" 2>/dev/null)
      [ "$st" = running ] && break; sleep 15
    done
    url=$($V ssh-url $id 2>/dev/null); h=${url#ssh://root@}; p=${h##*:}; h=${h%:*}
    for i in $(seq 1 30); do ssh -p $p $SSHO -o BatchMode=yes root@$h true 2>/dev/null && { RID=$id; RH=$h; RP=$p; return 0; }; sleep 15; done
    say "$4: $id not reachable by ssh (status $st) -> destroying"; echo y | $V destroy instance $id >/dev/null 2>&1
  done
  return 1
}
T0=$(date +%s)

# ---------- P1 ----------
if [ -n "${P1_ADOPT:-}" ]; then  # "id host port": already set up and queue launched by hand
  read P1_ID H1 Q1 <<< "$P1_ADOPT"; S1="ssh -p $Q1 $SSHO root@$H1"; say "P1 adopted $P1_ID $H1:$Q1 (queue already running)"
else
rent "$P1_OFFERS" nvidia/cuda:12.4.1-devel-ubuntu22.04 60 probe-p1 || { say "P1: no offer worked - abort"; exit 1; }
P1_ID=$RID; H1=$RH; Q1=$RP; echo $P1_ID > scripts/cloud/.instance_id; say "P1 ssh $H1:$Q1"
S1="ssh -p $Q1 $SSHO root@$H1"
$S1 'export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq rsync tmux git cmake build-essential python3-pip curl >/dev/null 2>&1; mkdir -p /workspace'
scp -q -P $Q1 $SSHO scripts/cloud/pod_setup.sh root@$H1:/workspace/
$S1 'cd /workspace && nohup bash pod_setup.sh > setup.log 2>&1 < /dev/null &' < /dev/null
bash scripts/cloud/vast_sync.sh push $H1 $Q1 2>&1 | grep -E "bundle|error" | tee -a $LOG
$S1 'mkdir -p /workspace/vmmu/results/thesis/viega/probe /workspace/vmmu/results/thesis/viega/logprob_pilot /workspace/vmmu/scripts'
rsync -az -e "ssh -p $Q1 $SSHO" $PD/ root@$H1:/workspace/vmmu/$PD/ --exclude states
rsync -az -e "ssh -p $Q1 $SSHO" results/thesis/viega/logprob_pilot/ root@$H1:/workspace/vmmu/results/thesis/viega/logprob_pilot/
rsync -az -e "ssh -p $Q1 $SSHO" scripts/logprob_signal.py root@$H1:/workspace/vmmu/scripts/
say "P1 pushed; setup (llama.cpp build + GGUF download) running"

fi
# ---------- P2 ----------
P2_ID=""
if [ "$P2_OFFERS" != none ] && rent "$P2_OFFERS" pytorch/pytorch:2.14.0-cuda12.6-cudnn9-runtime 80 probe-p2; then
  P2_ID=$RID; H2=$RH; Q2=$RP; echo $P2_ID > scripts/cloud/.instance_id_p2; say "P2 ssh $H2:$Q2"
  S2="ssh -p $Q2 $SSHO root@$H2"
  $S2 'export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq rsync tmux >/dev/null 2>&1; mkdir -p /workspace'
  bash scripts/cloud/vast_sync.sh push $H2 $Q2 2>&1 | grep -E "bundle|error" | tee -a $LOG
  $S2 'mkdir -p /workspace/vmmu/results/thesis/viega/probe /workspace/vmmu/results/thesis/viega/logprob_pilot /workspace/vmmu/scripts'
rsync -az -e "ssh -p $Q2 $SSHO" $PD/ root@$H2:/workspace/vmmu/$PD/ --exclude states
  rsync -az -e "ssh -p $Q2 $SSHO" results/thesis/viega/logprob_pilot/ root@$H2:/workspace/vmmu/results/thesis/viega/logprob_pilot/
  rsync -az -e "ssh -p $Q2 $SSHO" scripts/extract_states.py root@$H2:/workspace/vmmu/scripts/
  $S2 'tmux new -d -s q "bash /workspace/vmmu/scripts/cloud/pod_probe2.sh"'; say "P2 queue launched"
fi

# ---------- P1 queue (after setup) ----------
if [ -z "${P1_ADOPT:-}" ]; then
for i in $(seq 1 90); do $S1 'grep -q SETUP_OK /workspace/setup.log' 2>/dev/null && break; sleep 20; done
say "P1 setup: $($S1 'tail -3 /workspace/setup.log; cd /workspace/llama.cpp && git describe --tags' 2>&1 | tr '\n' ' ')"
$S1 'cd /workspace/vmmu && bash scripts/cloud/pod_servers.sh > /workspace/servers_start.log 2>&1 < /dev/null; tail -3 /workspace/servers_start.log' < /dev/null | tee -a $LOG
$S1 'tmux new -d -s q "bash /workspace/vmmu/scripts/cloud/pod_queue_probe1.sh"'; say "P1 queue launched"
fi

# ---------- Gemini (local, background) ----------
CAP=$($PY -c "import json; print(round(sum(json.loads(l).get('usd',0) for l in open('results/thesis/spend_ledger.jsonl') if json.loads(l).get('budget')=='google') + $GEMINI_EXTRA, 2))")
say "Gemini MR start, GOOGLE_CAP_USD=$CAP"
( for k in 1 2; do GOOGLE_CAP_USD=$CAP $PY -m src.thesis.cli run-condition --exp E4 --set MR --condition C0 --model gemini_flash >> scripts/cloud/gemini_mr.log 2>&1; done
  echo "$(date -u +%FT%TZ) GEMINI_DONE" >> $LOG ) &

# ---------- monitor ----------
P1_DONE=0; P2_DONE=$([ -z "$P2_ID" ] && echo 1 || echo 0)
while [ $P1_DONE = 0 ] || [ $P2_DONE = 0 ]; do
  sleep ${INTERVAL:-1200}
  hrs=$($PY -c "print(($(date +%s)-$T0)/3600)")
  if [ $P1_DONE = 0 ]; then
    bash scripts/cloud/vast_sync.sh pull $H1 $Q1 2>&1 | grep -E "merged|FAIL" >> $LOG
    rsync -az -e "ssh -p $Q1 $SSHO" root@$H1:/workspace/vmmu/$PD/ $PD/ --exclude states 2>>$LOG
    say "P1: $($S1 'tail -1 /workspace/queue.log; tail -1 /workspace/cli.log' 2>/dev/null | tr '\n' ' ' | cut -c1-200)"
    if $S1 'tail -1 /workspace/queue.log | grep -q QUEUE_DONE' 2>/dev/null || $PY -c "import sys; sys.exit(0 if $hrs > $P1_HOURS else 1)"; then
      bash scripts/cloud/vast_sync.sh pull $H1 $Q1 2>&1 | grep -E "merged|FAIL" >> $LOG
      rsync -az -e "ssh -p $Q1 $SSHO" root@$H1:/workspace/vmmu/$PD/ $PD/ --exclude states
      scp -q -P $Q1 $SSHO root@$H1:/workspace/queue.log $PD/p1_queue.log
      $V stop instance $P1_ID >/dev/null && say "P1 STOPPED (h=$hrs)"; P1_DONE=1
    fi
  fi
  if [ $P2_DONE = 0 ]; then
    rsync -az -e "ssh -p $Q2 $SSHO" root@$H2:/workspace/states/ $PD/states/ 2>>$LOG
    say "P2: $($S2 'tail -1 /workspace/queue.log; grep tok_per_s /workspace/extract.log | tail -1' 2>/dev/null | tr '\n' ' ' | cut -c1-200) files=$(find $PD/states -name '*.npz' | wc -l)"
    if $S2 'tail -1 /workspace/queue.log | grep -q QUEUE_DONE' 2>/dev/null || $PY -c "import sys; sys.exit(0 if $hrs > $P2_HOURS else 1)"; then
      rsync -az -e "ssh -p $Q2 $SSHO" root@$H2:/workspace/states/ $PD/states/
      scp -q -P $Q2 $SSHO root@$H2:/workspace/queue.log $PD/p2_queue.log; scp -q -P $Q2 $SSHO root@$H2:/workspace/extract.log $PD/p2_extract.log
      $V stop instance $P2_ID >/dev/null && say "P2 STOPPED (h=$hrs) files=$(find $PD/states -name '*.npz' | wc -l)"; P2_DONE=1
    fi
  fi
  say "credit \$$($V show user --raw 2>/dev/null | $PY -c "import json,sys; print(round(json.load(sys.stdin).get('credit',0),2))")"
done
wait
say "NIGHT_DONE"
