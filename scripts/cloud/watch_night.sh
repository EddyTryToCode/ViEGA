#!/usr/bin/env bash
# Exit (so Claude is notified) as soon as the probe night needs attention or is finished:
#   failure strings in the orchestrator log or a pod queue log, orchestrator died, or no progress for STALL_MIN minutes.
REPO=$(cd "$(dirname "$0")/../.." && pwd); L=$REPO/scripts/cloud/probe_night.log; STALL_MIN=${STALL_MIN:-45}
SSHO="-o LogLevel=ERROR -o ConnectTimeout=15 -o BatchMode=yes"
pod() {  # <label> -> "host port" from the orchestrator log
  grep -oE "$1 (ssh|adopted [0-9]+) [0-9.]+:[0-9]+" $L | tail -1 | awk '{print $NF}' | tr ':' ' '
}
while true; do
  grep -q NIGHT_DONE $L && { echo "NIGHT_DONE"; tail -15 $L; exit 0; }
  IG=${IGNORE:-^$}; bad=$(grep -E "abort|destroying|unavailable|FAIL|GPU_FAULT" $L | grep -v -E "$IG" | tail -3)
  for lab in P1 P2; do
    read h p < <(pod $lab)
    [ -n "$h" ] && q=$(ssh -p $p $SSHO root@$h 'grep -E "FAIL|GPU_FAULT|Traceback" /workspace/queue.log' 2>/dev/null | grep -v -E "$IG" | tail -2) && [ -n "$q" ] && bad="$bad $lab: $q"
  done
  [ -n "$bad" ] && ! grep -qF "$bad" $REPO/scripts/cloud/.watch_seen 2>/dev/null && { echo "$bad" >> $REPO/scripts/cloud/.watch_seen; echo "ATTENTION: $bad"; tail -8 $L; exit 2; }
  ps -eo args | grep -q "[p]robe_night.sh" || { echo "ORCHESTRATOR_DIED"; tail -8 $L; exit 3; }
  age=$(( ($(date +%s) - $(stat -c %Y $L)) / 60 ))
  [ $age -ge $STALL_MIN ] && { echo "STALL: no log line for $age min"; tail -5 $L; touch $L; exit 4; }
  sleep 60
done
