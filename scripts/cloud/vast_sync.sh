#!/usr/bin/env bash
# Local side. Usage:
#   scripts/cloud/vast_sync.sh push <ssh-host> <ssh-port>   # code+data bundle and existing runs -> pod
#   scripts/cloud/vast_sync.sh pull <ssh-host> <ssh-port>   # pod runs -> merge into repo -> integrity check
set -euo pipefail
cmd=$1; host=$2; port=$3
REPO=$(cd "$(dirname "$0")/../.." && pwd); PY=/home/host/miniconda3/envs/vmmu-thesis/bin/python
SSH="ssh -p $port -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
case $cmd in
  push)
    $PY $REPO/scripts/export_kaggle_bundle.py --out cloud_bundle | tail -1
    rsync -az --info=stats1 -e "$SSH" $REPO/cloud_bundle/ root@$host:/workspace/vmmu/
    $SSH root@$host mkdir -p /workspace/vmmu/scripts/cloud /workspace/vmmu/results/thesis/runs
    rsync -az -e "$SSH" $REPO/scripts/cloud/ root@$host:/workspace/vmmu/scripts/cloud/
    rsync -az -e "$SSH" $REPO/results/thesis/runs/ root@$host:/workspace/vmmu/results/thesis/runs/
    # the bundle carries the local client config; restore concurrency = server slots (2) on the pod
    $SSH root@$host "cd /workspace/vmmu && python3 -c \"import yaml; p='configs/thesis_models.yaml'; c=yaml.safe_load(open(p)); c['backends']['llama_thinking']['max_concurrency']=2; yaml.safe_dump(c, open(p,'w'), sort_keys=False, allow_unicode=True)\"" ;;
  pull)
    dst=$(mktemp -d)/thesis_runs
    rsync -az -e "$SSH" root@$host:/workspace/vmmu/results/thesis/runs/ $dst/
    rsync -az -e "$SSH" root@$host:/workspace/queue.log root@$host:/workspace/cli.log $(dirname $dst)/ || true
    cd $REPO && $PY scripts/merge_runs.py $dst && $PY -m src.thesis.cli status && $PY scripts/validate_runs.py | tail -12
    tail -5 $(dirname $dst)/queue.log 2>/dev/null || true ;;
  *) echo "unknown command $cmd"; exit 1 ;;
esac
