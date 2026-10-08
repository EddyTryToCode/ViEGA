#!/usr/bin/env bash
# P1 (2x3090, llama.cpp Q4_K_M) for the probe night (docs/probe_plan_FROZEN.md):
#   black-box/logprob signals on all 1,730 MMMU-Pro items -> L1 English-instruction runs (LM 400 + VMMU H 210) -> p_after for L1.
W=/workspace; cd $W/vmmu; source $W/servers.env
P=results/thesis/viega/probe; mkdir -p $P
log() { echo "$(date -u +%FT%TZ) $*" >> $W/queue.log; }
pip install -q pillow scikit-learn >/dev/null 2>&1
cat results/thesis/viega/logprob_pilot/mmmu_pilot_ids.txt results/thesis/viega/logprob_pilot/mmmu_heldout_ids.txt > $P/mmmu_all_ids.txt
head -5 results/thesis/viega/logprob_pilot/mmmu_heldout_ids.txt > $P/smoke_ids.txt

log "START bb smoke"
python3 scripts/logprob_signal.py E4/thinking/C0 $P/bb_smoke.json $P/smoke_ids.txt --with-ptrue --with-verbal --with-blank >> $W/cli.log 2>&1
if python3 -c "import json,sys; d=json.load(open('$P/bb_smoke.json')); v=list(d.values()); sys.exit(0 if len(v)>=4 and all('dist_blank' in x and 'p_true' in x and 'verbal' in x for x in v) else 1)"; then
  log "END bb smoke OK: $(python3 -c "import json; d=json.load(open('$P/bb_smoke.json')); print([(round(x['p_after'],2), x['verbal'], round(x['p_true'],2)) for x in d.values()])")"
  log "START bb MMMU-Pro 1730"
  python3 scripts/logprob_signal.py E4/thinking/C0 $P/bb_mmmu.json $P/mmmu_all_ids.txt --with-ptrue --with-verbal --with-blank >> $W/cli.log 2>&1
  log "END bb MMMU-Pro rc=$? $(tail -1 $W/cli.log)"
else
  log "BB_SMOKE_FAIL (skipping black-box signals, continuing with L1)"
fi

JOBS=(
  "run-intervention --exp E7 --set LM --name EN --model thinking"
  "run-intervention --exp E7 --set H --name EN --model thinking"
)
for j in "${JOBS[@]}"; do
  log "START $j"
  python3 -m src.thesis.cli $j >> $W/cli.log 2>&1
  log "END rc=$? $j"
done
log "START p_after L1"
python3 scripts/logprob_signal.py E7/thinking/EN $P/bb_L1.json --en >> $W/cli.log 2>&1
log "END p_after L1 rc=$?"
log "QUEUE_DONE"
