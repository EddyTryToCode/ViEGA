#!/usr/bin/env bash
# P1 follow-up (08/10 fix): the black-box smoke got 0 ids because logprob_pilot/ was not pushed. Waits for the main
# queue (L1) to finish, then runs the black-box signals and re-appends QUEUE_DONE (the orchestrator stops P1 on it).
W=/workspace; cd $W/vmmu; P=results/thesis/viega/probe
log() { echo "$(date -u +%FT%TZ) $*" >> $W/queue.log; }
until tail -1 $W/queue.log | grep -q QUEUE_DONE; do sleep 5; done
log "START bb (after L1)"
awk 1 results/thesis/viega/logprob_pilot/mmmu_pilot_ids.txt results/thesis/viega/logprob_pilot/mmmu_heldout_ids.txt > $P/mmmu_all_ids.txt
head -5 results/thesis/viega/logprob_pilot/mmmu_heldout_ids.txt > $P/smoke_ids.txt; rm -f $P/bb_smoke.json
python3 scripts/logprob_signal.py E4/thinking/C0 $P/bb_smoke.json $P/smoke_ids.txt --with-ptrue --with-verbal --with-blank >> $W/cli.log 2>&1
if python3 -c "import json,sys; d=json.load(open('$P/bb_smoke.json')); v=list(d.values()); sys.exit(0 if len(v)>=4 and all('dist_blank' in x and 'p_true' in x and 'verbal' in x for x in v) else 1)"; then
  log "END bb smoke OK: $(python3 -c "import json; d=json.load(open('$P/bb_smoke.json')); print([(round(x['p_after'],2), x['verbal'], round(x['p_true'],2)) for x in d.values()])")"
  python3 scripts/logprob_signal.py E4/thinking/C0 $P/bb_mmmu.json $P/mmmu_all_ids.txt --with-ptrue --with-verbal --with-blank >> $W/cli.log 2>&1
  log "END bb MMMU-Pro rc=$? $(tail -1 $W/cli.log)"
else
  log "BB_SMOKE_FAIL again: $(tail -3 $W/cli.log | tr '\n' ' ')"
fi
log "QUEUE_DONE"
