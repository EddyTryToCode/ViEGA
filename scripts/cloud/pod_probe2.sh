#!/usr/bin/env bash
# P2 (one large GPU, HF bf16) for the probe night (docs/probe_plan_FROZEN.md): download Qwen3-VL-8B-Thinking,
# smoke test on 20 items (stop on failure), then extract hidden states / token confidences for all jobs.
# Expects /workspace/vmmu (bundle + runs + results/thesis/viega/probe/jobs_extract.jsonl) already pushed.
W=/workspace; cd $W/vmmu; export VMMU_ROOT=$W/vmmu HF_HOME=$W/hf HF_HUB_ENABLE_HF_TRANSFER=1
log() { echo "$(date -u +%FT%TZ) $*" >> $W/queue.log; }
P=results/thesis/viega/probe; OUT=$W/states
log "START setup"
pip install -q --break-system-packages "transformers==5.16.1" accelerate pyarrow pillow numpy pyyaml hf_transfer huggingface_hub >> $W/setup.log 2>&1
python3 -c "import transformers, torch; print(transformers.__version__, torch.__version__, torch.cuda.get_device_name(0))" >> $W/setup.log 2>&1
python3 -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-VL-8B-Thinking'))" >> $W/setup.log 2>&1 || { log "SETUP_FAIL download"; exit 1; }
log "END setup $(tail -2 $W/setup.log | tr '\n' ' ')"

python3 - <<'PY'
import json, random
jobs = [json.loads(l) for l in open("results/thesis/viega/probe/jobs_extract.jsonl")]
recs = {json.loads(l)["sample_id"]: json.loads(l) for l in open("results/thesis/runs/E4/thinking/C0/predictions.jsonl")}
mm = [j for j in jobs if j["run"] == "E4/thinking/C0" and recs[j["sid"]].get("parsed_answer")]
mm.sort(key=lambda j: -recs[j["sid"]]["completion_tokens"])
smoke = mm[:10] + random.Random(0).sample(mm[10:], 10)
open("results/thesis/viega/probe/jobs_smoke.jsonl", "w").writelines(json.dumps(j, ensure_ascii=False) + "\n" for j in smoke)
PY
log "START smoke"
python3 scripts/extract_states.py $P/jobs_smoke.jsonl $W/states_smoke 0 1 >> $W/extract.log 2>&1
if ! python3 - >> $W/queue.log 2>&1 <<'PY'
import glob, json, sys
import numpy as np
from src.thesis import viega
fs = glob.glob("/workspace/states_smoke/*/*.npz"); ok_letter = ok_len = 0; diffs = []
lp = json.load(open("results/thesis/viega/logprob_pilot/lp_heldout.json"))
for f in fs:
    z = np.load(f); m = json.loads(str(z["meta"])); L = json.loads(str(z["letters"]))
    ans = viega._norm(m["parsed_answer"])[:1]
    ok_letter += max(L, key=L.get) == ans
    ok_len += abs(m["n_pre"] - m["llama_prompt_tokens"]) <= 8
    if m["sid"] in lp:
        diffs.append(abs(L.get(ans, 0) / max(sum(L.values()), 1e-9) - lp[m["sid"]]["p_after"]))
med = float(np.median(diffs)) if diffs else 0.0
print(f"smoke: n={len(fs)} top1_letter_match={ok_letter} prompt_len_match={ok_len} median|p_after bf16-Q4|={med:.3f} (n={len(diffs)})")
sys.exit(0 if len(fs) >= 19 and ok_letter >= 0.85 * len(fs) and ok_len >= 0.9 * len(fs) and med < 0.30 else 1)  # p_after gate is loose: Q4 values used the last 8,000 chars only
PY
then log "SMOKE_FAIL - stopping"; log "QUEUE_DONE"; exit 1; fi
log "END smoke OK"
log "START extract $(wc -l < $P/jobs_extract.jsonl) jobs"
python3 scripts/extract_states.py $P/jobs_extract.jsonl $OUT 0 1 >> $W/extract.log 2>&1
log "END extract rc=$? $(grep -c OOM $W/extract.log) OOM"
log "QUEUE_DONE"
