#!/usr/bin/env bash
# Last step of docs/plan_khac_ho_14_11.md: when the GLM and Ministral states are in, check the GLM frames used the bare-letter answers,
# then score once (main rule + the --strict sensitivity) and write the summary to the chain log.
REPO=$(cd "$(dirname "$0")/.." && pwd); cd "$REPO"; PY=/home/host/miniconda3/envs/vmmu-thesis/bin/python; LOG=results/thesis/viega/chain_mm_14_11.log
say() { echo "$(date -u +%FT%TZ) [finish] $*" | tee -a $LOG; }
until grep -q '\[glm-states\] states glm:' $LOG && grep -q '\[vmmu-mm-mis\] states mis:' $LOG; do sleep 300; done
say "$(grep -E 'states (glm|mis):' $LOG | tail -2 | tr '\n' ' ')"
$PY - <<'P' | tee -a $LOG
import json, glob, numpy as np
recs = {json.loads(l)["sample_id"]: json.loads(l) for l in open("results/thesis/runs/E23/glm46v/SC1/predictions.jsonl")}
bare = {s for s, r in recs.items() if not r.get("parsed_answer")}
fs = {f.split("/")[-1][:-4]: f for f in glob.glob("results/thesis/viega/probe/states_mm14/states_glm/**/*.npz", recursive=True)}
seen = [json.loads(str(np.load(fs[s])["meta"])).get("parsed_answer") for s in bare if s in fs]
print("[finish] GLM bare-letter items with states:", len(seen), "| frame used the letter:", sum(bool(x) for x in seen), "| frame used '?':", sum(not x for x in seen))
P
$PY scripts/score_mm_14_11.py > results/thesis/viega/score_mm_14_11.out 2>&1; say "scored (main rule): exit $?"
$PY scripts/score_mm_14_11.py 8b 4b ins glm mis --strict > results/thesis/viega/score_mm_14_11_strict.out 2>&1; say "scored (strict sensitivity): exit $?"
say "done: results/thesis/tables/viega/mm_14_11.md and mm_14_11_strict.md"
