"""Sets and job lists for the probe night (docs/probe_plan_FROZEN.md). Deterministic; run locally before the freeze commit.

  sets/LM.csv   400 MMMU-Pro held-out items for L1 (English instruction), md5 order
  sets/MR.csv   MMMU-Pro items without a Gemini Flash answer yet (routing simulation coverage)
  viega/probe/jobs_extract.jsonl   extraction jobs in priority order (MMMU-Pro pilot+held-out, VMMU H/X/T, F)
"""
import csv
import hashlib
import json
from pathlib import Path

from src.thesis import data, paths

V = paths.RESULTS_DIR / "viega"
OUT = V / "probe"
OUT.mkdir(parents=True, exist_ok=True)
md5 = lambda s: hashlib.md5(s.encode()).hexdigest()  # noqa: E731

heldout = [l.strip() for l in open(V / "logprob_pilot" / "mmmu_heldout_ids.txt") if l.strip()]
pilot = [l.strip() for l in open(V / "logprob_pilot" / "mmmu_pilot_ids.txt") if l.strip()]
mf = {r["sample_id"]: r for r in data.read_set("MF")}


def rows(ids, name):
    return [{**{k: mf[i].get(k, "") for k in data.SET_FIELDS}, "set": name, "baseline_correct": ""} for i in ids]


lm = sorted(heldout, key=md5)[:400]
data.write_set(rows(lm, "LM"), paths.SETS_DIR / "LM.csv")
gem = {json.loads(l)["sample_id"] for l in open(paths.RUNS_DIR / "E4/gemini_flash/C0/predictions.jsonl")}
mr = [i for i in mf if i not in gem]
data.write_set(rows(mr, "MR"), paths.SETS_DIR / "MR.csv")

VN = "Đáp án: {"
jobs = []
def add(run, ids):
    have = {json.loads(l)["sample_id"] for l in open(paths.RUNS_DIR / run / "predictions.jsonl")}
    jobs.extend({"run": run, "sid": i, "frame": VN} for i in ids if i in have)

add("E4/thinking/C0", sorted(pilot + heldout, key=md5))
for run, s in (("E1/thinking/C0", "H"), ("E5/thinking/C0", "X"), ("E3/thinking/C0", "T"), ("E1F/thinking/C0", "F")):
    add(run, sorted((r["sample_id"] for r in data.read_set(s)), key=md5))
with open(OUT / "jobs_extract.jsonl", "w") as f:
    f.writelines(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs)
print("LM", len(lm), "MR", len(mr), "jobs", len(jobs), {r: sum(j["run"] == r for j in jobs) for r in dict.fromkeys(j["run"] for j in jobs)})
