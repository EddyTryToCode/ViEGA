"""Runs one set of answers on a rented box through the same cli as every earlier run; resumable; chunks so a stopped run keeps its work.
python view_worker_02_11.py <manifest.json> --exp E14 --name VW --model thinking [--chunk 36]
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

ag = argparse.ArgumentParser(); ag.add_argument("manifest"); ag.add_argument("--exp", required=True); ag.add_argument("--name", required=True); ag.add_argument("--model", required=True); ag.add_argument("--chunk", type=int, default=36); ag.add_argument("--prefix", default="V"); a = ag.parse_args()
rows = json.load(open(a.manifest)); t0 = time.time(); run = f"results/thesis/runs/{a.exp}/{a.model}/{a.name}/predictions.jsonl"; os.makedirs("results/thesis/sets", exist_ok=True); env = dict(os.environ, PYTHONPATH=os.getcwd())
for c in range(0, len(rows), a.chunk):
    name = f"{a.prefix}{a.model}_{c // a.chunk}"; w = rows[c:c + a.chunk]
    with open(f"results/thesis/sets/{name}.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(w[0].keys())); wr.writeheader(); wr.writerows([dict(r, set=name) for r in w])
    p = subprocess.run([sys.executable, "-m", "src.thesis.cli", "run-intervention", "--exp", a.exp, "--set", name, "--name", a.name, "--model", a.model], env=env, capture_output=True, text=True)
    if p.returncode:
        print("ERR", p.stderr[-600:], flush=True)
    done = sum(1 for _ in open(run)) if os.path.exists(run) else 0; print(json.dumps(dict(chunk=c // a.chunk, done=done, of=len(rows), minutes=round((time.time() - t0) / 60, 1))), flush=True)
print("finished", flush=True)
