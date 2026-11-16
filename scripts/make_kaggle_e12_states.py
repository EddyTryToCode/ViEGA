"""Re-read notebook for the fresh Vietnamese traces of docs/plan_01_11_phuluc.md. Nothing is pushed by this script.
  kaggle_bundle_f/   source, E12 traces with page images, gate items
  kaggle_kernel_f/   vmmu-f-e12: stored-state gate, then extract_states.py on E12/thinking/SC1 (2xT4, fp16)
python scripts/make_kaggle_e12_states.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import make_gpu_bundles_01_11 as g  # noqa: E402
from src.thesis import paths  # noqa: E402
from src.thesis.probe_api import RiskProbe  # noqa: E402

b, FRAME, V = g.b, g.FRAME, g.V
RUN = "E12/thinking/SC1"


def main():
    B = ROOT / "kaggle_bundle_f"
    recs = b.jl(paths.RUNS_DIR / RUN / "predictions.jsonl")
    pilot = b.ids_file("mmmu_pilot_ids.txt")
    gate = random.Random(3407).sample(pilot, 30)
    jobs = [{"run": RUN, "sid": s, "frame": FRAME} for s, r in recs.items() if (r.get("reasoning_content") or "").strip()]
    random.Random(1).shuffle(jobs)
    b.common(B, list(dict.fromkeys(gate + [j["sid"] for j in jobs])))
    b.write_runs(B, {RUN: list(recs), "E4/thinking/C0": gate}, with_reasoning=True)
    (B / "scripts/extract_states.py").write_bytes((ROOT / "scripts/extract_states.py").read_bytes())
    b.jobs_file(B / "jobs_e12.jsonl", jobs)
    b.jobs_file(B / "jobs_gate.jsonl", [{"run": "E4/thinking/C0", "sid": s, "frame": FRAME} for s in gate])
    probe = RiskProbe.load("do_truoc"); ref = {}
    for s in gate:
        z = np.load(V / "probe/states/E4__thinking__C0" / f"{s}.npz")
        ref[s] = float(probe.risk(z["H"][0, json.loads(str(z["meta"]))["layers"].index(probe.layer)].astype(np.float32)))
    (B / "gate").mkdir(exist_ok=True)
    json.dump(ref, open(B / "gate/ref_risk_bf16.json", "w"))
    (B / "gate/do_truoc.npz").write_bytes((V / "probe_export/do_truoc.npz").read_bytes())
    json.dump({"title": "vmmu-f-bundle", "id": "hongminhquyn/vmmu-f-bundle", "licenses": [{"name": "other"}]}, open(B / "dataset-metadata.json", "w"))
    print(B.name, len(jobs), "traces", round(sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6), "MB")
    gate_cell = """z = np.load('gate/do_truoc.npz'); meta = json.loads(str(z['meta'])); w = z['coef'] / z['scale']; b = float(z['intercept'] - (z['coef'] * z['mean'] / z['scale']).sum())
ref = json.load(open('gate/ref_risk_bf16.json')); a, r = [], []
supervise('python scripts/extract_states.py jobs_gate.jsonl /tmp/states_gate 0 1 --dtype float16 --device auto', '/tmp/states_gate', 'gate', 1.0, 900)
for s, v in ref.items():
    f = f'/tmp/states_gate/E4__thinking__C0/{s}.npz'
    if os.path.exists(f):
        zz = np.load(f); m = json.loads(str(zz['meta'])); h = zz['H'][0, m['layers'].index(meta['layer'])].astype(np.float32)
        a.append(1 / (1 + np.exp(-(h @ w + b)))); r.append(v)
a, r = np.array(a), np.array(r); corr = float(np.corrcoef(a, r)[0, 1]) if len(a) > 2 else 0.0; mad = float(np.abs(a - r).mean()) if len(a) else 1.0
GATE = dict(n=len(a), pearson=corr, mean_abs_diff=mad, ok=bool(len(a) >= 28 and corr >= 0.98 and mad <= 0.03)); print('GATE', GATE, flush=True)
json.dump(GATE, open('/kaggle/working/gate.json', 'w')); assert GATE['ok'], 'gate failed'"""
    run_cell = """for attempt in range(6):
    done = supervise('python scripts/extract_states.py jobs_e12.jsonl /tmp/states_e12 0 1 --dtype float16 --device auto', '/tmp/states_e12', 'states_e12', 8.0, 900)
    if done or time.time() - T0 > 8.0 * 3600: break
zip_out('/tmp/states_e12', 'states_e12'); print(len(glob.glob('/tmp/states_e12/**/*.npz', recursive=True)), 'states', round((time.time() - T0) / 60), 'min'); print(open(LOG).read()[-800:])"""
    g.nb("vmmu-f-e12", "# Re-read the fresh Vietnamese traces (docs/plan_01_11_phuluc.md)\nStops at the gate if stored Dò-trước risk is not reproduced.",
         [g.setup("jobs_e12.jsonl"), gate_cell, run_cell], ROOT / "kaggle_kernel_f", ["hongminhquyn/vmmu-f-bundle"])


if __name__ == "__main__":
    main()
