"""Kaggle notebook of docs/plan_07_11.md part A, step 2: read the reserve traces with the same reader as the test sets (one forward per trace, self-grade frame, "{" position), after the 30-item gate.
python scripts/make_kaggle_states_07_11.py <E17 predictions.jsonl> -> kaggle_bundle_rs/, kaggle_kernel_rs/
"""
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import make_gpu_bundles_01_11 as g  # noqa: E402
import make_modal_ask_02_11 as K  # noqa: E402

b = g.b; FULL = ROOT / "results/thesis/viega/exams_v_full/full_vqa-00001-of-00002.parquet"
frame = lambda ans: f"Đáp án: {{{ans}}}<|im_end|>\n<|im_start|>user\n{K.ASK[0]}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

GATE_CELL = """ok = supervise('python scripts/extract_full_02_11.py jobs_gate.jsonl /tmp/gate_u 0 1 --dtype float16 --device auto', '/tmp/gate_u', 'gate', 1.0, 900)
z = np.load('gate/do_truoc.npz'); meta = json.loads(str(z['meta'])); w = z['coef'] / z['scale']; bb = float(z['intercept'] - (z['coef'] * z['mean'] / z['scale']).sum())
ref = json.load(open('gate/ref_risk_bf16.json')); re_ = np.load('gate/ref_end_l16.npy').astype(np.float32); a, r, c, tk = [], [], [], []
for i, s in enumerate(ref):
    f = f'/tmp/gate_u/gate/{s}.npz'
    if os.path.exists(f):
        zz = np.load(f); m = json.loads(str(zz['meta'])); h = zz['H'][0, m['layers'].index(meta['layer'])].astype(np.float32); e = zz['H'][3, 15].astype(np.float32)
        a.append(1 / (1 + np.exp(-(h @ w + bb)))); r.append(ref[s]); c.append(float(e @ re_[i] / (np.linalg.norm(e) * np.linalg.norm(re_[i])))); tk.append(m['ans_tok'])
a, r = np.array(a), np.array(r); corr = float(np.corrcoef(a, r)[0, 1]) if len(a) > 2 else 0.
GATE = dict(n=len(a), pearson=corr, mad=float(np.abs(a - r).mean()) if len(a) else 1., cos_ans=float(np.mean(c)) if c else 0., ans_tok=sorted(set(tk))[:5])
GATE['ok'] = bool(len(a) >= 28 and corr >= .98 and GATE['mad'] <= .03 and GATE['cos_ans'] >= .98); print(GATE, flush=True)
json.dump(GATE, open('/kaggle/working/gate.json', 'w')); assert GATE['ok'], 'gate failed'"""

MAIN_CELL = """done = supervise('python scripts/extract_full_02_11.py jobs_reserve.jsonl /tmp/states_r 0 1 --dtype float16 --device auto', '/tmp/states_r', 'states_r', 6.0, 1800)
zip_out('/tmp/states_r', 'states_r'); print('finished', done, len(glob.glob('/tmp/states_r/**/*.npz', recursive=True)), flush=True)"""


def main(pred_file):
    recs = {json.loads(l)["sample_id"]: json.loads(l) for l in open(pred_file)}; order = json.load(open(ROOT / "results/thesis/viega/reserve_order_07_11.json")); assert set(recs) <= set(order), "unknown ids"
    B = ROOT / "kaggle_bundle_rs"; b.common(B, K.GATE); shutil.copy(FULL, B / "data/data/full_vqa-00001-of-00002.parquet"); shutil.copy(ROOT / "scripts/extract_full_02_11.py", B / "scripts/extract_full_02_11.py")
    d = B / "results/thesis/runs/E17/thinking/SC1"; d.mkdir(parents=True)
    with open(d / "predictions.jsonl", "w") as w:
        for r in recs.values():
            w.write(json.dumps({k: r.get(k) for k in ("sample_id", "reasoning_content", "parsed_answer", "prompt_tokens", "completion_tokens", "is_correct", "subject")}, ensure_ascii=False) + "\n")
    jobs = [{"run": "E17/thinking/SC1", "sid": s, "frame": frame((r.get("parsed_answer") or "?").strip() or "?"), "tag": "reserve", "ans_pos": True} for s, r in recs.items() if (r.get("reasoning_content") or "").strip()]; random.Random(2026).shuffle(jobs); b.jobs_file(B / "jobs_reserve.jsonl", jobs)
    e4 = b.jl(b.paths.RUNS_DIR / "E4/thinking/C0/predictions.jsonl") if hasattr(b, "paths") else b.jl(ROOT / "results/thesis/runs/E4/thinking/C0/predictions.jsonl"); b.write_runs(B, {"E4/thinking/C0": K.GATE}, with_reasoning=True)
    b.jobs_file(B / "jobs_gate.jsonl", [{"run": "E4/thinking/C0", "sid": s, "frame": frame((e4[s].get("parsed_answer") or "?").strip() or "?"), "tag": "gate", "ans_pos": True} for s in K.GATE]); b.gate_ref(B, K.GATE)
    np.save(B / "gate/ref_end_l16.npy", np.stack([np.load(b.V / "probe/states/E4__thinking__C0" / f"{s}.npz")["H"][4, 2] for s in K.GATE]))
    json.dump({"title": "vmmu-rs-bundle", "id": "hongminhquyn/vmmu-rs-bundle", "licenses": [{"name": "other"}]}, open(B / "dataset-metadata.json", "w"))
    g.nb("vmmu-r-states", "# Reserve EXAMS-V states (docs/plan_07_11.md)\nStops at the gate if the stored probe is not reproduced.", [g.setup("jobs_reserve.jsonl"), GATE_CELL, MAIN_CELL], ROOT / "kaggle_kernel_rs", ["hongminhquyn/vmmu-rs-bundle"])
    print(B.name, len(jobs), "jobs of", len(recs), "traces")


if __name__ == "__main__":
    main(sys.argv[1])
