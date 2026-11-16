"""Bundles and notebooks of docs/plan_02_11.md. Nothing is pushed by this script.
  kaggle_bundle_g/, kaggle_kernel_g/  vmmu-g-layers: gate, then 36 layers and every token at layer 24 on 1,930 traces in random order, then the attention probe
  kaggle_bundle_h/, kaggle_kernel_h/  vmmu-h-evidence: gate, then prompt-only evidence variants (ladder of VMMU Phát triển, figure masks, MMMU-Pro standard), then full traces with the figure masked
Even-sha VMMU items are refused. python scripts/make_kaggle_02_11.py
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import make_gpu_bundles_01_11 as g  # noqa: E402
from src.thesis import data, paths, prompts  # noqa: E402

b, FRAME, V = g.b, g.FRAME, g.V
g.SCRIPTS = ("extract_states.py", "extract_full_02_11.py", "attn_probe_02_11.py")
PILOT, HELD = b.ids_file("mmmu_pilot_ids.txt"), b.ids_file("mmmu_heldout_ids.txt")
HELD400 = sorted(random.Random(2026).sample(HELD, 400))
H, T = [r["sample_id"] for r in data.read_set("H")], [r["sample_id"] for r in data.read_set("T")]
GATE = random.Random(3407).sample(PILOT, 30)
HOURS_G, HOURS_ATTN, HOURS_H = 5.4, 0.45, 2.7


def untouched():
    rows = [json.loads(l) for l in open(paths.BASELINE_THINKING_PREDICTIONS)]; used = {r["sample_id"] for k in "HXTF" for r in data.read_set(k)}
    return {r["sample_id"] for r in rows if r["sample_id"] not in used and int(hashlib.sha256(r["sample_id"].encode()).hexdigest(), 16) % 2 == 0}


def gate(B):
    b.gate_ref(B, GATE); b.jobs_file(B / "jobs_gate.jsonl", [{"run": "E4/thinking/C0", "sid": s, "frame": FRAME} for s in GATE])
    (B / "scripts/extract_full_02_11.py").write_bytes((ROOT / "scripts/extract_full_02_11.py").read_bytes())
    np.save(B / "gate/ref_end_l16.npy", np.stack([np.load(V / "probe/states/E4__thinking__C0" / f"{s}.npz")["H"][4, 2] for s in GATE]))


GATE_CELL = """z = np.load('gate/do_truoc.npz'); meta = json.loads(str(z['meta'])); w = z['coef'] / z['scale']; b = float(z['intercept'] - (z['coef'] * z['mean'] / z['scale']).sum())
ref = json.load(open('gate/ref_risk_bf16.json')); ref_end = np.load('gate/ref_end_l16.npy').astype(np.float32); a, r, c = [], [], []
supervise('python scripts/extract_full_02_11.py jobs_gate.jsonl /tmp/states_gate 0 1 --dtype float16 --device auto', '/tmp/states_gate', 'gate', 1.0, 900)
for i, (s, v) in enumerate(ref.items()):
    f = f'/tmp/states_gate/E4__thinking__C0/{s}.npz'
    if os.path.exists(f):
        zz = np.load(f); m = json.loads(str(zz['meta'])); assert m['layers'] == list(range(1, 37)) and zz['H'].shape == (5, 36, 4096); h = zz['H'][0, m['layers'].index(meta['layer'])].astype(np.float32); e = zz['H'][4, m['layers'].index(16)].astype(np.float32)
        a.append(1 / (1 + np.exp(-(h @ w + b)))); r.append(v); c.append(float(e @ ref_end[i] / (np.linalg.norm(e) * np.linalg.norm(ref_end[i]))))
a, r = np.array(a), np.array(r); corr = float(np.corrcoef(a, r)[0, 1]) if len(a) > 2 else 0.0; mad = float(np.abs(a - r).mean()) if len(a) else 1.0
GATE = dict(n=len(a), pearson=corr, mean_abs_diff=mad, end_l16_cos=float(np.mean(c)) if c else 0.0, ok=bool(len(a) >= 28 and corr >= 0.98 and mad <= 0.03 and np.mean(c) >= 0.95)); print('GATE', GATE, flush=True)
json.dump(GATE, open('/kaggle/working/gate.json', 'w')); assert GATE['ok'], 'gate failed'"""


def session_g():
    B = ROOT / "kaggle_bundle_g"; runs = {"E4/thinking/C0": PILOT + HELD400, "E1/thinking/C0": H, "E3/thinking/C0": T, "E12/thinking/SC1": list(b.jl(paths.RUNS_DIR / "E12/thinking/SC1/predictions.jsonl"))}
    jobs = [{"run": run, "sid": s, "frame": FRAME} for run, ids in runs.items() for s in ids if (b.jl(paths.RUNS_DIR / run / "predictions.jsonl").get(s, {}).get("reasoning_content") or "").strip()]
    bad = untouched() & {j["sid"] for j in jobs}; assert not bad, bad
    random.Random(2026).shuffle(jobs); b.common(B, list(dict.fromkeys(GATE + [j["sid"] for j in jobs]))); runs["E4/thinking/C0"] = list(dict.fromkeys(runs["E4/thinking/C0"] + GATE)); b.write_runs(B, runs, with_reasoning=True)
    gate(B); b.jobs_file(B / "jobs_g.jsonl", jobs); json.dump({"title": "vmmu-g-bundle", "id": "hongminhquyn/vmmu-g-bundle", "licenses": [{"name": "other"}]}, open(B / "dataset-metadata.json", "w"))
    print(B.name, len(jobs), "traces", round(sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6), "MB")
    g.nb("vmmu-g-layers", "# 36 layers and every token at layer 24 (docs/plan_02_11.md)\nStops at the gate if the stored probe is not reproduced.", [g.setup("jobs_g.jsonl"), GATE_CELL, f"""for attempt in range(6):
    done = supervise('python scripts/extract_full_02_11.py jobs_g.jsonl /tmp/states_g 0 1 --dtype float16 --device auto --rp', '/tmp/states_g', 'states_g', {HOURS_G}, 900)
    if done or time.time() - T0 > {HOURS_G} * 3600: break
zip_out('/tmp/states_g', 'states_g'); print(len(glob.glob('/tmp/states_g/**/*.npz', recursive=True)), 'states', round((time.time() - T0) / 60), 'min'); print(open(LOG).read()[-600:], flush=True)""", f"""p = subprocess.run('python scripts/attn_probe_02_11.py /tmp/states_g_rp /tmp/states_g /kaggle/working/attn_02_11.json --hours {HOURS_ATTN}', shell=True, env=env, capture_output=True, text=True); print(p.stdout[-3000:], p.stderr[-1500:], flush=True)
with zipfile.ZipFile('/kaggle/working/rp_l24.zip', 'w', zipfile.ZIP_STORED) as zf:
    for f in glob.glob('/tmp/states_g_rp/**/*', recursive=True):
        if os.path.isfile(f): zf.write(f, os.path.relpath(f, '/tmp'))
print('done', round((time.time() - T0) / 60), 'min')"""], ROOT / "kaggle_kernel_g", ["hongminhquyn/vmmu-g-bundle"])


def session_h():
    B = ROOT / "kaggle_bundle_h"; std = {}
    for i in range(2):
        for r in pq.read_table(hf_hub_download("MMMU/MMMU_Pro", f"standard (10 options)/test-0000{i}-of-00002.parquet", repo_type="dataset"), columns=["id", "question", "options", "answer", "image_1", "image_2"]).to_pylist():
            std[f"MMMUPro_{r['id']}"] = r
    opt = {s: (r["options"] if isinstance(r["options"], list) else ast.literal_eval(r["options"])) for s, r in std.items()}  # the dataset stores the option list as a Python literal
    ids = [s for s in PILOT + HELD400 if s in std and std[s]["image_2"] is None and len(opt[s]) <= 10]; items = data.load_items(GATE + ids + H); vd = B / "variants"; hv = data.load_human_variants(); auto = {json.loads(l)["sample_id"]: json.loads(l) for l in open(paths.VARIANTS_DIR / "auto_variants.jsonl")}
    bbox = {s: auto[s]["visual_bbox"] for s in H if s in auto and auto[s].get("visual_bbox") and not auto[s].get("excluded")}
    b.common(B, list(dict.fromkeys(GATE + ids + H))); b.write_runs(B, {"E4/thinking/C0": list(dict.fromkeys(ids + GATE)), "E1/thinking/C0": H, **{f"E1/thinking/{c}__human": H for c in ("C1", "C2", "C3", "C4")}}, with_reasoning=True); vd.mkdir(); gate(B)
    jobs = []
    run_rec = {c: b.jl(paths.RUNS_DIR / f"E1/thinking/{c}__human/predictions.jsonl") for c in ("C1", "C2", "C3", "C4")}
    for s in H:
        (vd / f"crop_{s}").write_bytes(hv[s].crop_image) if hv[s].crop_image else None
        for c in ("C1", "C2", "C3", "C4"):
            if s not in run_rec[c]:
                continue
            p = prompts.build_condition(c, items[s], hv[s]); img = {"image": f"variants/crop_{s}", "budget": run_rec[c][s].get("prompt_tokens")} if p.images else {"image": None}
            jobs.append({"run": f"E1/thinking/{c}__human", "sid": s, "frame": FRAME, "tag": f"H_{c}", "pre_only": True, "prompt": p.text, **img})
    for s, box in bbox.items():
        for mode, tag in (("figure", "H_maskfig"), ("only_figure", "H_onlyfig")):
            jobs.append({"run": "E1/thinking/C0", "sid": s, "frame": FRAME, "tag": tag, "pre_only": True, "mask": mode, "bbox": box})
    instr = {s: data.answer_instruction(items[s].prompt) for s in ids}; letters = "ABCDEFGHIJ"
    for s in ids:
        r = std[s]; (vd / f"std_{s}.png").write_bytes(r["image_1"]["bytes"]); opts = opt[s]
        text = r["question"].replace("<image 1>", "the image") + "\n\n" + "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts)) + "\n\n" + instr[s]
        jobs.append({"run": "E4/thinking/C0", "sid": s, "frame": FRAME, "tag": "std_TF", "pre_only": True, "prompt": text, "image": f"variants/std_{s}.png", "budget": 1000})
        jobs.append({"run": "E4/thinking/C0", "sid": s, "frame": FRAME, "tag": "std_T", "pre_only": True, "prompt": text, "image": f"variants/std_{s}.png", "budget": 1000, "white": True})
        jobs.append({"run": "E4/thinking/C0", "sid": s, "frame": FRAME, "tag": "std_F", "pre_only": True, "prompt": items[s].prompt, "image": f"variants/std_{s}.png", "budget": 1000})
    jobs += [{"run": "E1/thinking/C0", "sid": s, "frame": FRAME, "tag": "H_maskfig_trace", "mask": "figure", "bbox": box} for s, box in bbox.items()]
    assert not untouched() & {j["sid"] for j in jobs}
    b.jobs_file(B / "jobs_h.jsonl", jobs); json.dump({"title": "vmmu-h-bundle", "id": "hongminhquyn/vmmu-h-bundle", "licenses": [{"name": "other"}]}, open(B / "dataset-metadata.json", "w"))
    print(B.name, len(jobs), "jobs;", len(ids), "standard items;", len(bbox), "boxes;", round(sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6), "MB")
    g.nb("vmmu-h-evidence", "# Evidence variants (docs/plan_02_11.md)\nStops at the gate if the stored probe is not reproduced.", [g.setup("jobs_h.jsonl"), GATE_CELL, f"""for attempt in range(6):
    done = supervise('python scripts/extract_full_02_11.py jobs_h.jsonl /tmp/states_h 0 1 --dtype float16 --device auto', '/tmp/states_h', 'states_h', {HOURS_H}, 900)
    if done or time.time() - T0 > {HOURS_H} * 3600: break
zip_out('/tmp/states_h', 'states_h'); print(len(glob.glob('/tmp/states_h/**/*.npz', recursive=True)), 'states', round((time.time() - T0) / 60), 'min'); print(open(LOG).read()[-800:])"""], ROOT / "kaggle_kernel_h", ["hongminhquyn/vmmu-h-bundle"])


if __name__ == "__main__":
    session_g(); session_h()
