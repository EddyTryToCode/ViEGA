"""Read the test traces on Modal after a gate. modal run --detach scripts/modal_test_states_02_11.py ; bf16; two containers."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
image = (modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.8.0", "torchvision==0.23.0", "transformers==5.16.1", "accelerate", "pillow", "pyarrow", "numpy", "pyyaml", "huggingface_hub[hf_transfer]").env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/hf", "VMMU_ROOT": "/root/vmmu"}).add_local_dir(ROOT / "modal_bundle_u", "/root/vmmu", copy=True))
hf = modal.Volume.from_name("viega-hf"); b = modal.Volume.from_name("viega-b-data"); t = modal.Volume.from_name("viega-t-data"); out = modal.Volume.from_name("viega-u-out", create_if_missing=True); app = modal.App("viega-test-u", image=image); VOLS = {"/hf": hf, "/out": out, "/vb": b, "/vt": t}


def _run(jobs, dst, shard, n):
    os.makedirs("/root/vmmu/data/data", exist_ok=True)
    for root in ("/vb/data", "/vt/data"):
        for f in Path(root).glob("*.parquet"):
            link = Path("/root/vmmu/data/data") / (("b_" if False else "") + (f.name if root == "/vb/data" else f.name.replace("full_vqa-", "full_vqa-t")))
            if not link.exists():
                os.symlink(f, link)
    stop = threading.Event(); threading.Thread(target=lambda: [out.commit() for _ in iter(lambda: stop.wait(240), True)], daemon=True).start(); p = subprocess.run(["python", "scripts/extract_full_02_11.py", jobs, dst, str(shard), str(n), "--dtype", "bfloat16", "--device", "cuda", "--rp"], cwd="/root/vmmu", capture_output=True, text=True); stop.set(); out.commit(); return p.stdout[-800:] + p.stderr[-500:]


@app.function(gpu=["L4", "A10G"], volumes=VOLS, timeout=3600)
def gate() -> dict:
    import numpy as np
    log = _run("jobs_gate.jsonl", "/out/gate_u", 0, 1); z = np.load("/root/vmmu/gate/do_truoc.npz"); meta = json.loads(str(z["meta"])); w = z["coef"] / z["scale"]; bb = float(z["intercept"] - (z["coef"] * z["mean"] / z["scale"]).sum()); ref = json.load(open("/root/vmmu/gate/ref_risk_bf16.json")); re = np.load("/root/vmmu/gate/ref_end_l16.npy").astype(np.float32); a, r, c, tk = [], [], [], []
    for i, s in enumerate(ref):
        f = Path("/out/gate_u/gate") / f"{s}.npz"
        if f.exists():
            zz = np.load(f); m = json.loads(str(zz["meta"])); h = zz["H"][0, m["layers"].index(meta["layer"])].astype(np.float32); e = zz["H"][3, 15].astype(np.float32); a.append(1 / (1 + np.exp(-(h @ w + bb)))); r.append(ref[s]); c.append(float(e @ re[i] / (np.linalg.norm(e) * np.linalg.norm(re[i])))); tk.append(m["ans_tok"])
    a, r = np.array(a), np.array(r); corr = float(np.corrcoef(a, r)[0, 1]) if len(a) > 2 else 0.; res = dict(n=len(a), pearson=corr, mad=float(np.abs(a - r).mean()) if len(a) else 1., cos_ans=float(np.mean(c)) if c else 0., ans_tok=sorted(set(tk))[:5]); res["ok"] = bool(len(a) >= 28 and corr >= .98 and res["mad"] <= .03 and res["cos_ans"] >= .98); json.dump(res, open("/out/gate_u.json", "w")); out.commit(); res["log"] = log[-500:]; return res


@app.function(gpu=["L4", "A10G"], volumes=VOLS, timeout=4 * 3600)
def work(shard: int) -> str:
    os.makedirs("/out/states_test_rp", exist_ok=True); shutil.copy("/out/gate_u_rp/rp_sigma.json", "/out/states_test_rp/rp_sigma.json")  # one scale for both containers
    return _run("jobs_test.jsonl", "/out/states_test", shard, 2)


@app.local_entrypoint()
def main():
    g = gate.remote(); print("GATE", json.dumps({k: v for k, v in g.items() if k != "log"}), flush=True)
    if not g["ok"]:
        print(g["log"]); return
    for c in [work.spawn(0), work.spawn(1)]:
        print(c.get(), flush=True)
