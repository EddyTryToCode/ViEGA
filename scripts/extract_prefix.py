"""Pooled reading of the start of a trace (docs/plan_31_10.md, test 1). Runs on a GPU box, HF, forward only, on stored traces.
A single token in the middle of a trace is a noisy readout (decoding the subject falls from 0.91 before thinking to 0.50-0.59 mid trace), so
this reads the mean state over the first N reasoning tokens instead, only forwarding up to the longest N. Saves <out>/<run-tag>/<sid>.npz:
  H0 [L x d]        state at the last prompt token (gate against the stored Dò-trước risk)
  P  [N x 2 x L x d] fp16: mean over the first N reasoning tokens, and mean over the last 64 tokens before N, for N in NS
  T  [2 x 35]       cosine between consecutive decoder layers: at the last prompt token, and over the first 1,024 reasoning tokens
  V0, V1            vision tower: mean of the last block before the merger, and of the merged output (HALP's visual features; test 4)
Usage: python3 extract_prefix.py <jobs.jsonl> <out_dir> [--model M] [--dtype float16] [--device auto]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_states import LAYERS, build_inputs, load, text_layers  # noqa: E402

from src.thesis import data  # noqa: E402

NS = (128, 256, 512, 1024, 2048)
WIN = 64


@torch.no_grad()
def read(model, proc, enc, n_pre, n_reason, device):
    in_dev = "cuda:0" if device == "auto" else device
    T = enc["input_ids"].shape[1]
    keep = n_pre + min(n_reason, max(NS))
    enc = {k: (v[:, :keep] if v.ndim == 2 and v.shape[0] == 1 and v.shape[1] == T else v) for k, v in enc.items()}
    layers = text_layers(model)
    pre, mean_n, win_n, cos_pre, cos_mid = {}, {}, {}, {}, {}
    ends = [min(N, n_reason) for N in NS]

    def hook(i):
        def f(_m, _inp, out):
            h = (out[0] if isinstance(out, (tuple, list)) else out)[0].float()
            cos_pre[i] = h[n_pre - 1].cpu()
            e = min(1024, n_reason)
            cos_mid[i] = (h[n_pre:n_pre + e].mean(0) if e else h[n_pre - 1]).cpu()
            if i + 1 in LAYERS:
                pre[i + 1] = h[n_pre - 1].cpu()
                mean_n[i + 1] = torch.stack([(h[n_pre:n_pre + e_].mean(0) if e_ else h[n_pre - 1]) for e_ in ends]).cpu()
                win_n[i + 1] = torch.stack([(h[n_pre + max(0, e_ - WIN):n_pre + e_].mean(0) if e_ else h[n_pre - 1]) for e_ in ends]).cpu()
        return f

    vis = {}

    def vhook(name):
        def f(_m, _inp, out):
            x = out[0] if isinstance(out, (tuple, list)) else out
            vis[name] = x.float().reshape(-1, x.shape[-1]).mean(0).cpu()
        return f

    hs = [layers[i].register_forward_hook(hook(i)) for i in range(len(layers))]
    visual = model.model.visual
    hs.append(visual.blocks[-1].register_forward_hook(vhook("V0")))
    if hasattr(visual, "merger"):
        hs.append(visual.merger.register_forward_hook(vhook("V1")))
    try:
        model.model(**{k: v.to(in_dev) for k, v in enc.items()}, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    cs = lambda d: torch.stack([torch.cosine_similarity(d[i], d[i + 1], dim=0) for i in range(len(layers) - 1)])
    H0 = torch.stack([pre[L] for L in LAYERS])
    P = torch.stack([torch.stack([mean_n[L] for L in LAYERS], 1), torch.stack([win_n[L] for L in LAYERS], 1)], 1)  # [N, 2, L, d]
    return dict(H0=H0.half().numpy(), P=P.half().numpy(), T=torch.stack([cs(cos_pre), cs(cos_mid)]).numpy(),
                V0=vis["V0"].half().numpy(), V1=(vis["V1"].half().numpy() if "V1" in vis else np.zeros(1, np.float16)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs"); ap.add_argument("out")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Thinking"); ap.add_argument("--device", default="auto"); ap.add_argument("--dtype", default="float16")
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    proc, model = load(a.model, a.device, getattr(torch, a.dtype))
    root = os.environ.get("VMMU_ROOT", "/workspace/vmmu")
    recs, t0, done = {}, time.time(), 0
    for j in jobs:
        dst = os.path.join(a.out, j["run"].replace("/", "__"), j["sid"] + ".npz")
        if os.path.exists(dst):
            continue
        if j["run"] not in recs:
            recs[j["run"]] = {json.loads(l)["sample_id"]: json.loads(l) for l in open(f"{root}/results/thesis/runs/{j['run']}/predictions.jsonl")}
        r = recs[j["run"]][j["sid"]]
        try:
            item = data.load_items([j["sid"]])[j["sid"]]
            enc, _pos, n_pre, n_reason, _n = build_inputs(proc, item, r.get("reasoning_content") or "", j["frame"], r.get("prompt_tokens"))
            out = read(model, proc, enc, n_pre, n_reason, a.device)
        except Exception as e:
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            print(json.dumps({"sid": j["sid"], "error": repr(e)[:300]}), flush=True)
            continue
        meta = {"sid": j["sid"], "run": j["run"], "n_pre": n_pre, "n_reason": n_reason, "layers": LAYERS, "ns": NS, "win": WIN}
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp.npz"
        np.savez_compressed(tmp, meta=json.dumps(meta), **out)
        os.replace(tmp, dst)
        done += 1
        if done % 10 == 0 or done <= 3:
            print(json.dumps({"done": done, "of": len(jobs), "elapsed_min": round((time.time() - t0) / 60, 1)}), flush=True)
    print(json.dumps({"EXTRACT_DONE": done}), flush=True)


if __name__ == "__main__":
    main()
