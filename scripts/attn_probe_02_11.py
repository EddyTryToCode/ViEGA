"""Attention over every token, as in ReLope's Attention Probe, on the randomly projected states of extract_full_02_11.py (docs/plan_02_11.md). Runs on the GPU box after extraction.
A learned query q pools the tokens (softmax of q'z/sqrt(d), q starts near zero), then the MLP d-256-128-64-1. Compared in the same projected space, on the same folds: last token before thinking, "{" after thinking, mean of image, prompt-text, reasoning and all tokens (Table 6 of ReLope).
Folds by exam for VMMU and by question for MMMU-Pro. No item of a test fold enters training or early stopping.
  python attn_probe_02_11.py <rp_dir> <states_dir> <out.json> [--hours 0.5]
"""
import argparse
import glob
import json
import os
import re
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def exam(s):
    m = re.match(r"^(.+?)_(\d+)_test_(\d+)_question_(\d+)_page_(\d+)", s)
    return f"{m[1]}_{m[3]}" if m else s


class AP(nn.Module):
    def __init__(s, d):
        super().__init__(); s.q = nn.Parameter(1e-3 * torch.randn(d)); s.d = d; s.mlp = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(s, x, m):
        w = ((x @ s.q) / s.d ** .5).masked_fill(~m, -1e9).softmax(1); return s.mlp((w[..., None] * x).sum(1)).squeeze(-1), w


def load(rp_dir, states_dir, smoke=False):
    rows = []
    for f in sorted(glob.glob(f"{rp_dir}/*/*.npz")):
        if f.endswith(".tmp.npz"):
            continue
        tag, name = f.split("/")[-2], os.path.basename(f)[:-4]; st = f"{states_dir}/{tag}/{name}.npz"
        if not os.path.exists(st):
            continue
        z = np.load(f); m = json.loads(str(np.load(st)["meta"])); rows.append(dict(sid=name, tag=tag, rp=z["rp"], kind=z["kind"], y=float(not m["correct"]), n_pre=m["n_pre"], end=m["pos"]["end"]))
    return rows


def feats(rows):
    F = {k: [] for k in ("pre", "end", "img", "txt", "rea", "all")}
    for r in rows:
        x = r["rp"].astype(np.float32) / 127; k = r["kind"]; z = np.zeros(x.shape[1], np.float32); mean = lambda m: x[m].mean(0) if m.any() else z
        F["pre"].append(x[r["n_pre"] - 1].copy()); F["end"].append(x[min(r["end"], len(x) - 1)].copy()); F["img"].append(mean(k == 1)); F["txt"].append(mean(k == 0)); F["rea"].append(mean(k == 2)); F["all"].append(x.mean(0))
    return {k: np.stack(v) for k, v in F.items()}


def fit_attn(rows, tr, te, kinds, dev, deadline, seed=0, ep=12, bs=8):
    torch.manual_seed(seed); rg = np.random.default_rng(seed); g = np.array([exam(rows[i]["sid"]) for i in tr]); u = np.unique(g); rg.shuffle(u); hold = np.isin(g, u[:max(1, len(u) // 10)]); fit, val = tr[~hold], tr[hold]; d = rows[0]["rp"].shape[1]
    sel = lambda r: r["rp"][np.isin(r["kind"], kinds)].astype(np.float32) / 127
    smp = np.concatenate([sel(rows[i])[::16] for i in fit[:300]]); mu, sd = torch.from_numpy(smp.mean(0)).to(dev), torch.from_numpy(smp.std(0) + 1e-5).to(dev)
    def batch(ids):
        xs = [sel(rows[i]) for i in ids]; T = max(len(x) for x in xs); X = np.zeros((len(xs), T, d), np.float32); M = np.zeros((len(xs), T), bool)
        for b, x in enumerate(xs):
            X[b, :len(x)] = x; M[b, :len(x)] = True
        return (torch.from_numpy(X).to(dev) - mu) / sd, torch.from_numpy(M).to(dev)
    @torch.no_grad()
    def pred(ids):
        m.eval(); o, sh = [], []
        order = sorted(ids, key=lambda i: len(rows[i]["rp"]))
        for i in range(0, len(order), bs):
            x, ms = batch(order[i:i + bs]); s, w = m(x, ms); o += s.cpu().tolist()
            for b, idx in enumerate(order[i:i + bs]):
                k = rows[idx]["kind"][np.isin(rows[idx]["kind"], kinds)]; wb = w[b][: len(k)].cpu().numpy(); sh.append([float(wb[k == c].sum()) for c in (0, 1, 2)])
        back = {j: v for j, v in zip(order, zip(o, sh))}; return np.array([back[j][0] for j in ids]), np.array([back[j][1] for j in ids])
    m = AP(d).to(dev); op = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=.01); best, bs_state, wait = -1, None, 0; ys = torch.tensor([r["y"] for r in rows], device=dev)
    for e in range(ep):
        m.train(); o = rg.permutation(fit); buckets = [sorted(o[i:i + bs * 20], key=lambda j: len(rows[j]["rp"])) for i in range(0, len(o), bs * 20)]
        for bk in buckets:
            for i in range(0, len(bk), bs):
                ids = bk[i:i + bs]; x, ms = batch(ids); s, _ = m(x, ms); loss = nn.functional.binary_cross_entropy_with_logits(s, ys[ids]); op.zero_grad(); loss.backward(); op.step()
        v = roc_auc_score(ys[val].cpu().numpy(), pred(val)[0]) if len(set(ys[val].cpu().tolist())) > 1 else .5
        if v > best + 1e-4:
            best, bs_state, wait = v, {k: t.cpu().clone() for k, t in m.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 4:
                break
        if time.time() > deadline:
            break
    m.load_state_dict(bs_state); s, sh = pred(te); return s, sh, best, e + 1


def main():
    ag = argparse.ArgumentParser(); ag.add_argument("rp"); ag.add_argument("states"); ag.add_argument("out"); ag.add_argument("--hours", type=float, default=.5); a = ag.parse_args()
    t0 = time.time(); rows = load(a.rp, a.states); y = np.array([r["y"] for r in rows]); dom = np.array(["M" if r["sid"].startswith("MMMUPro_") else "V" for r in rows]); g = np.array([exam(r["sid"]) for r in rows])
    fold = np.zeros(len(y), int); gid = np.unique(g, return_inverse=True)[1]
    for f, (_, va) in enumerate(GroupKFold(5).split(y, groups=np.random.default_rng(3407).permutation(gid.max() + 1)[gid])):
        fold[va] = f
    F = feats(rows); S = {}
    for k, X in F.items():
        s = np.zeros(len(y))
        for f in range(5):
            tr, te = fold != f, fold == f; s[te] = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=2000)).fit(X[tr], y[tr]).decision_function(X[te])
        S[k] = s
    dev = "cuda" if torch.cuda.is_available() else "cpu"; end_all = t0 + a.hours * 3600; share = {}
    for name, kinds, stop in (("attn_pre", [0, 1], t0 + .3 * a.hours * 3600), ("attn_all", [0, 1, 2], end_all)):  # the prompt-only model is much cheaper; each fold gets an equal share of what is left
        s = np.full(len(y), np.nan); sh = np.full((len(y), 3), np.nan); log = []
        for f in range(5):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]; s[te], sh[te], b, e = fit_attn(rows, tr, te, kinds, dev, time.time() + max(60, (stop - time.time()) / (5 - f))); log.append([round(b, 3), e]); print(name, f, b, e, round((time.time() - t0) / 60, 1), flush=True)
        S[name] = s; share[name] = {"mean_share_text_image_reasoning": np.nanmean(sh, 0).tolist(), "log": log}
    res = {"n": len(y), "n_M": int((dom == "M").sum()), "n_V": int((dom == "V").sum()), "auroc": {}, "attention": share}
    for k, s in S.items():
        ok = ~np.isnan(s); res["auroc"][k] = {d: float(roc_auc_score(y[ok & (dom == d)], s[ok & (dom == d)])) if (ok & (dom == d)).sum() > 20 else None for d in "MV"}
    json.dump(res, open(a.out, "w"), indent=1); np.savez(a.out + ".scores.npz", sid=np.array([r["sid"] for r in rows]), tag=np.array([r["tag"] for r in rows]), y=y, fold=fold, **S); print(json.dumps(res["auroc"]), flush=True)


if __name__ == "__main__":
    main()
