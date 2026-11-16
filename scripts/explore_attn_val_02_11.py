"""Attention probe under the benchmark rule: fit on Train rows only, read Val rows that have token states. Development data only; decides whether the tool earns the extra read of token states."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import attn_probe_02_11 as A  # noqa: E402
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.thesis import bench  # noqa: E402

torch.set_num_threads(8)
PD = R / "results/thesis/viega/probe"; CACHE = R / "results/thesis/viega/cache_02_11"
rows = A.load(str(PD / "states_g_rp"), str(PD / "states_g")); sp = bench.load_split(); part = np.array([sp[r["sid"]] for r in rows]); y = np.array([r["y"] for r in rows]); tr, va = np.where(part == "train")[0], np.where(part == "val")[0]; print(len(tr), len(va), y[va].mean(), flush=True)
F = A.feats(rows); out = {}
for k, X in F.items():
    out[k] = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=2000)).fit(X[tr], y[tr]).decision_function(X[va]); print(k, round(auc(y[va], out[k]), 3), flush=True)
for seed in (0, 1, 2):
    s, sh, b, e = A.fit_attn(rows, tr, va, [0, 1, 2], "cpu", 10 ** 12, seed=seed); out[f"attn{seed}"] = s; print("attn", seed, round(auc(y[va], s), 3), "holdout", round(b, 3), "epochs", e, sh.mean(0).round(3), flush=True)
    np.savez(CACHE / "attn_val.npz", sid=np.array([rows[i]["sid"] for i in va]), y=y[va], **out)
z = lambda s: (s - s.mean()) / s.std(); ens = sum(z(out[f"attn{i}"]) for i in range(3)); out["attn"] = ens; print("attn ensemble", round(auc(y[va], ens), 3)); np.savez(CACHE / "attn_val.npz", sid=np.array([rows[i]["sid"] for i in va]), y=y[va], **out)
