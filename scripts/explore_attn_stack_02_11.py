"""Does the token-level reading add to the agent? Out-of-fold token scores on Train fit the head with the agent's tools; Val rows with token states judge. Development data only."""
import sys
from pathlib import Path

import numpy as np
import torch

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import attn_probe_02_11 as A  # noqa: E402
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.thesis import bench  # noqa: E402

torch.set_num_threads(10)
PD = R / "results/thesis/viega/probe"; CACHE = R / "results/thesis/viega/cache_02_11"
rows = A.load(str(PD / "states_g_rp"), str(PD / "states_g")); sp = bench.load_split(); part = np.array([sp[r["sid"]] for r in rows]); y = np.array([r["y"] for r in rows]); tr, va = np.where(part == "train")[0], np.where(part == "val")[0]; F = A.feats(rows); g = np.unique([A.exam(r["sid"]) for r in rows], return_inverse=True)[1]; folds = list(GroupKFold(5).split(tr, groups=np.random.default_rng(3407).permutation(g.max() + 1)[g[tr]]))
S = {k: np.full(len(y), np.nan) for k in ("rea", "all", "attn")}
for k in ("rea", "all"):
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=2000))
    for a, b in folds:
        S[k][tr[b]] = mk().fit(F[k][tr[a]], y[tr[a]]).decision_function(F[k][tr[b]])
    S[k][va] = mk().fit(F[k][tr], y[tr]).decision_function(F[k][va])
np.savez(CACHE / "attn_stack.npz", sid=np.array([r["sid"] for r in rows]), part=part, y=y, **S); print("linear done", flush=True)
for f, (a, b) in enumerate(folds):
    S["attn"][tr[b]] = A.fit_attn(rows, tr[a], tr[b], [0, 1, 2], "cpu", 10 ** 12, seed=f)[0]; print("fold", f, flush=True); np.savez(CACHE / "attn_stack.npz", sid=np.array([r["sid"] for r in rows]), part=part, y=y, **S)
S["attn"][va] = A.fit_attn(rows, tr, va, [0, 1, 2], "cpu", 10 ** 12, seed=9)[0]; np.savez(CACHE / "attn_stack.npz", sid=np.array([r["sid"] for r in rows]), part=part, y=y, **S); print("done", flush=True)
