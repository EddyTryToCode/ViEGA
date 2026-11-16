"""One benchmark for every method of the thesis (docs/benchmark_02_11.md). One fixed split by exam, one set of metrics, the same rows for every method.
Fit on train, choose on val, score test once. A VMMU exam or an MMMU-Pro question never crosses a split.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from sklearn.metrics import roc_auc_score

from . import paths

SPLIT_FILE = paths.SETS_DIR / "bench_02_11.json"; COVER = (.5, .7, .9)


def exam(s: str) -> str:
    """Subject and test number for VMMU; the item itself for other sets, which have no exam structure."""
    m = re.match(r"^(.+?)_(\d+)_test_(\d+)_question_(\d+)_page_(\d+)", s)
    return f"{m[1]}_{m[3]}" if m else s


def _u(text: str) -> float:
    return int(hashlib.sha256(("bench02" + text).encode()).hexdigest(), 16) % 100000 / 100000


def assign(vmmu_all, used: Dict[str, set], e12, mmmu_pilot, mmmu_held, held_in_sweep, exams_v) -> Dict[str, str]:
    """VMMU: 40% of exams are test, 24% val, 36% train. Test holds only never-traced items with even sha256(ID). Items already used that sit in a test exam are dropped.
    X was selected for running out of budget, so it only trains. The failure set F is never used. MMMU-Pro: pilot and the items of the layer sweep train; the other held-out items go 500 test, 300 val, 130 train."""
    table: Dict[str, str] = {}
    for s in vmmu_all:
        u = _u("exam" + exam(s)); part = "test" if u < .4 else ("val" if u < .64 else "train")
        even = not any(s in used[k] for k in used) and int(hashlib.sha256(s.encode()).hexdigest(), 16) % 2 == 0
        if s in used["F"] and not any(s in used[k] for k in "HTX"):
            continue
        if even:
            if part == "test":
                table[s] = "test_vi"
        elif s in used["H"] or s in used["T"] or s in e12:
            table[s] = part if part != "test" else "drop"
        elif s in used["X"]:
            table[s] = "train" if part == "train" else "drop"
    for s in mmmu_pilot:
        table[s] = "train"
    for s in held_in_sweep:
        table[s] = "train"
    rest = sorted((s for s in mmmu_held if s not in set(held_in_sweep)), key=lambda s: _u("mmmu" + s))
    for i, s in enumerate(rest):
        table[s] = "test_mmmu" if i < 500 else ("val" if i < 800 else "train")
    for s in exams_v:
        table[s] = "test_en"
    return table


def load_split() -> Dict[str, str]:
    return json.loads(Path(SPLIT_FILE).read_text())


def _rank_auc(y, s):
    return float(roc_auc_score(y, s)) if 0 < np.sum(y) < len(y) else float("nan")


def aurc(y, risk) -> float:
    """Area under the risk-coverage curve: answer the lowest-risk questions first. Lower is better."""
    o = np.argsort(risk, kind="mergesort"); e = np.cumsum(np.asarray(y)[o]); return float(np.mean(e / np.arange(1, len(y) + 1)))


def acc_at(y, risk, c) -> float:
    o = np.argsort(risk, kind="mergesort"); return float(1 - np.mean(np.asarray(y)[o[: max(1, int(c * len(y)))]]))


def ece(y, p, bins=15) -> float:
    e = np.linspace(0, 1, bins + 1); i = np.clip(np.digitize(p, e) - 1, 0, bins - 1); return float(sum((i == b).mean() * abs(np.mean(np.asarray(y)[i == b]) - np.mean(np.asarray(p)[i == b])) for b in range(bins) if (i == b).any()))


def nll(y, p) -> float:
    p = np.clip(p, 1e-4, 1 - 1e-4); y = np.asarray(y); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def metrics(y, risk, prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    """The standard row. risk: higher means more likely wrong. prob: calibrated P(wrong), when the method gives one."""
    y = np.asarray(y, float); risk = np.asarray(risk, float); o = dict(n=len(y), error=float(y.mean()), auroc=_rank_auc(y, risk), aurc=aurc(y, risk), **{f"acc@{int(c * 100)}": acc_at(y, risk, c) for c in COVER})
    if prob is not None:
        o.update(ece=ece(y, prob), nll=nll(y, prob), brier=float(np.mean((np.asarray(prob) - y) ** 2)))
    return o


def boot_diff(fn, groups, B=2000, seed=3407):
    """Percentile interval of fn(idx) from resampling exams."""
    u = np.unique(groups); pos = {x: np.where(groups == x)[0] for x in u}; r = np.random.default_rng(seed); v = []
    for _ in range(B):
        x = fn(np.concatenate([pos[g] for g in r.choice(u, len(u))]))
        if np.isfinite(x):
            v.append(x)
    return np.percentile(v, [2.5, 97.5]), np.array(v)
