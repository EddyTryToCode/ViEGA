"""ViEGA-U: training-free, model- and dataset-agnostic self-assessment with a dynamic threshold.

Score   s_t = percentile rank of the model's thinking-token count among the last W items of the stream (no training, no
          benchmark-specific parameters; works on any reasoning model that reports thinking tokens).
Budget  escalate iff s_t >= 1 - b (dynamic quantile threshold).
Target  keep iff s_t <= q_t; q_t is updated online by Adaptive Conformal Inference (Gibbs & Candès, arXiv:2106.00170):
        on each AUDITED kept item (a random fraction `audit` is checked by a human / stronger model),
        q <- q + gamma * (eps - wrong). Long-run error on kept items tracks eps under arbitrary distribution shift.
Simulation over random stream orders; ground truth stands in for the audit feedback; scoring always uses ground truth.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths  # noqa: E402


def thinking_tokens(r, model):
    f = lambda k: float(r.get(k) or 0)
    return f("completion_tokens") if model == "qwen" else max(0.0, f("total_tokens") - f("prompt_tokens") - f("completion_tokens"))


def stream(model, bench):
    bad = {r["sample_id"] for r in csv.DictReader(open(paths.RESULTS_DIR / "tables/benchmark_audit/human_verify_high_confidence.csv",
                                                       encoding="utf-8-sig")) if r["human_agrees"].strip().upper() == "Y"}
    if bench == "VMMU":
        P = data.load_predictions(paths.BASELINE_THINKING_PREDICTIONS if model == "qwen" else paths.GEMINI_FLASH_PREDICTIONS)
        ids = [i for i in P if i not in bad]
    else:
        P = data.load_predictions(paths.RUNS_DIR / ("E4/thinking/C0" if model == "qwen" else "E4/gemini_flash/C0") / "predictions.jsonl")
        ids = list(P) if model == "qwen" else sorted({r["sample_id"] for r in data.read_set("M")} | {r["sample_id"] for r in data.read_set("MC")})
        ids = [i for i in ids if i in P]
    return np.array([thinking_tokens(P[i], model) for i in ids]), np.array([not data.is_correct(P[i]) for i in ids])


def run(tok, wrong, eps, audit=0.2, gamma=0.02, W=200, seed=0):
    rng = np.random.default_rng(seed)
    o = rng.permutation(len(tok)); tok, wrong = tok[o], wrong[o]
    q, keep = 0.5, np.zeros(len(tok), bool)
    for t in range(len(tok)):
        hist = tok[max(0, t - W):t]
        s = (hist < tok[t]).mean() + 0.5 * (hist == tok[t]).mean() if len(hist) else 0.5
        keep[t] = s <= q
        if keep[t] and rng.random() < audit:
            q = float(np.clip(q + gamma * (eps - wrong[t]), 0.0, 1.0))
    burn = slice(min(200, len(tok) // 5), None)
    return keep[burn], wrong[burn]


def main():
    lines = ["# ViEGA-U — training-free dynamic threshold (rank of thinking tokens + adaptive conformal), 5 random orders", "",
             "| model · benchmark | answering all: accuracy | target error on kept answers | kept (coverage) | actual error on kept | accuracy on kept |",
             "|---|---|---|---|---|---|"]
    for model, bench, targets in (("qwen", "VMMU", (0.15, 0.20)), ("qwen", "MMMU-Pro", (0.20, 0.30)),
                                  ("gemini", "VMMU", (0.03, 0.05)), ("gemini", "MMMU-Pro", (0.10, 0.15))):
        tok, wrong = stream(model, bench)
        for eps in targets:
            cov, err = [], []
            for s in range(5):
                k, w = run(tok, wrong, eps, seed=s)
                cov.append(k.mean()); err.append(w[k].mean() if k.any() else 0.0)
            lines.append(f"| {model} · {bench} (n={len(tok)}) | {1 - wrong.mean():.3f} | ≤ {eps:.0%} | {np.mean(cov):.0%} | "
                         f"{np.mean(err):.3f} ± {np.std(err):.3f} {'✓' if np.mean(err) <= eps + 0.01 else '✗'} | {1 - np.mean(err):.3f} |")
    out = paths.RESULTS_DIR / "tables/viega/viega_universal.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
