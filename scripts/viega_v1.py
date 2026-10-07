"""Fit + freeze ViEGA V1 on VMMU minus T (`fit`), then score it once on held-out T (`test`).

python scripts/viega_v1.py fit    -> results/thesis/viega/router_v1.json (commit it BEFORE running `test`)
python scripts/viega_v1.py test   -> results/thesis/tables/viega/v1_test_T.md
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths, viega  # noqa: E402

ROUTER = paths.RESULTS_DIR / "viega" / "router_v1.json"


def gt_errors() -> set:
    return {r["sample_id"] for r in csv.DictReader(open(paths.RESULTS_DIR / "tables" / "benchmark_audit" / "human_verify_high_confidence.csv",
                                                        encoding="utf-8-sig")) if r["human_agrees"].strip().upper() == "Y"}


def matrix(records: dict, ids: list) -> np.ndarray:
    items = data.load_items(ids, with_images=False)
    return np.array([viega.signals(records[i], items[i].instruction, items[i].subject) for i in ids])


def fit() -> None:
    base = data.load_predictions(paths.BASELINE_THINKING_PREDICTIONS)
    test = {r["sample_id"] for r in data.read_set("T")}
    ids = sorted(i for i in base if i not in test and i not in gt_errors())
    X = matrix(base, ids)
    wrong = np.array([not data.is_correct(base[i]) for i in ids])
    router = viega.fit(X, wrong)
    viega.save(router, ROUTER)
    print(f"router fitted on {len(ids)} items (VMMU minus T minus GT errors) -> {ROUTER}")


def test() -> None:
    router = viega.load(ROUTER)
    a0 = data.load_predictions(paths.RUNS_DIR / "E3" / "thinking" / "C0" / "predictions.jsonl")
    gem = data.load_predictions(paths.GEMINI_FLASH_PREDICTIONS)
    ids = sorted(i for i in a0 if i not in gt_errors())
    X = matrix(a0, ids)
    q = np.array([bool(a0[i]["is_correct"]) for i in ids])
    g = np.array([data.is_correct(gem[i]) for i in ids])
    ex = X[:, viega.FEATURES.index("exhausted")] == 1
    rng = np.random.default_rng(3407)
    lines = [f"# ViEGA V1 on held-out T (n={len(ids)}), router frozen in {ROUTER.name}", "",
             f"A0 (Qwen alone) {q.mean():.3f} · Gemini alone {g.mean():.3f} · V0 (escalate if exhausted, {ex.mean():.0%}) {np.where(ex, g, q).mean():.3f}", "",
             "| budget | escalated on T | V1 accuracy | random escalation (same rate) | vs A0 (McNemar) |", "|---|---|---|---|---|"]
    for b in viega.BUDGETS:
        e = viega.escalate(router, X, b)
        v = np.where(e, g, q)
        rnd = np.mean([np.where(rng.random(len(ids)) < e.mean(), g, q).mean() for _ in range(1000)])
        gain, loss = int((v & ~q).sum()), int((q & ~v).sum())
        p = binomtest(gain, gain + loss).pvalue if gain + loss else 1.0
        lines.append(f"| {b:.0%} | {e.mean():.1%} | {v.mean():.3f} | {rnd:.3f} | +{gain}/−{loss}, p={p:.2g} |")
    out = paths.RESULTS_DIR / "tables" / "viega" / "v1_test_T.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    {"fit": fit, "test": test}[sys.argv[1]]()
