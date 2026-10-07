"""MMMU-Pro full run (one shot). Pre-registered in docs/mmmu_pro_prereg.md before any MF result exists.

  split   : fix the calibration set MC (300 random items of MF, seed 3407) -> sets/MC.csv           [before the run]
  select  : after Qwen A0 on MF: Gemini call set MG = MC ∪ top-55% risk items under each frozen ranker
            (V1, V2-frozen, reasoning length), minus items that already have a Gemini answer -> sets/MG.csv
  analyze : budget curves on the 1,430 test items, guarantee recalibration on MC -> tables/viega/mmmu_pro_full.md
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths, viega  # noqa: E402

TOP, BUDGETS, TARGETS = 0.55, (0.10, 0.20, 0.30, 0.40, 0.50), (0.20, 0.25, 0.30)
A0 = paths.RUNS_DIR / "E4/thinking/C0/predictions.jsonl"
GEM = paths.RUNS_DIR / "E4/gemini_flash/C0/predictions.jsonl"


def rankers():
    hist = json.loads((paths.RESULTS_DIR / "viega/router_v2_history.json").read_text(encoding="utf-8"))
    v2 = {"features": viega.FEATURES, "coef": hist[-1]["coef"], "intercept": hist[-1]["intercept"]}
    v1 = viega.load(paths.RESULTS_DIR / "viega/router_v1.json")
    return {"V1": lambda X: viega.risk(v1, X), "V2": lambda X: viega.risk(v2, X), "length": lambda X: X[:, 0]}


def features(a0, ids):
    it = data.load_items(ids, with_images=False)
    return np.array([viega.signals(a0[i], it[i].instruction, it[i].subject) for i in ids])


def split():
    mf = [r["sample_id"] for r in data.read_set("MF")]
    mc = set(random.Random(3407).sample(sorted(mf), 300))
    data.write_set([dict(r, set="MC") for r in data.read_set("MF") if r["sample_id"] in mc], paths.SETS_DIR / "MC.csv")
    print("MC", len(mc))


def select():
    a0 = data.load_predictions(A0)
    mf = [r["sample_id"] for r in data.read_set("MF")]
    missing = [i for i in mf if i not in a0]
    if missing:
        raise SystemExit(f"Qwen A0 missing for {len(missing)} MF items — run select after the GPU job")
    X = features(a0, mf)
    chosen = {r["sample_id"] for r in data.read_set("MC")}
    for name, f in rankers().items():
        r = f(X)
        chosen |= {mf[k] for k in np.argsort(-r, kind="stable")[: int(np.ceil(TOP * len(mf)))]}
    have = set(data.load_predictions(GEM)) if GEM.exists() else set()
    todo = sorted(chosen - have)
    data.write_set([dict(r, set="MG") for r in data.read_set("MF") if r["sample_id"] in set(todo)], paths.SETS_DIR / "MG.csv")
    print(f"Gemini call set MG: {len(todo)} new calls (union {len(chosen)}, already answered {len(chosen & have)}); "
          f"est. cost ${len(todo) * 0.0045:.2f}")


def analyze():
    from scipy.stats import beta  # noqa: F401  (used inside viega.calibrate_guarantee)
    a0, gem = data.load_predictions(A0), data.load_predictions(GEM)
    mf = [r["sample_id"] for r in data.read_set("MF")]
    mc = {r["sample_id"] for r in data.read_set("MC")}
    test = [i for i in mf if i not in mc]
    Xt, Xc = features(a0, test), features(a0, sorted(mc))
    qt = np.array([data.is_correct(a0[i]) for i in test])
    gc = np.array([data.is_correct(gem[i]) for i in sorted(mc)])
    qc = np.array([data.is_correct(a0[i]) for i in sorted(mc)])
    g_hat = gc.mean()
    rng = np.random.default_rng(3407)
    lines = [f"# MMMU-Pro full — one-shot evaluation (pre-registered: docs/mmmu_pro_prereg.md)", "",
             f"MF = {len(mf)} items · calibration MC = {len(mc)} · test = {len(test)}. Qwen-Thinking on test: {qt.mean():.3f}; "
             f"Gemini (estimated on the random MC items): {g_hat:.3f}.", "",
             "## Budget mode (frozen rankers, no MMMU-Pro data used)", "",
             "| escalate | V1 (VMMU, GT) | V2 (VMMU, no GT) | length only | random (expected) | V1 − random, 95% bootstrap CI |",
             "|---|---|---|---|---|---|"]
    R = {n: f(Xt) for n, f in rankers().items()}
    for b in BUDGETS:
        k = int(round(b * len(test)))
        acc = {}
        for n, r in R.items():
            esc = np.zeros(len(test), bool); esc[np.argsort(-r, kind="stable")[:k]] = True
            if any(test[j] not in gem for j in np.where(esc)[0]):
                acc[n] = float("nan"); continue
            acc[n] = np.where(esc, [data.is_correct(gem[test[j]]) if esc[j] else False for j in range(len(test))], qt).mean()
            if n == "V1":
                gv = np.array([data.is_correct(gem[test[j]]) if esc[j] else qt[j] for j in range(len(test))], dtype=float)
        rnd = qt.mean() + b * (g_hat - qt.mean())
        boots = []
        for _ in range(2000):
            ix = rng.integers(0, len(test), len(test)); jx = rng.integers(0, len(gc), len(gc))
            boots.append(gv[ix].mean() - (qt[ix].mean() + b * (gc[jx].mean() - qt[ix].mean())))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        lines.append(f"| {b:.0%} | {acc['V1']:.3f} | {acc['V2']:.3f} | {acc['length']:.3f} | {rnd:.3f} | "
                     f"{acc['V1'] - rnd:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    final = json.loads((paths.RESULTS_DIR / "viega/viega_final.json").read_text(encoding="utf-8"))
    v1 = final["router"]
    rc, rt = viega.risk(v1, Xc), viega.risk(v1, Xt)
    disagree_c = np.array([viega._norm(a0[i]["parsed_answer"]) != viega._norm(gem[i]["parsed_answer"]) for i in sorted(mc)])
    lines += ["", "## Guarantee mode on the 1,430 test items (kept answers' error ≤ target, 95%)", "",
              "| target | VMMU thresholds (no recalibration) | recalibrated on MC with GT | recalibrated on MC, GT-free (Gemini disagreement) |",
              "|---|---|---|---|"]
    for e in TARGETS:
        cells = []
        g_vmmu = final["guarantees"].get(f"{e:.2f}")  # frozen VMMU thresholds exist for 10–25% only
        g_gt = viega.calibrate_guarantee(rc, ~qc, e)
        g_free = viega.calibrate_guarantee(rc, disagree_c, e)
        for G in (g_vmmu, g_gt, g_free):
            if G is None:
                cells.append("—"); continue
            k = viega.keep_mask(G, rt)
            err = (~qt[k]).mean() if k.any() else 0.0
            cells.append(f"kept {k.mean():.0%}, error {err:.3f} {'✓' if err <= e else '✗'}")
        lines.append(f"| {e:.0%} | " + " | ".join(cells) + " |")
    out = paths.RESULTS_DIR / "tables/viega/mmmu_pro_full.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    {"split": split, "select": select, "analyze": analyze}[sys.argv[1]]()
