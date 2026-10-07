"""ViEGA final (frozen before MMMU-Pro full run): V1 risk model + guarantee mode calibrated on out-of-fold risks.

fit  : out-of-fold (5-fold) risk on VMMU minus T -> guarantee thresholds for max kept-error in {10,15,20,25}%, delta=0.05
       -> results/thesis/viega/viega_final.json
test : apply to held-out T (and to MMMU-Pro M when its runs exist) -> results/thesis/tables/viega/final_guarantee.md
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths, viega  # noqa: E402

OUT = paths.RESULTS_DIR / "viega" / "viega_final.json"
TARGETS = (0.10, 0.15, 0.20, 0.25)


def gt_errors():
    return {r["sample_id"] for r in csv.DictReader(open(paths.RESULTS_DIR / "tables" / "benchmark_audit" / "human_verify_high_confidence.csv",
                                                        encoding="utf-8-sig")) if r["human_agrees"].strip().upper() == "Y"}


def frame(a0, strong, ids):
    it = data.load_items(ids, with_images=False)
    X = np.array([viega.signals(a0[i], it[i].instruction, it[i].subject) for i in ids])
    return X, np.array([not data.is_correct(a0[i]) for i in ids]), np.array([bool(data.is_correct(strong[i])) for i in ids])


def fit():
    base, gem = data.load_predictions(paths.BASELINE_THINKING_PREDICTIONS), data.load_predictions(paths.GEMINI_FLASH_PREDICTIONS)
    test = {r["sample_id"] for r in data.read_set("T")}
    ids = sorted(i for i in base if i not in gt_errors() and i not in test and i in gem)
    X, wrong, _ = frame(base, gem, ids)
    oof = np.zeros(len(ids))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=3407).split(X, wrong):
        oof[te] = LogisticRegression(max_iter=3000).fit(X[tr], wrong[tr]).predict_proba(X[te])[:, 1]
    final = {"router": viega.load(paths.RESULTS_DIR / "viega" / "router_v1.json"),
             "guarantees": {f"{e:.2f}": viega.calibrate_guarantee(oof, wrong, e) for e in TARGETS},
             "note": "risk = router_v1 (fit on VMMU minus T); guarantee thresholds calibrated on 5-fold out-of-fold risks of the same items"}
    OUT.write_text(json.dumps(final, indent=1), encoding="utf-8")
    print(f"frozen -> {OUT}")


def test():
    final = json.loads(OUT.read_text(encoding="utf-8"))
    bad = gt_errors()
    sets = [("T — held-out VMMU", paths.RUNS_DIR / "E3/thinking/C0/predictions.jsonl", paths.GEMINI_FLASH_PREDICTIONS),
            ("M — MMMU-Pro (distribution shift: guarantee not formally valid)", paths.RUNS_DIR / "E4/thinking/C0/predictions.jsonl",
             paths.RUNS_DIR / "E4/gemini_flash/C0/predictions.jsonl")]
    lines = ["# ViEGA final — guarantee mode (kept answers' error ≤ target with 95% confidence)", ""]
    for name, a0p, sp in sets:
        if not a0p.exists() or not Path(sp).exists():
            continue
        a0, strong = data.load_predictions(a0p), data.load_predictions(sp)
        ids = sorted(i for i in a0 if i not in bad and i in strong)
        X, wrong, g = frame(a0, strong, ids)
        r = viega.risk(final["router"], X)
        lines += [f"## {name} (n={len(ids)}; Qwen alone {1 - wrong.mean():.3f}, strong model alone {g.mean():.3f})", "",
                  "| target: kept error ≤ | kept by ViEGA (no API cost) | actual error of kept | target met? | overall accuracy |",
                  "|---|---|---|---|---|"]
        for key, G in final["guarantees"].items():
            k = viega.keep_mask(G, r)
            err = wrong[k].mean() if k.any() else 0.0
            lines.append(f"| {float(key):.0%} | {k.mean():.1%} | {err:.3f} | {'yes' if err <= float(key) else 'NO'} | "
                         f"{np.where(k, ~wrong, g).mean():.3f} |")
        lines.append("")
    dst = paths.RESULTS_DIR / "tables" / "viega" / "final_guarantee.md"
    dst.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    {"fit": fit, "test": test}[sys.argv[1]]()
