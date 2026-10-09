"""EXPLORATORY follow-ups to the probe night (not pre-registered; the 1,330 held-out items were already scored once).

  A. Robustness of H1/H2: excluding budget-exhausted traces / non-letter parsed answers; CV-seed variation.
  B. Learning curve: how many in-domain (MMMU-Pro pilot) labelled items does the probe need (with / without VMMU H+X)?
  C. Guarantee mode with the probe as risk score: SGR threshold calibrated on the pilot (out-of-fold risks),
     realised error / coverage on the held-out items; risk-coverage summary vs p_after.
  D. Combination: logistic on [probe@end, p_after, log thinking length], fitted on pilot out-of-fold scores.
Usage: python scripts/analyze_probe_extra.py [--out results/thesis/tables/viega/probe_extra.md]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.thesis import data, paths, viega  # noqa: E402
import analyze_probe as AP  # noqa: E402

LAYER = {"pre": 28, "end": 16}  # chosen by CV in the pre-registered run (primary training)


def probe(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def pick_C(X, y, seed=0, folds=5):
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    best = (-1, None)
    for C in AP.CS:
        sc = [AP.auroc(y[va], probe(C).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]) for tr, va in skf.split(X, y)]
        best = max(best, (float(np.mean(sc)), C))
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(paths.TABLES_DIR / "viega" / "probe_extra.md"))
    a = ap.parse_args()
    sd = str(AP.PD / "states")
    heldout, pilot = AP.ids_file("mmmu_heldout_ids.txt"), AP.ids_file("mmmu_pilot_ids.txt")
    mm, pH, pX = AP.preds("E4/thinking/C0"), AP.preds("E1/thinking/C0"), AP.preds("E5/thinking/C0")
    lp = json.load(open(AP.V / "logprob_pilot" / "lp_heldout.json"))
    lpm = json.load(open(AP.V / "logprob_pilot" / "lp_M.json"))
    st_mm = AP.load_states(sd, "E4/thinking/C0", pilot + heldout)
    st_h = AP.load_states(sd, "E1/thinking/C0", list(pH))
    st_x = AP.load_states(sd, "E5/thinking/C0", list(pX))
    li = {p: st_mm[pilot[0]][2]["layers"].index(LAYER[p]) for p in LAYER}

    def X(st, ids, pos):
        return np.stack([st[s][0][AP.POS.index(pos), li[pos]] for s in ids])

    test = [s for s in heldout if s in st_mm and s in lp]
    y = np.array([not mm[s]["is_correct"] for s in test])
    vm_ids = list(st_h) + list(st_x)
    Xvm = {p: np.concatenate([X(st_h, list(st_h), p), X(st_x, list(st_x), p)]) for p in LAYER}
    yvm = np.array([not pH[s]["is_correct"] for s in st_h] + [not pX[s]["is_correct"] for s in st_x])
    Xp = {p: X(st_mm, pilot, p) for p in LAYER}
    yp = np.array([not mm[s]["is_correct"] for s in pilot])
    Xt = {p: X(st_mm, test, p) for p in LAYER}
    L = ["# Probe night — EXPLORATORY follow-ups (not pre-registered)", "",
         "Held-out labels were already used once for the pre-registered scoring; everything below is exploratory. "
         f"Layers fixed to those chosen by CV in the pre-registered run (pre: {LAYER['pre']}, end: {LAYER['end']}).", ""]

    # primary-training probes (same recipe as pre-registered, fixed layer)
    full = {}
    for p in LAYER:
        Xtr, ytr = np.concatenate([Xp[p], Xvm[p]]), np.concatenate([yp, yvm])
        C = pick_C(Xtr, ytr)
        full[p] = probe(C).fit(Xtr, ytr).predict_proba(Xt[p])[:, 1]
    pa = np.array([1 - lp[s]["p_after"] for s in test]); pdir = np.array([1 - lp[s]["p_direct"] for s in test])
    tok = np.array([mm[s]["completion_tokens"] for s in test], float)

    # ---------- A. robustness
    letter = np.array([viega._norm(mm[s].get("parsed_answer")).strip("{} ") in list("ABCDEFGHIJ") for s in test])
    exhausted = np.array([mm[s]["completion_tokens"] >= 16384 or bool(mm[s].get("truncated")) for s in test])
    L += ["## A. Robustness", "", "| subset | n | wrong % | probe@end | p_after | diff | probe@pre | p_direct |", "|---|---|---|---|---|---|---|---|"]
    for name, m in (("all held-out", np.ones(len(test), bool)), ("excl. budget-exhausted", ~exhausted),
                    ("excl. non-letter parsed answers", letter), ("excl. both", letter & ~exhausted)):
        yy = y[m]
        L.append(f"| {name} | {m.sum()} | {yy.mean():.1%} | {AP.auroc(yy, full['end'][m]):.3f} | {AP.auroc(yy, pa[m]):.3f} | "
                 f"{AP.auroc(yy, full['end'][m]) - AP.auroc(yy, pa[m]):+.3f} | {AP.auroc(yy, full['pre'][m]):.3f} | {AP.auroc(yy, pdir[m]):.3f} |")
    seeds = {p: [] for p in LAYER}
    for sdv in range(1, 6):
        for p in LAYER:
            Xtr, ytr = np.concatenate([Xp[p], Xvm[p]]), np.concatenate([yp, yvm])
            seeds[p].append(AP.auroc(y, probe(pick_C(Xtr, ytr, seed=sdv)).fit(Xtr, ytr).predict_proba(Xt[p])[:, 1]))
    L += ["", "CV-seed variation (C re-chosen with 5 different fold splits): " +
          "; ".join(f"probe@{p} AUROC {min(v):.3f}–{max(v):.3f}" for p, v in seeds.items())]

    # ---------- B. learning curve
    rng = np.random.default_rng(7)
    L += ["", "## B. How many in-domain labelled items does the probe need? (10 random draws of the pilot each)", "",
          "| pilot items | probe@pre, pilot only | probe@pre, + VMMU H+X | probe@end, pilot only | probe@end, + VMMU H+X |", "|---|---|---|---|---|"]
    for n in (0, 50, 100, 200, 400):
        cells = []
        for p in ("pre", "end"):
            for with_vm in (False, True):
                if n == 0 and not with_vm:
                    cells.append("—"); continue
                vals = []
                for _ in range(1 if n in (0, 400) else 10):
                    idx = rng.choice(len(pilot), n, replace=False) if n < 400 else np.arange(400)
                    Xtr = np.concatenate([Xp[p][idx]] + ([Xvm[p]] if with_vm else []))
                    ytr = np.concatenate([yp[idx]] + ([yvm] if with_vm else []))
                    C = pick_C(Xtr, ytr, folds=3)
                    vals.append(AP.auroc(y, probe(C).fit(Xtr, ytr).predict_proba(Xt[p])[:, 1]))
                cells.append(f"{np.mean(vals):.3f}" + (f" ± {np.std(vals):.3f}" if len(vals) > 1 else ""))
        L.append(f"| {n} | " + " | ".join(cells) + " |")

    # ---------- out-of-fold pilot risks (for C and D): probe trained on (other pilot folds + VMMU)
    oof = {p: np.zeros(len(pilot)) for p in LAYER}
    skf = StratifiedKFold(5, shuffle=True, random_state=11)
    for p in LAYER:
        for tr, va in skf.split(Xp[p], yp):
            Xtr, ytr = np.concatenate([Xp[p][tr], Xvm[p]]), np.concatenate([yp[tr], yvm])
            oof[p][va] = probe(pick_C(Xtr, ytr, folds=3)).fit(Xtr, ytr).predict_proba(Xp[p][va])[:, 1]
    pa_pil = np.array([1 - lpm[s]["p_after"] for s in pilot]); tok_pil = np.array([mm[s]["completion_tokens"] for s in pilot], float)

    # ---------- C. guarantee mode (SGR, Geifman & El-Yaniv 2017), calibrated on the pilot
    L += ["", "## C. Guarantee mode: keep Qwen's answer only below a risk threshold calibrated on the 400 pilot items "
          "(SGR, δ = 0.05); escalate the rest", "",
          f"Qwen error on held-out without ViEGA: {y.mean():.1%}.", "",
          "| risk score | target max error | held-out coverage (kept) | held-out error on kept | target met |", "|---|---|---|---|---|"]
    scores = {"probe@end": (oof["end"], full["end"]), "probe@pre (before generation)": (oof["pre"], full["pre"]),
              "p_after": (pa_pil, pa), "thinking length": (tok_pil, tok)}
    for name, (cal, tst) in scores.items():
        for e in (0.20, 0.25, 0.30):
            g = viega.calibrate_guarantee(cal, yp, e, 0.05)
            k = viega.keep_mask(g, tst)
            err = y[k].mean() if k.any() else float("nan")
            L.append(f"| {name} | {e:.0%} | {k.mean():.1%} | {err:.1%} | {'yes' if k.any() and err <= e else ('no' if k.any() else '—')} |")
    L += ["", "| risk score | acc. of most-confident 50% | 70% | 90% | AURC (lower better) |", "|---|---|---|---|---|"]
    for name, (_, tst) in scores.items():
        o = np.argsort(tst, kind="stable"); c = 1 - y[o]
        accs = [c[: int(f * len(c))].mean() for f in (0.5, 0.7, 0.9)]
        aurc = float(np.mean([1 - c[:k].mean() for k in range(1, len(c) + 1)]))
        L.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in accs) + f" | {aurc:.3f} |")

    # ---------- D. combination fitted on pilot out-of-fold scores
    def feats(pe, pr, t):
        return np.column_stack([pe, pr, np.log1p(t)])
    comb = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(feats(oof["end"], pa_pil, tok_pil), yp)
    sc = comb.predict_proba(feats(full["end"], pa, tok))[:, 1]
    idx = AP.boot_idx(len(test))
    d, ci, _ = AP.paired(y, sc, full["end"], idx)
    lo, hi = AP.ci(y, sc, idx)
    L += ["", "## D. Combination [probe@end, p_after, log length], fitted on pilot out-of-fold scores", "",
          f"AUROC {AP.auroc(y, sc):.3f} [{lo:.3f}, {hi:.3f}]; vs probe@end alone {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]. "
          f"Coefficients (standardised): {dict(zip(['probe@end', '1-p_after', 'log length'], np.round(comb[-1].coef_[0], 2)))}"]

    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
