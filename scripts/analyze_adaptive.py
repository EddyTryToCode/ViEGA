"""EXPLORATORY, pre-specified (docs/adaptive_plan_FROZEN.md): a self-adapting ViEGA agent moving from VMMU to MMMU-Pro.

For R random splits of the 1,330 held-out MMMU-Pro items (830 feedback stream / 500 fixed evaluation), the probe is
refitted on VMMU + the first n labelled stream items; AUROC and guarantee-mode error/coverage are measured on the 500.
Usage: python scripts/analyze_adaptive.py [--R 50] [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.thesis import paths, viega  # noqa: E402
import analyze_probe as AP  # noqa: E402
import analyze_probe_extra as AX  # noqa: E402

NS = [0, 25, 50, 100, 200, 400, 800]
LAYER = {"end": 16, "pre": 28}
N_STREAM, N_EVAL = 830, 500
MAX_ERR, DELTA = 0.30, 0.05


def oof(Xbase, ybase, Xn, yn, C, seed):
    """Out-of-fold risks for the n labelled new-domain items (each fold: base + other folds)."""
    r = np.zeros(len(yn))
    k = min(5, int(min(yn.sum(), (1 - yn).sum())))
    if k < 2:
        return None
    for tr, va in StratifiedKFold(k, shuffle=True, random_state=seed).split(Xn, yn):
        Xt = np.concatenate([Xbase, Xn[tr]]) if Xbase is not None else Xn[tr]
        yt = np.concatenate([ybase, yn[tr]]) if ybase is not None else yn[tr]
        r[va] = AX.probe(C).fit(Xt, yt).predict_proba(Xn[va])[:, 1]
    return r


def guarantee(risk_cal, wrong_cal, risk_eval, wrong_eval):
    g = viega.calibrate_guarantee(risk_cal, wrong_cal, MAX_ERR, DELTA)
    keep = viega.keep_mask(g, risk_eval)
    err = float(wrong_eval[keep].mean()) if keep.any() else 0.0
    return err, float(keep.mean())


def q(v):
    v = np.asarray(v, float)
    return f"{v.mean():.3f} [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=50)
    ap.add_argument("--out", default=str(paths.TABLES_DIR / "viega" / "adaptive.md"))
    ap.add_argument("--vmmu-layers", action="store_true",
                    help="addendum 1: layers chosen by CV on VMMU alone (end 12, pre 28; probe_night.md) instead of the primary run's")
    a = ap.parse_args()
    if a.vmmu_layers:
        LAYER.update({"end": 12, "pre": 28})
    sd = str(AP.PD / "states")
    heldout = AP.ids_file("mmmu_heldout_ids.txt")
    mm, pH, pX = AP.preds("E4/thinking/C0"), AP.preds("E1/thinking/C0"), AP.preds("E5/thinking/C0")
    lp = json.load(open(AP.V / "logprob_pilot" / "lp_heldout.json"))
    st_mm = AP.load_states(sd, "E4/thinking/C0", heldout)
    st_h, st_x = AP.load_states(sd, "E1/thinking/C0", list(pH)), AP.load_states(sd, "E5/thinking/C0", list(pX))
    ids = [s for s in heldout if s in st_mm and s in lp]
    assert len(ids) >= N_STREAM + N_EVAL, len(ids)
    layers = st_mm[ids[0]][2]["layers"]
    y = np.array([not mm[s]["is_correct"] for s in ids])
    pa = np.array([1 - lp[s]["p_after"] for s in ids])
    yv = np.array([not pH[s]["is_correct"] for s in st_h] + [not pX[s]["is_correct"] for s in st_x])
    res = {}
    for pos, L in LAYER.items():
        li = layers.index(L)
        Xm = np.stack([st_mm[s][0][AP.POS.index(pos), li] for s in ids])
        Xv = np.concatenate([np.stack([st[s][0][AP.POS.index(pos), li] for s in st]) for st in (st_h, st_x)])
        C = AX.pick_C(Xv, yv)
        frozen = AX.probe(C).fit(Xv, yv)
        rv = np.zeros(len(yv))  # VMMU out-of-fold risks for the frozen threshold
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(Xv, yv):
            rv[va] = AX.probe(C).fit(Xv[tr], yv[tr]).predict_proba(Xv[va])[:, 1]
        R = {k: {n: [] for n in NS} for k in ("auc_adapt", "auc_new", "auc_pa", "g_adapt", "g_pa")}
        R["g_frozen"] = []
        for seed in range(a.R):
            perm = np.random.default_rng(seed).permutation(len(ids))
            ev = perm[N_STREAM:N_STREAM + N_EVAL]
            ye = y[ev]
            fr = frozen.predict_proba(Xm[ev])[:, 1]
            R["g_frozen"].append(guarantee(rv, yv, fr, ye))
            for n in NS:
                st = perm[:n]
                R["auc_pa"][n].append(AP.auroc(ye, pa[ev]))
                if n == 0:
                    R["auc_adapt"][n].append(AP.auroc(ye, fr))
                    continue
                m = AX.probe(C).fit(np.concatenate([Xv, Xm[st]]), np.concatenate([yv, y[st]]))
                R["auc_adapt"][n].append(AP.auroc(ye, m.predict_proba(Xm[ev])[:, 1]))
                if n >= 50 and 0 < y[st].sum() < n:
                    R["auc_new"][n].append(AP.auroc(ye, AX.probe(C).fit(Xm[st], y[st]).predict_proba(Xm[ev])[:, 1]))
                ro = oof(Xv, yv, Xm[st], y[st], C, seed)
                if ro is not None:
                    R["g_adapt"][n].append(guarantee(ro, y[st], m.predict_proba(Xm[ev])[:, 1], ye))
                    R["g_pa"][n].append(guarantee(pa[st], y[st], pa[ev], ye))
        res[pos] = R
        print(pos, "done", flush=True)

    L = ["# Self-adapting ViEGA: VMMU → MMMU-Pro (EXPLORATORY, pre-specified: docs/adaptive_plan_FROZEN.md)"
         + (" — ADDENDUM 1: VMMU-chosen layers" if a.vmmu_layers else ""), "",
         f"{a.R} random splits of the 1,330 held-out MMMU-Pro items: {N_STREAM} feedback stream / {N_EVAL} fixed evaluation. "
         "Values: mean [2.5 %, 97.5 % over splits]. Held-out labels were already used once (09/10), so this is not an independent test.", ""]
    for pos, R in res.items():
        L += [f"## probe@{pos} (layer {LAYER[pos]})", "", "| new-domain labels n | adaptive (VMMU + n) | new-domain only (n) | p_after (no learning) |", "|---|---|---|---|"]
        for n in NS:
            L.append(f"| {n}{' (frozen)' if n == 0 else ''} | {q(R['auc_adapt'][n])} | {q(R['auc_new'][n]) if R['auc_new'][n] else '—'} | {q(R['auc_pa'][n])} |")
        L += ["", f"Guarantee mode (target error ≤ {MAX_ERR:.0%}, δ = {DELTA}) on the 500 evaluation items:", "",
              "| threshold calibrated on | realised error | coverage | splits over target |", "|---|---|---|---|"]
        gf = np.array(R["g_frozen"])
        L.append(f"| VMMU (frozen probe) | {q(gf[:, 0])} | {q(gf[:, 1])} | {(gf[:, 0] > MAX_ERR).mean():.0%} |")
        for n in NS[1:]:
            for k, name in (("g_adapt", "probe"), ("g_pa", "p_after")):
                g = np.array(R[k][n])
                if len(g):
                    L.append(f"| {n} MMMU-Pro labels ({name}) | {q(g[:, 0])} | {q(g[:, 1])} | {(g[:, 0] > MAX_ERR).mean():.0%} |")
        L.append("")
    R = res["end"]
    d = np.array(R["auc_adapt"][200]) - np.array(R["auc_adapt"][0])
    a1 = d.mean() >= 0.05 and np.percentile(d, 2.5) > 0
    catch = next((n for n in NS if np.mean(R["auc_adapt"][n]) >= np.mean(R["auc_pa"][n])), None)
    gf = np.array(R["g_frozen"])
    viol_fr = (gf[:, 0] > MAX_ERR).mean()
    viol_ad = max((np.array(R["g_adapt"][n])[:, 0] > MAX_ERR).mean() for n in NS if n >= 200)
    L += ["## Pre-specified criteria (probe@end)", "", "| | result | verdict |", "|---|---|---|",
          f"| A1 | n=200 minus frozen: {q(d)} | {'PASS' if a1 else 'FAIL'} |",
          f"| A2 | smallest n with adaptive ≥ p_after: {catch} | {'PASS' if catch is not None and catch <= 400 else 'FAIL'} |",
          f"| A3 | frozen threshold over target in {viol_fr:.0%} of splits; adaptive (n ≥ 200) worst {viol_ad:.0%} | "
          f"{'PASS' if viol_fr > 0.5 and viol_ad <= 0.10 else 'FAIL'} |"]
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
