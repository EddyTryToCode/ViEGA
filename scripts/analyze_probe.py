"""Pre-registered scoring for the probe night (docs/probe_plan_FROZEN.md). Written and committed BEFORE any result exists.

Test set: the 1,330 held-out MMMU-Pro items (results/thesis/viega/logprob_pilot/mmmu_heldout_ids.txt). Label: Qwen answer wrong.
Training data for learned scores: MMMU-Pro pilot (399) + VMMU H (210) + X (550) unless stated. Layer and C chosen by
5-fold CV on the training data only. Every score is a RISK (higher = more likely wrong).

Usage: python scripts/analyze_probe.py [--states DIR] [--out results/thesis/tables/viega/probe_night.md]
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths, viega  # noqa: E402

V = paths.RESULTS_DIR / "viega"
PD = V / "probe"
POS = ["pre", "r25", "r50", "r75", "end"]
CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
B = 2000
RNG = np.random.default_rng(3407)
TRAIN_RUNS = {"pilot": "E4/thinking/C0", "H": "E1/thinking/C0", "X": "E5/thinking/C0"}


def ids_file(name):
    return [l.strip() for l in open(V / "logprob_pilot" / name) if l.strip()]


def preds(run):
    return {json.loads(l)["sample_id"]: json.loads(l) for l in open(paths.RUNS_DIR / run / "predictions.jsonl")}


def load_states(states_dir, run, ids):
    """-> dict sid -> (H [5,L,d] float32, tok [n,5] float32, meta)"""
    out = {}
    tag = run.replace("/", "__")
    for sid in ids:
        f = Path(states_dir) / tag / f"{sid}.npz"
        if f.exists():
            z = np.load(f)
            out[sid] = (z["H"].astype(np.float32), z["tok"].astype(np.float32), json.loads(str(z["meta"])))
    return out


# ---------------- trace-confidence scores (DeepConf, Fu et al. 2025; Malinin & Gales 2021) ----------------
def deepconf(tok, k_col=4, w=2048):
    """tok columns: logprob(actual), entropy, conf k=2, k=5, k=20. Returns RISKS (negated confidences)."""
    if len(tok) == 0:
        return {"conf_mean": 0.0, "conf_tail": 0.0, "conf_bottom10": 0.0, "conf_lowest": 0.0, "nll_mean": 0.0, "entropy_mean": 0.0}
    c = tok[:, k_col]
    if len(c) <= w:
        groups = np.array([c.mean()])
    else:
        cs = np.concatenate([[0.0], np.cumsum(c)])
        groups = (cs[w:] - cs[:-w]) / w
    n10 = max(1, int(math.ceil(0.1 * len(groups))))
    return {"conf_mean": -c.mean(), "conf_tail": -c[-w:].mean(), "conf_bottom10": -np.sort(groups)[:n10].mean(),
            "conf_lowest": -groups.min(), "nll_mean": -tok[:, 0].mean(), "entropy_mean": tok[:, 1].mean()}


def ent(d):
    p = np.array([v for v in (d or {}).values() if v > 0], dtype=float)
    if p.sum() <= 0:
        return math.log(10)
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


# ---------------- stats ----------------
def auroc(y, s):
    return float(roc_auc_score(y, s))


def boot_idx(n):
    return [RNG.integers(0, n, n) for _ in range(B)]


def ci(y, s, idx):
    v = [auroc(y[i], s[i]) for i in idx if 0 < y[i].sum() < len(i)]
    return np.percentile(v, [2.5, 97.5])


def paired(y, a, b, idx):
    """AUROC(a) - AUROC(b): point, 95% CI, one-sided bootstrap p for diff <= 0."""
    d = np.array([auroc(y[i], a[i]) - auroc(y[i], b[i]) for i in idx if 0 < y[i].sum() < len(i)])
    return auroc(y, a) - auroc(y, b), np.percentile(d, [2.5, 97.5]), float((d <= 0).mean())


def mcnemar(a, b):
    """exact McNemar on paired booleans: a=VN correct, b=EN correct"""
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


# ---------------- probes ----------------
def fit_probe(X_by_layer, y, seed=0):
    """choose layer and C by 5-fold CV AUROC on the training data; return (layer index, C, fitted model, cv auroc)"""
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    best = (-1, None, None)
    for li, X in enumerate(X_by_layer):
        for C in CS:
            sc = []
            for tr, va in skf.split(X, y):
                m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X[tr], y[tr])
                sc.append(auroc(y[va], m.predict_proba(X[va])[:, 1]))
            if np.mean(sc) > best[0]:
                best = (float(np.mean(sc)), li, C)
    cv, li, C = best
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X_by_layer[li], y)
    return li, C, m, cv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=str(PD / "states"))
    ap.add_argument("--bb", default=str(PD / "bb_mmmu.json"))
    ap.add_argument("--out", default=str(paths.TABLES_DIR / "viega" / "probe_night.md"))
    a = ap.parse_args()
    L = []  # markdown lines
    heldout, pilot = ids_file("mmmu_heldout_ids.txt"), ids_file("mmmu_pilot_ids.txt")
    mm = preds("E4/thinking/C0")
    lp = json.load(open(V / "logprob_pilot" / "lp_heldout.json"))  # FROZEN p_after / p_direct (Q4, llama.cpp)
    bb = json.load(open(a.bb)) if Path(a.bb).exists() else {}

    # ---- states for train / test
    st_mm = load_states(a.states, "E4/thinking/C0", pilot + heldout)
    st_h = load_states(a.states, "E1/thinking/C0", [r["sample_id"] for r in data.read_set("H")])
    st_x = load_states(a.states, "E5/thinking/C0", [r["sample_id"] for r in data.read_set("X")])
    st_t = load_states(a.states, "E3/thinking/C0", [r["sample_id"] for r in data.read_set("T")])
    test = [s for s in heldout if s in st_mm and s in lp]
    L += ["# Probe night — pre-registered results (docs/probe_plan_FROZEN.md)", "",
          f"Held-out MMMU-Pro items with states and frozen p_after: **{len(test)}** / {len(heldout)}; "
          f"pilot states {sum(s in st_mm for s in pilot)}; VMMU H {len(st_h)}, X {len(st_x)}, T {len(st_t)}.", ""]
    y = np.array([not mm[s]["is_correct"] for s in test])

    def stack(st, ids, pos):
        return [np.stack([st[s][0][POS.index(pos), li] for s in ids]) for li in range(st[ids[0]][0].shape[1])]

    tr_sets = {"primary (pilot+VMMU H+X)": [(st_mm, [s for s in pilot if s in st_mm], mm),
                                            (st_h, list(st_h), preds("E1/thinking/C0")), (st_x, list(st_x), preds("E5/thinking/C0"))],
               "VMMU only (H+X)": [(st_h, list(st_h), preds("E1/thinking/C0")), (st_x, list(st_x), preds("E5/thinking/C0"))],
               "MMMU-Pro pilot only": [(st_mm, [s for s in pilot if s in st_mm], mm)]}
    probe_scores = {}  # (setting, pos) -> risk on test
    probe_rows = []
    for setting, parts in tr_sets.items():
        for pos in POS:
            Xs = None; ys = []
            for st, ids, pr in parts:
                xs = stack(st, ids, pos)
                Xs = xs if Xs is None else [np.concatenate([A, Bm]) for A, Bm in zip(Xs, xs)]
                ys += [not pr[s]["is_correct"] for s in ids]
            ys = np.array(ys)
            li, C, m, cv = fit_probe(Xs, ys)
            Xt = stack(st_mm, test, pos)[li]
            probe_scores[(setting, pos)] = m.predict_proba(Xt)[:, 1]
            layer = st_mm[test[0]][2]["layers"][li]
            row = [setting, pos, layer, C, round(cv, 3), round(auroc(y, probe_scores[(setting, pos)]), 3)]
            if setting.startswith("primary") and st_t:
                tids = list(st_t); yt = np.array([not preds("E3/thinking/C0")[s]["is_correct"] for s in tids])
                row.append(round(auroc(yt, m.predict_proba(stack(st_t, tids, pos)[li])[:, 1]), 3))
            probe_rows.append(row)

    # ---- every technique on the same test items
    idx = boot_idx(len(test))
    S = {}
    S["thinking length"] = np.array([mm[s]["completion_tokens"] for s in test], float)
    S["p_after (FROZEN, Kadavath 2022)"] = np.array([1 - lp[s]["p_after"] for s in test])
    S["p_direct (no reasoning)"] = np.array([1 - lp[s]["p_direct"] for s in test])
    if bb:
        S["P(True) (Kadavath 2022)"] = np.array([1 - (bb.get(s, {}).get("p_true", 0.5)) for s in test])
        S["verbalized 0-100 (Tian 2023)"] = np.array([1 - (bb.get(s, {}).get("verbal") if bb.get(s, {}).get("verbal") is not None else 0.5) for s in test])
        h_img = np.array([ent(bb.get(s, {}).get("dist_direct")) for s in test])
        h_blk = np.array([ent(bb.get(s, {}).get("dist_blank")) for s in test])
        S["entropy of answer, no reasoning"] = h_img
        S["image-information score (VAUQ-simpl., risk = -IS)"] = -(h_blk - h_img)
        # VAUQ combination H_img - alpha*IS, alpha chosen on the pilot
        ptr = [s for s in pilot if s in bb and s in mm]
        if ptr:
            yp = np.array([not mm[s]["is_correct"] for s in ptr])
            hi = np.array([ent(bb[s].get("dist_direct")) for s in ptr]); hb = np.array([ent(bb[s].get("dist_blank")) for s in ptr])
            alpha = max(np.linspace(0, 2, 21), key=lambda al: auroc(yp, hi - al * (hb - hi)))
            S[f"VAUQ-simpl. H - {alpha:.1f}*IS (alpha on pilot)"] = h_img - alpha * (h_blk - h_img)
    dc = [deepconf(st_mm[s][1]) for s in test]
    for k, name in (("conf_mean", "DeepConf mean"), ("conf_tail", "DeepConf tail (last 2048)"), ("conf_bottom10", "DeepConf bottom-10% groups"),
                    ("conf_lowest", "DeepConf lowest group"), ("nll_mean", "mean token NLL"), ("entropy_mean", "mean token entropy")):
        S[f"{name} (Fu 2025 / Malinin 2021)"] = np.array([d[k] for d in dc])
    for pos in POS:
        S[f"probe @{pos} (primary training)"] = probe_scores[("primary (pilot+VMMU H+X)", pos)]

    L += ["## Table 1 — all techniques, same held-out items (AUROC for 'answer wrong')", "",
          "| technique | AUROC [95% bootstrap CI] |", "|---|---|"]
    for k, s in S.items():
        lo, hi = ci(y, s, idx)
        L.append(f"| {k} | {auroc(y, s):.3f} [{lo:.3f}, {hi:.3f}] |")

    # ---- H1, H2 (Holm over the two)
    pa = S["p_after (FROZEN, Kadavath 2022)"]
    d1, c1, p1 = paired(y, S["probe @end (primary training)"], pa, idx)
    # surface baseline: log prompt tokens + subject, fit on the pilot
    subj = sorted({mm[s]["subject"] for s in pilot + heldout})
    feat = lambda s: [math.log(mm[s]["prompt_tokens"])] + [mm[s]["subject"] == u for u in subj]  # noqa: E731
    ptr = [s for s in pilot if s in mm]
    surf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(
        np.array([feat(s) for s in ptr], float), np.array([not mm[s]["is_correct"] for s in ptr]))
    S_surf = surf.predict_proba(np.array([feat(s) for s in test], float))[:, 1]
    pre = S["probe @pre (primary training)"]
    d2a, c2a, p2a = paired(y, pre, S["p_direct (no reasoning)"], idx)
    d2b, c2b, p2b = paired(y, pre, S_surf, idx)
    a2 = auroc(y, pre)
    p2 = max(p2a, p2b) if a2 >= 0.62 else 1.0
    order = sorted([("H1", p1), ("H2", p2)], key=lambda t: t[1])
    holm = {order[0][0]: order[0][1] < 0.025, order[1][0]: order[0][1] < 0.025 and order[1][1] < 0.05}
    L += ["", "## Pre-registered hypotheses (Holm over H1, H2; one-sided bootstrap p)", "",
          "| | comparison | diff AUROC [95% CI] | p | verdict |", "|---|---|---|---|---|",
          f"| H1 | probe@end − p_after | {d1:+.3f} [{c1[0]:+.3f}, {c1[1]:+.3f}] | {p1:.3f} | {'PASS' if holm['H1'] else 'FAIL'} |",
          f"| H2 | probe@pre (AUROC {a2:.3f}, needs ≥ 0.62) − p_direct | {d2a:+.3f} [{c2a[0]:+.3f}, {c2a[1]:+.3f}] | {p2a:.3f} | {'PASS' if holm['H2'] else 'FAIL'} |",
          f"| H2 | probe@pre − surface (log prompt length + subject, AUROC {auroc(y, S_surf):.3f}) | {d2b:+.3f} [{c2b[0]:+.3f}, {c2b[1]:+.3f}] | {p2b:.3f} | (same) |"]

    # ---- descriptive: probe settings, early-detection curve, VMMU T
    L += ["", "## Probe settings (descriptive; layer and C chosen by CV on training data)", "",
          "| training | position | layer | C | CV AUROC (train) | held-out MMMU-Pro AUROC | VMMU T AUROC |", "|---|---|---|---|---|---|---|"]
    L += ["| " + " | ".join(str(v) for v in r) + (" |" if len(r) == 7 else " | — |") for r in probe_rows]

    ptr_s = [s for s in pilot if s in st_mm]

    # ---- descriptive: label-free probe (SEP-style): target = p_after below pilot median, no ground truth
    lpp = json.load(open(V / "logprob_pilot" / "lp_M.json")) if (V / "logprob_pilot" / "lp_M.json").exists() else {}
    lab_free = [s for s in ptr_s if s in lpp or s in bb]
    if len(lab_free) > 50:
        pv = np.array([(bb.get(s) or lpp.get(s))["p_after"] for s in lab_free])
        yt = pv < np.median(pv)
        Xs = stack(st_mm, lab_free, "end")
        li, C, m, cv = fit_probe(Xs, yt)
        sfree = m.predict_proba(stack(st_mm, test, "end")[li])[:, 1]
        lo, hi = ci(y, sfree, idx)
        L += ["", f"Label-free probe @end (SEP-style, pseudo-label p_after < median on {len(lab_free)} pilot items, no ground truth): "
              f"AUROC {auroc(y, sfree):.3f} [{lo:.3f}, {hi:.3f}]"]

    # ---- descriptive: routing to Gemini Flash on held-out
    gem = preds("E4/gemini_flash/C0")
    rt = [i for i, s in enumerate(test) if s in gem]
    if len(rt) > 100:
        q = np.array([mm[test[i]]["is_correct"] for i in rt]); g = np.array([gem[test[i]]["is_correct"] for i in rt])
        toks = np.array([mm[test[i]]["completion_tokens"] for i in rt], float)
        L += ["", f"## Routing to Gemini Flash (descriptive; {len(rt)} held-out items with a Gemini answer)", "",
              f"Qwen alone {q.mean():.3f}, Gemini alone {g.mean():.3f}.", "",
              "| risk score | acc @10% sent | @20% | @30% | @40% | Qwen thinking tokens avoided @30% (pre-routing only) |", "|---|---|---|---|---|---|"]
        cand = {"random": RNG.random(len(rt)), "oracle (Qwen wrong first)": (~q).astype(float) + 1e-6 * RNG.random(len(rt)),
                "p_after": pa[rt], "probe @pre": pre[rt], "probe @end": S["probe @end (primary training)"][rt],
                "thinking length": S["thinking length"][rt]}
        for name, r in cand.items():
            o = np.argsort(-r); cells = []
            for f in (0.1, 0.2, 0.3, 0.4):
                sent = np.zeros(len(rt), bool); sent[o[: int(f * len(rt))]] = True
                cells.append(f"{np.where(sent, g, q).mean():.3f}")
            sent = np.zeros(len(rt), bool); sent[o[: int(0.3 * len(rt))]] = True
            saved = f"{toks[sent].sum() / toks.sum():.0%}" if name in ("probe @pre", "random", "oracle (Qwen wrong first)") else "—"
            L.append(f"| {name} | " + " | ".join(cells) + f" | {saved} |")

    # ---- descriptive: L1 English instruction
    try:
        en = preds("E7/thinking/EN")
    except FileNotFoundError:
        en = {}
    if en:
        L += ["", "## L1 — instruction language (paired, same items)", "", "| set | n | acc VN instr. | acc EN instr. | VN-wrong→EN-right | VN-right→EN-wrong | McNemar p |", "|---|---|---|---|---|---|---|"]
        for name, run in (("MMMU-Pro LM", "E4/thinking/C0"), ("VMMU H", "E1/thinking/C0")):
            base = preds(run); ids = [s for s in en if s in base]
            if not ids:
                continue
            av = np.array([bool(base[s]["is_correct"]) for s in ids]); ae = np.array([bool(en[s]["is_correct"]) for s in ids])
            n01, n10, p = mcnemar(av, ae)
            L.append(f"| {name} | {len(ids)} | {av.mean():.3f} | {ae.mean():.3f} | {n01} | {n10} | {p:.3f} |")
        bl1 = json.load(open(PD / "bb_L1.json")) if (PD / "bb_L1.json").exists() else {}
        ids = [s for s in en if s in bl1 and s in mm and s in lp]
        if len(ids) > 50:
            ye = np.array([not en[s]["is_correct"] for s in ids]); yv = np.array([not mm[s]["is_correct"] for s in ids])
            L += ["", f"p_after AUROC on {len(ids)} MMMU-Pro items: VN instruction {auroc(yv, [1 - lp[s]['p_after'] for s in ids]):.3f}, "
                  f"EN instruction {auroc(ye, [1 - bl1[s]['p_after'] for s in ids]):.3f}; thinking length: VN "
                  f"{auroc(yv, [mm[s]['completion_tokens'] for s in ids]):.3f}, EN {auroc(ye, [en[s]['completion_tokens'] for s in ids]):.3f}"]

    # ---- descriptive: diagnosis bridge on F (pre-generation risk by failure family)
    st_f = load_states(a.states, "E1F/thinking/C0", [r["sample_id"] for r in data.read_set("F")])
    if st_f:
        out = {k: preds(f"E1F/thinking/{k}") for k in ("C0", "C1__auto", "C3__auto") if (paths.RUNS_DIR / f"E1F/thinking/{k}/predictions.jsonl").exists()}
        def fam(s):
            c0p = out["C0"].get(s, {}).get("is_correct"); c1 = out.get("C1__auto", {}).get(s, {}).get("is_correct"); c3 = out.get("C3__auto", {}).get(s, {}).get("is_correct")
            if c0p is None: return "INCOMPLETE"
            if c0p: return "UNSTABLE"
            if c1: return "INTEGRATION"
            if c3: return "VISUAL_EVIDENCE"
            return "REASONING_OR_KNOWLEDGE" if c1 is not None and c3 is not None else "INCOMPLETE"
        parts = tr_sets["primary (pilot+VMMU H+X)"]
        Xs = None; ys = []
        for st, ids, pr in parts:
            xs = stack(st, ids, "pre"); Xs = xs if Xs is None else [np.concatenate([A, Bm]) for A, Bm in zip(Xs, xs)]
            ys += [not pr[s]["is_correct"] for s in ids]
        li, C, m, _ = fit_probe(Xs, np.array(ys))
        fids = list(st_f); r = m.predict_proba(stack(st_f, fids, "pre")[li])[:, 1]
        L += ["", "## Diagnosis bridge — pre-generation risk on F by failure family (descriptive)", "", "| family | n | mean risk @pre |", "|---|---|---|"]
        for f in sorted({fam(s) for s in fids}):
            sel = np.array([fam(s) == f for s in fids])
            L.append(f"| {f} | {sel.sum()} | {r[sel].mean():.3f} |")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
