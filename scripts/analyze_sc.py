"""Pre-registered scoring of self-consistency (docs/sc_plan_FROZEN.md) on held-out MMMU-Pro items with all 4 samples.

Usage: python scripts/analyze_sc.py [--states DIR] [--out FILE]
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.thesis import data, paths, viega  # noqa: E402
from src.evaluation.scorer import check_answer_correctness  # noqa: E402
import analyze_probe as AP  # noqa: E402

CHUNK = 40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=str(AP.PD / "states"))
    ap.add_argument("--out", default=str(paths.TABLES_DIR / "viega" / "sc.md"))
    a = ap.parse_args()
    lm = [r["sample_id"] for r in data.read_set("LM")]
    g = AP.preds("E4/thinking/C0")
    sc = {k: (AP.preds(f"E9/thinking/SC{k}") if (paths.RUNS_DIR / f"E9/thinking/SC{k}/predictions.jsonl").exists() else {}) for k in range(1, 5)}
    items = []
    for c in range(0, len(lm), CHUNK):  # only complete chunks
        ch = lm[c:c + CHUNK]
        if all(s in sc[k] for s in ch for k in range(1, 5)):
            items += ch
        else:
            break
    L = ["# Self-consistency — pre-registered results (docs/sc_plan_FROZEN.md)", "", f"Items with all 4 samples (complete chunks of {CHUNK}): **{len(items)}**", ""]
    if len(items) < CHUNK:
        Path(a.out).write_text("\n".join(L + ["Not enough items."]) + "\n", encoding="utf-8"); print("\n".join(L)); return
    norm = lambda x: viega._norm(x).strip("{} ")  # noqa: E731
    agree, entr, vote_ok, greedy_ok, tok_ratio = [], [], [], [], []
    for s in items:
        answers = [norm(g[s].get("parsed_answer"))] + [norm(sc[k][s].get("parsed_answer")) for k in range(1, 5)]
        cnt = collections.Counter(answers)
        top = max(cnt.values())
        leaders = [x for x, n in cnt.items() if n == top]
        vote = answers[0] if answers[0] in leaders else leaders[0]
        agree.append(top / 5)
        p = np.array(list(cnt.values())) / 5
        entr.append(float(-(p * np.log(p)).sum()))
        vote_ok.append(check_answer_correctness(vote, g[s]["ground_truth"], is_multiple_choice=bool(g[s].get("multiple_question"))))
        greedy_ok.append(bool(g[s]["is_correct"]))
        tok_ratio.append((g[s]["completion_tokens"] + sum(sc[k][s]["completion_tokens"] for k in range(1, 5))) / max(1, g[s]["completion_tokens"]))
    y = np.array([not x for x in greedy_ok]); vote_ok = np.array(vote_ok, bool); greedy_ok = np.array(greedy_ok, bool)

    # pre-registered single-pass comparators: re-create the primary probe@end score and the frozen p_after
    import analyze_probe_extra as AX  # noqa: F401  (same recipe as the 09/10 scoring)
    lp = json.load(open(AP.V / "logprob_pilot" / "lp_heldout.json"))
    pa = np.array([1 - lp[s]["p_after"] for s in items])
    pilot = AP.ids_file("mmmu_pilot_ids.txt")
    st_mm = AP.load_states(a.states, "E4/thinking/C0", pilot + items)
    pH, pX = AP.preds("E1/thinking/C0"), AP.preds("E5/thinking/C0")
    st_h = AP.load_states(a.states, "E1/thinking/C0", list(pH)); st_x = AP.load_states(a.states, "E5/thinking/C0", list(pX))
    li = st_mm[pilot[0]][2]["layers"].index(16)  # layer chosen by CV in the pre-registered 09/10 run (probe@end)
    Xtr = np.concatenate([np.stack([st[s][0][4, li] for s in ids]) for st, ids in ((st_mm, pilot), (st_h, list(st_h)), (st_x, list(st_x)))])
    ytr = np.array([not g[s]["is_correct"] for s in pilot] + [not pH[s]["is_correct"] for s in st_h] + [not pX[s]["is_correct"] for s in st_x])
    C = AX.pick_C(Xtr, ytr)
    probe = AX.probe(C).fit(Xtr, ytr).predict_proba(np.stack([st_mm[s][0][4, li] for s in items]))[:, 1]

    S = {"SC disagreement (1 - majority share)": 1 - np.array(agree), "SC answer entropy": np.array(entr),
         "probe@end (09/10 recipe)": probe, "p_after (frozen)": pa}
    idx = AP.boot_idx(len(items))
    L += ["## AUROC for 'greedy answer wrong' (same items)", "", "| signal | AUROC [95% CI] | cost |", "|---|---|---|"]
    cost = {"SC disagreement (1 - majority share)": f"×{np.mean(tok_ratio):.1f} tokens", "SC answer entropy": f"×{np.mean(tok_ratio):.1f} tokens",
            "probe@end (09/10 recipe)": "1 forward read", "p_after (frozen)": "1 forward read"}
    for k, s in S.items():
        lo, hi = AP.ci(y, s, idx)
        L.append(f"| {k} | {AP.auroc(y, s):.3f} [{lo:.3f}, {hi:.3f}] | {cost[k]} |")
    best = "probe@end (09/10 recipe)" if AP.auroc(y, probe) >= AP.auroc(y, pa) else "p_after (frozen)"
    d3, c3, _ = AP.paired(y, S[best], S["SC disagreement (1 - majority share)"], idx)
    d3s = np.array([AP.auroc(y[i], S[best][i]) - AP.auroc(y[i], S["SC disagreement (1 - majority share)"][i]) for i in idx if 0 < y[i].sum() < len(i)])
    p3 = float((d3s <= -0.03).mean())
    n01, n10 = int((~greedy_ok & vote_ok).sum()), int((greedy_ok & ~vote_ok).sum())
    p4 = binomtest(n01, n01 + n10, 0.5, alternative="greater").pvalue if n01 + n10 else 1.0
    order = sorted([("H3", p3), ("H4", p4)], key=lambda t: t[1])
    holm = {order[0][0]: order[0][1] < 0.025, order[1][0]: order[0][1] < 0.025 and order[1][1] < 0.05}
    L += ["", "## Pre-registered hypotheses (Holm over H3, H4)", "", "| | comparison | result | p | verdict |", "|---|---|---|---|---|",
          f"| H3 | {best} − SC disagreement (non-inferiority margin −0.03) | {d3:+.3f} [{c3[0]:+.3f}, {c3[1]:+.3f}] | {p3:.3f} | {'PASS' if holm['H3'] else 'FAIL'} |",
          f"| H4 | vote-of-5 accuracy {vote_ok.mean():.3f} vs greedy {greedy_ok.mean():.3f} (wrong→right {n01}, right→wrong {n10}) | {vote_ok.mean() - greedy_ok.mean():+.3f} | {p4:.3f} | {'PASS' if holm['H4'] else 'FAIL'} |"]
    # descriptive: vote only on the riskiest third by the probe
    hi_risk = probe >= np.quantile(probe, 2 / 3)
    sel = np.where(hi_risk, vote_ok, greedy_ok)
    L += ["", f"Descriptive: vote only on the riskiest third (by probe@end): accuracy {sel.mean():.3f} at ×{1 + 4 * hi_risk.mean():.2f} generations "
          f"(greedy {greedy_ok.mean():.3f}; vote everywhere {vote_ok.mean():.3f} at ×5)."]
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
