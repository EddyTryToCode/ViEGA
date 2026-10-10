"""Pre-registered scoring for the second-model replication (docs/second_model_plan_FROZEN.md): Qwen3-VL-4B-Thinking.

Train on the 400 MMMU-Pro pilot items, test on the 400 LM items (subset of the 1,330 held-out). Labels: 4B answer wrong.
Usage: python scripts/analyze_second_model.py [--states DIR] [--lp FILE] [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.thesis import data, paths  # noqa: E402
import analyze_probe as AP  # noqa: E402

RUN = "E8/thinking4b/C0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=str(AP.PD / "states_4b"))
    ap.add_argument("--lp", default=str(AP.PD / "lp_4b.json"))
    ap.add_argument("--out", default=str(paths.TABLES_DIR / "viega" / "second_model.md"))
    a = ap.parse_args()
    pr = AP.preds(RUN)
    lp = json.load(open(a.lp))
    pilot = [s for s in AP.ids_file("mmmu_pilot_ids.txt") if s in pr]
    test_all = [r["sample_id"] for r in data.read_set("LM")]
    st = AP.load_states(a.states, RUN, pilot + test_all)
    pilot = [s for s in pilot if s in st]
    test = [s for s in test_all if s in st and s in pr and s in lp]
    y = np.array([not pr[s]["is_correct"] for s in test]); yp = np.array([not pr[s]["is_correct"] for s in pilot])
    mm8 = AP.preds("E4/thinking/C0")
    L = ["# Second model (Qwen3-VL-4B-Thinking) — pre-registered results (docs/second_model_plan_FROZEN.md)", "",
         f"Pilot (train) {len(pilot)}; test {len(test)} / {len(test_all)}. 4B accuracy on test {1 - y.mean():.3f}; "
         f"8B accuracy on the same items {np.mean([mm8[s]['is_correct'] for s in test]):.3f}.", ""]

    def stack(ids, pos):
        return [np.stack([st[s][0][AP.POS.index(pos), li] for s in ids]) for li in range(st[ids[0]][0].shape[1])]

    S, rows = {}, []
    for pos in AP.POS:
        li, C, m, cv = AP.fit_probe(stack(pilot, pos), yp)
        S[f"probe @{pos}"] = m.predict_proba(stack(test, pos)[li])[:, 1]
        rows.append(f"| {pos} | {st[pilot[0]][2]['layers'][li]} | {C} | {cv:.3f} | {AP.auroc(y, S[f'probe @{pos}']):.3f} |")
    S["thinking length"] = np.array([pr[s]["completion_tokens"] for s in test], float)
    S["p_after (4B)"] = np.array([1 - lp[s]["p_after"] for s in test])
    S["p_direct (4B)"] = np.array([1 - lp[s]["p_direct"] for s in test])
    dc = [AP.deepconf(st[s][1]) for s in test]
    for k, name in (("conf_mean", "DeepConf mean"), ("conf_tail", "DeepConf tail"), ("conf_bottom10", "DeepConf bottom-10%"),
                    ("conf_lowest", "DeepConf lowest group")):
        S[name] = np.array([d[k] for d in dc])
    subj = sorted({pr[s]["subject"] for s in pilot + test})
    feat = lambda s: [math.log(pr[s]["prompt_tokens"])] + [pr[s]["subject"] == u for u in subj]  # noqa: E731
    surf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(np.array([feat(s) for s in pilot], float), yp)
    S["surface (log prompt length + subject)"] = surf.predict_proba(np.array([feat(s) for s in test], float))[:, 1]

    idx = AP.boot_idx(len(test))
    L += ["## All signals (AUROC for 'answer wrong', 95% bootstrap CI)", "", "| signal | AUROC |", "|---|---|"]
    for k, s in S.items():
        lo, hi = AP.ci(y, s, idx)
        L.append(f"| {k} | {AP.auroc(y, s):.3f} [{lo:.3f}, {hi:.3f}] |")
    d1, c1, p1 = AP.paired(y, S["probe @end"], S["p_after (4B)"], idx)
    pre = S["probe @pre"]; a2 = AP.auroc(y, pre)
    d2a, c2a, p2a = AP.paired(y, pre, S["p_direct (4B)"], idx)
    d2b, c2b, p2b = AP.paired(y, pre, S["surface (log prompt length + subject)"], idx)
    p2 = max(p2a, p2b) if a2 >= 0.62 else 1.0
    order = sorted([("H1b", p1), ("H2b", p2)], key=lambda t: t[1])
    holm = {order[0][0]: order[0][1] < 0.025, order[1][0]: order[0][1] < 0.025 and order[1][1] < 0.05}
    L += ["", "## Pre-registered hypotheses (Holm over H1b, H2b)", "", "| | comparison | diff [95% CI] | p | verdict |", "|---|---|---|---|---|",
          f"| H1b | probe@end − p_after | {d1:+.3f} [{c1[0]:+.3f}, {c1[1]:+.3f}] | {p1:.3f} | {'PASS' if holm['H1b'] else 'FAIL'} |",
          f"| H2b | probe@pre (AUROC {a2:.3f}, needs ≥ 0.62) − p_direct | {d2a:+.3f} [{c2a[0]:+.3f}, {c2a[1]:+.3f}] | {p2a:.3f} | {'PASS' if holm['H2b'] else 'FAIL'} |",
          f"| H2b | probe@pre − surface | {d2b:+.3f} [{c2b[0]:+.3f}, {c2b[1]:+.3f}] | {p2b:.3f} | (same) |",
          "", "## Probe layer / C (chosen by 5-fold CV on the pilot)", "", "| position | layer | C | CV AUROC | test AUROC |", "|---|---|---|---|---|"] + rows
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
