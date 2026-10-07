"""Pre-registered analysis of the two pilots on TR (top-30% V1-risk items of held-out T). Committed BEFORE results.

Memory (I8 retrieved vs I9 random control): accuracy vs A0 (E3 C0) and I8 vs I9 (paired McNemar), stratified by the
max retrieval similarity (<0.6 vs >=0.6) to separate learning from near-duplicate recall.
Self-consistency (SC1..SC5, temp 0.6): majority vote (tie -> earliest sample among the tied answers) vs A0; adaptive
stopping (stop after 3 if unanimous) cost; sample agreement as a risk signal (AUROC for "A0 wrong") vs V1 risk.

KEEP rule for SC (registered 07/10 before results): keep if majority vote gains >= 5 points over A0 with McNemar p < 0.1,
OR agreement-AUROC exceeds V1-risk AUROC by >= 0.05. Same rule applied to Memory (I8 vs A0 and I8 vs I9 both).
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths, viega  # noqa: E402


def runs(rel):
    p = paths.RUNS_DIR / rel / "predictions.jsonl"
    return data.load_predictions(p) if p.exists() else {}


def mcnemar(new, old):
    g, l = int((new & ~old).sum()), int((old & ~new).sum())
    return g, l, (binomtest(g, g + l).pvalue if g + l else 1.0)


def main():
    bad = {r["sample_id"] for r in csv.DictReader(open(paths.RESULTS_DIR / "tables/benchmark_audit/human_verify_high_confidence.csv",
                                                       encoding="utf-8-sig")) if r["human_agrees"].strip().upper() == "Y"}
    tr = [r["sample_id"] for r in data.read_set("TR") if r["sample_id"] not in bad]
    a0 = runs("E3/thinking/C0")
    q = np.array([bool(a0[i]["is_correct"]) for i in tr])
    items = data.load_items(tr, with_images=False)
    risk = viega.risk(viega.load(paths.RESULTS_DIR / "viega/router_v1.json"),
                      np.array([viega.signals(a0[i], items[i].instruction, items[i].subject) for i in tr]))
    lines = [f"# Pilots on TR (n={len(tr)} top-risk held-out items; A0 accuracy {q.mean():.3f})", ""]

    i8, i9 = runs("E6/thinking/I8"), runs("E6/thinking/I9")
    if all(i in i8 and i in i9 for i in tr):
        m8 = np.array([bool(i8[i]["is_correct"]) for i in tr]); m9 = np.array([bool(i9[i]["is_correct"]) for i in tr])
        sims = json.loads((paths.RESULTS_DIR / "viega/memory_blocks.json").read_text(encoding="utf-8"))["I8_sims"]
        hi = np.array([max(sims.get(i) or [0]) >= 0.6 for i in tr])
        g, l, p = mcnemar(m8, q); g2, l2, p2 = mcnemar(m8, m9)
        lines += ["## Memory", f"- A0 {q.mean():.3f} | I8 retrieved {m8.mean():.3f} (+{g}/−{l}, p={p:.3g}) | I9 random {m9.mean():.3f}",
                  f"- I8 vs I9 (similarity, not just extra context): +{g2}/−{l2}, p={p2:.3g}",
                  f"- by retrieval similarity: high (>=0.6, n={hi.sum()}) A0 {q[hi].mean():.3f} -> I8 {m8[hi].mean():.3f}; "
                  f"low (n={(~hi).sum()}) A0 {q[~hi].mean():.3f} -> I8 {m8[~hi].mean():.3f}",
                  f"- KEEP: {'yes' if ((m8.mean() - q.mean()) >= 0.05 and p < 0.1 and m8.mean() > m9.mean()) else 'no'}", ""]
    sc = [runs(f"E6/thinking/SC{k}") for k in range(1, 6)]
    if all(all(i in s for i in tr) for s in sc):
        vote_ok, agree, cost_full, cost_adapt = [], [], 0, 0
        for i in tr:
            ans = [viega._norm(s[i]["parsed_answer"]) for s in sc]
            ok = [bool(s[i]["is_correct"]) for s in sc]
            toks = [s[i]["completion_tokens"] for s in sc]
            cnt = collections.Counter(a for a in ans if a)
            if cnt:
                top = max(cnt.values()); winner = next(a for a in ans if a and cnt[a] == top)
                vote_ok.append(ok[ans.index(winner)]); agree.append(top / 5)
            else:
                vote_ok.append(False); agree.append(0.0)
            cost_full += sum(toks)
            cost_adapt += sum(toks[:3]) if len(set(ans[:3])) == 1 and ans[0] else sum(toks)
        v = np.array(vote_ok); ag = np.array(agree)
        g, l, p = mcnemar(v, q)
        single = np.mean([[bool(s[i]["is_correct"]) for i in tr] for s in sc])
        auc_ag, auc_v1 = roc_auc_score(~q, -ag), roc_auc_score(~q, risk)
        keep = ((v.mean() - q.mean()) >= 0.05 and p < 0.1) or (auc_ag - auc_v1 >= 0.05)
        lines += ["## Self-consistency (5 samples, temperature 0.6)",
                  f"- A0 (greedy) {q.mean():.3f} | mean single sample {single:.3f} | **majority vote {v.mean():.3f}** (+{g}/−{l}, p={p:.3g})",
                  f"- accuracy by agreement: unanimous (n={(ag == 1).sum()}) vote {v[ag == 1].mean() if (ag == 1).any() else float('nan'):.3f}; "
                  f"split (n={(ag < 1).sum()}) vote {v[ag < 1].mean() if (ag < 1).any() else float('nan'):.3f}",
                  f"- risk signal on TR, AUROC for 'A0 wrong': sample disagreement {auc_ag:.3f} vs V1 risk {auc_v1:.3f}",
                  f"- output tokens: 5 samples = {cost_full / len(tr):.0f}/item; adaptive (stop at 3 if unanimous) = {cost_adapt / len(tr):.0f}/item",
                  f"- KEEP (pre-registered rule): {'yes' if keep else 'no'}", ""]
    out = paths.RESULTS_DIR / "tables/viega/pilots_TR.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
