"""ViEGA learned answer selector (pre-registered 08/10, before testing on MMMU-Pro).

When A0 exhausts its thinking budget, run I5; if the two answers differ, pick one with a logistic selector trained on
VMMU dev items (X and H) where A0 and I5 differed in correctness. Features are test-time and benchmark-agnostic only:
log tokens and budget exhaustion of BOTH runs (no subject, no visual tag). Test once on the 1,580 non-pilot MMMU-Pro items.
  fit  -> results/thesis/viega/selector_v4.json      test -> results/thesis/tables/viega/selector_v4_mmmu.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths, viega  # noqa: E402

OUT = paths.RESULTS_DIR / "viega/selector_v4.json"
L = lambda p: data.load_predictions(paths.RUNS_DIR / p / "predictions.jsonl")


def f(a, b):
    return [np.log1p(a["completion_tokens"]), float(a["completion_tokens"] >= 12000),
            np.log1p(b["completion_tokens"]), float(b["completion_tokens"] >= 12000)]


def fit():
    X, y = [], []
    for a0, i5, s in ((L("E5/thinking/C0"), L("E5/thinking/I5"), "X"), (L("E1/thinking/C0"), L("E2/thinking/I5"), "H")):
        for r in data.read_set(s):
            i = r["sample_id"]
            if i in a0 and i in i5 and bool(a0[i]["is_correct"]) != bool(i5[i]["is_correct"]):
                X.append(f(a0[i], i5[i])); y.append(bool(i5[i]["is_correct"]))
    m = LogisticRegression(max_iter=3000).fit(np.array(X), np.array(y))
    OUT.write_text(json.dumps({"coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]), "n_train": len(y)}), encoding="utf-8")
    print("frozen ->", OUT, "n_train", len(y))


def test():
    S = json.loads(OUT.read_text(encoding="utf-8"))
    a0, i5 = L("E4/thinking/C0"), L("E4/thinking/I5")
    pilot = {r["sample_id"] for r in data.read_set("M")}
    ids = [r["sample_id"] for r in data.read_set("MF") if r["sample_id"] not in pilot]
    q = np.array([bool(a0[i]["is_correct"]) for i in ids]); v = q.copy(); switched = 0
    for k, i in enumerate(ids):
        if a0[i]["completion_tokens"] >= 12000 and i in i5 and viega._norm(a0[i]["parsed_answer"]) != viega._norm(i5[i]["parsed_answer"]):
            p = 1 / (1 + np.exp(-(np.dot(S["coef"], f(a0[i], i5[i])) + S["intercept"])))
            if p > 0.5:
                v[k] = bool(i5[i]["is_correct"]); switched += 1
    g, l = int((v & ~q).sum()), int((q & ~v).sum())
    p = binomtest(g, g + l).pvalue if g + l else 1.0
    lines = ["# ViEGA V4 learned answer selector — frozen on VMMU dev, tested once on MMMU-Pro (1,580 non-pilot items)", "",
             f"- switched to I5 on {switched} items · **A0 {q.mean():.3f} → V4 {v.mean():.3f} (+{g}/−{l}, McNemar p={p:.3g})**",
             f"- success (fixed > broken, p < 0.05): {'YES' if (g > l and p < 0.05) else 'NO'}"]
    out = paths.RESULTS_DIR / "tables/viega/selector_v4_mmmu.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    {"fit": fit, "test": test}[sys.argv[1]]()
