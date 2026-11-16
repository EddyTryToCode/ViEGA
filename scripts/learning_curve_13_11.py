"""How much data does the Dò-sau probe need, and how long does it take to learn? (exploratory, 13/11)
Probe = StandardScaler + logistic regression (C = 0.001) on the layer-24 state at "{" (4,096 numbers), as in the thesis.
Train on random subsets of Học + Chọn (whole exams / items kept together, 5 draws per size), score on the 917 Chấm items with the
verified labels of benchmark 1.0 (score_mm_08_11.rows_8b). Wall-clock fit time on this laptop CPU.
python scripts/learning_curve_13_11.py <cache.pkl> -> results/thesis/tables/viega/learning_curve_13_11.md
"""
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression as LR
from sklearn.metrics import roc_auc_score as A
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_mm_08_11 as M  # noqa: E402


def main():
    dev, mmr, te, Ev, Q, G0 = M.E.load(); fix, drop = M.keys(); G = M.gemini(); T = M.rows_8b(te, Q, fix, drop, G)
    X, y, g = dev["end"], dev["y"], np.asarray(dev["group"]); groups = np.unique(g); rng = np.random.default_rng(2026)
    yt, Xt, src = T["y"], T["end"], T["src"]
    out = ["# Bộ dò Dò-sau cần học bao nhiêu (khám phá, 13/11)", "",
           f"Học trên tập con của Học + Chọn ({len(y)} lời giải, {len(groups)} đề/câu), lấy cả đề; chấm trên {len(yt)} câu Chấm, nhãn đã kiểm. 5 lần rút mỗi cỡ.", "",
           "| Số lời giải để học | AUROC gộp | VMMU | EXAMS-V | Thời gian học (giây, CPU) |", "|---|---|---|---|---|"]
    for frac in (.05, .1, .2, .4, .7, 1.0):
        res = []
        for r in range(1 if frac == 1.0 else 5):
            pick = rng.choice(groups, max(2, int(round(frac * len(groups)))), replace=False); m = np.isin(g, pick)
            if y[m].min() == y[m].max():
                continue
            t0 = time.time(); clf = make_pipeline(StandardScaler(), LR(C=.001, max_iter=3000)).fit(X[m], y[m]); dt = time.time() - t0
            p = clf.predict_proba(Xt)[:, 1]
            res.append((m.sum(), A(yt, p), A(yt[src == "test_vi"], p[src == "test_vi"]), A(yt[src == "test_en"], p[src == "test_en"]), dt))
        a = np.array(res); sd = a[:, 1].std() if len(a) > 1 else 0
        out.append(f"| {a[:, 0].mean():.0f} | {a[:, 1].mean():.3f} (±{sd:.3f}) | {a[:, 2].mean():.3f} | {a[:, 3].mean():.3f} | {a[:, 4].mean():.1f} |"); print(out[-1], flush=True)
    t = "\n".join(out) + "\n"; (R / "results/thesis/tables/viega/learning_curve_13_11.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
