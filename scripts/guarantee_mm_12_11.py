"""Exploratory (12/11), after docs/plan_da_mo_hinh.md was scored: the third action (abstain with a guaranteed error rate) and calibration (ECE) of agent 1.0
on the three models of score_mm_08_11.py, same rows, same 5 folds by exam. For fold k, the Clopper-Pearson threshold (95%, >= 30 kept) is set on the
out-of-fold agent scores of the other four folds and applied to fold k; kept items of all folds are pooled.
python scripts/guarantee_mm_12_11.py <cache.pkl> -> results/thesis/tables/viega/guarantee_mm_12_11.md
"""
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_mm_08_11 as M  # noqa: E402

E, S, bench = M.E, M.S, M.bench


def main():
    dev, mmr, te, Ev, Q, G0 = E.load(); fix, drop = M.keys(); G = M.gemini(); ids = [s for s in te["sid"] if s not in drop]
    out = ["# Từ chối có bảo đảm và độ hiệu chỉnh của tác tử 1.0 trên ba mô hình (khám phá, 12/11)", "",
           "Cùng 917 câu Chấm, nhãn đã kiểm, 5 phần theo đề như mm_08_11.md. Ngưỡng Clopper–Pearson 95% đặt trên điểm chéo của 4 phần, áp cho phần còn lại.", "",
           "| Mô hình | Câu | ECE | Mức 10%: giữ / sai | Mức 20%: giữ / sai | Mức 30%: giữ / sai |", "|---|---|---|---|---|---|"]
    for m in ("8b", "4b", "ins"):
        name, run, sdir = M.MODELS[m]
        D = M.rows_8b(te, Q, fix, drop, G) if run is None else M.rows_new(run, sdir, ids, Q, fix, G)
        sc, P1, PG = M.cv_scores(D); y = D["y"]; f = M.fold_of(D); ok = np.isfinite(P1); cells = []
        for al in (.1, .2, .3):
            keep = np.zeros(len(y), bool)
            for k in range(5):
                tr, tk = ok & (f != k), ok & (f == k); t = S.cp_threshold(P1[tr], y[tr], al, 30)
                if t is not None:
                    keep |= tk & (P1 <= t)
            e = y[keep].mean() if keep.any() else float("nan")
            cells.append(f"{keep.sum() / ok.sum():.2f} / {e:.3f}" + (" (vượt)" if e > al else ""))
        out.append(f"| {name} | {ok.sum()} | {bench.ece(y[ok], P1[ok]):.3f} | " + " | ".join(cells) + " |"); print(out[-1], flush=True)
    t = "\n".join(out) + "\n"; (R / "results/thesis/tables/viega/guarantee_mm_12_11.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
