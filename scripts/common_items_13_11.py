"""Three models on the SAME Chấm items (descriptive, 13/11). score_mm_08_11.py scored each model on the items it could read (917 / 626 / 896),
which makes the table hard to compare. Here the out-of-fold scores of that same protocol (5 folds by exam, verified labels) are restricted to the
items all three models have. python scripts/common_items_13_11.py -> results/thesis/tables/viega/common_items_13_11.md (+ .json)
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score as A

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_mm_08_11 as M  # noqa: E402

E, S = M.E, M.S


def calls(y, gw, risk, rng):
    """Share of items sent to Gemini (riskiest first) to close 75% of the gap between the model and Gemini."""
    tgt = (1 - y.mean()) + .75 * (y.mean() - gw.mean())
    def need(r):
        cur = (1 - y).astype(float)
        for j, i in enumerate(np.argsort(-r)):
            cur[i] = 1 - gw[i]
            if cur.mean() >= tgt:
                return (j + 1) / len(y)
        return np.nan
    return need(risk), float(np.nanmean([need(rng.random(len(y))) for _ in range(200)]))


def main():
    dev, mmr, te, Ev, Q, G0 = E.load(); fix, drop = M.keys(); G = M.gemini(); ids = [s for s in te["sid"] if s not in drop]; rng = np.random.default_rng(2026)
    per = {}
    for m in ("8b", "4b", "ins"):
        name, run, sdir = M.MODELS[m]
        D = M.rows_8b(te, Q, fix, drop, G) if run is None else M.rows_new(run, sdir, ids, Q, fix, G)
        sc, P1, PG = M.cv_scores(D)
        per[m] = dict(name=name, d={s: (D["y"][i], sc["entropy"][i], sc["end"][i], P1[i], D["gw"][i]) for i, s in enumerate(D["sid"])})
    common = sorted(set.intersection(*[set(v["d"]) for v in per.values()]))
    common = [s for s in common if all(np.all(np.isfinite(per[m]["d"][s][1:5])) for m in per)]
    out = ["# Ba mô hình trên cùng một tập câu (mô tả, 13/11)", "", f"{len(common)} câu Chấm mà cả ba mô hình đều đọc được trạng thái; điểm chéo 5 phần theo đề như mm_08_11.md, nhãn đã kiểm.", "",
           "| Mô hình | Câu | Mô hình đúng | Entropy | Dò-sau | Tác tử | Gửi Gemini để đi 75% quãng: tác tử / ngẫu nhiên |", "|---|---|---|---|---|---|---|"]
    res = {}
    for m, v in per.items():
        a = np.array([v["d"][s] for s in common]); y, ent, end, p1, gw = a.T
        c_ag, c_rd = calls(y, gw, p1, rng)
        res[m] = dict(n=len(common), acc=float(1 - y.mean()), entropy=A(y, ent), end=A(y, end), agent=A(y, p1), calls_agent=c_ag, calls_random=c_rd)
        out.append(f"| {v['name']} | {len(common)} | {1 - y.mean():.3f} | {A(y, ent):.3f} | {A(y, end):.3f} | {A(y, p1):.3f} | {c_ag:.0%} / {c_rd:.0%} |")
    t = "\n".join(out) + "\n"; (R / "results/thesis/tables/viega/common_items_13_11.md").write_text(t, encoding="utf-8")
    json.dump(res, open(R / "results/thesis/tables/viega/common_items_13_11.json", "w"), indent=1); print(t)


if __name__ == "__main__":
    main()
