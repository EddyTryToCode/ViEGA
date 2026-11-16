"""After score_mm_14_11.py (docs/plan_khac_ho_14_11.md): the two side tables for the five models, same rows and same 5 folds.
  1. common items: AUROC of entropy / Dò-sau / agent and the share of Gemini calls to close 75% of the gap, on the items every model has
     (descriptive; listed in the plan). Same code as common_items_13_11.py.
  2. abstention with a guaranteed error rate and ECE of the agent (exploratory, as guarantee_mm_12_11.py).
python scripts/extra_mm_14_11.py -> results/thesis/tables/viega/extra_mm_14_11.md (+ results/thesis/viega/extra_mm_14_11.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score as A

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import common_items_13_11 as C  # noqa: E402
import score_mm_14_11 as N  # noqa: E402

M, S, E = N.M, N.S, N.E
NAMES = {"8b": "Qwen3-VL-8B-Thinking", "4b": "Qwen3-VL-4B-Thinking", "ins": "Qwen3-VL-8B-Instruct", "glm": "GLM-4.6V-Flash", "mis": "Ministral 3 8B Instruct"}


def rows(m, te, Q, fix, drop, G, ids):
    if m in N.NEW:
        return N.rows_any(m, ids, Q, fix, G)
    name, run, sdir = M.MODELS[m]
    return M.rows_8b(te, Q, fix, drop, G) if run is None else M.rows_new(run, sdir, ids, Q, fix, G)


def main():
    dev, mmr, te, Ev, Q, G0 = E.load(); fix, drop = M.keys(); G = M.gemini(); ids = [s for s in te["sid"] if s not in drop]; rng = np.random.default_rng(2026)
    per, guar = {}, []
    for m in NAMES:
        D = rows(m, te, Q, fix, drop, G, ids); sc, P1, PG = M.cv_scores(D); y = D["y"]; f = M.fold_of(D); ok = np.isfinite(P1); cells = []
        per[m] = {s: (D["y"][i], sc["entropy"][i], sc["end"][i], P1[i], D["gw"][i]) for i, s in enumerate(D["sid"])}
        for al in (.1, .2, .3):
            keep = np.zeros(len(y), bool)
            for k in range(5):
                tr, tk = ok & (f != k), ok & (f == k); t = S.cp_threshold(P1[tr], y[tr], al, 30)
                if t is not None:
                    keep |= tk & (P1 <= t)
            e = float(y[keep].mean()) if keep.any() else float("nan"); cells.append((float(keep.sum() / ok.sum()), e))
        guar.append(dict(model=NAMES[m], n=int(ok.sum()), ece=float(M.bench.ece(y[ok], P1[ok])), levels=cells)); print(guar[-1], flush=True)
    common = sorted(set.intersection(*[set(v) for v in per.values()]))
    common = [s for s in common if all(np.all(np.isfinite(per[m][s][1:5])) for m in per)]
    out = ["# Năm mô hình: bảng phụ (docs/plan_khac_ho_14_11.md)", "", f"## Trên cùng {len(common)} câu Chấm mà cả năm mô hình đều có trạng thái (mô tả)", "",
           "| Mô hình | Mô hình đúng | Entropy | Dò-sau | Tác tử | Gửi Gemini để đi 75% quãng: tác tử / ngẫu nhiên |", "|---|---|---|---|---|---|"]
    res = {"common": {}, "guarantee": guar}
    for m, v in per.items():
        a = np.array([v[s] for s in common]); y, ent, end, p1, gw = a.T; ca, cr = C.calls(y, gw, p1, rng)
        res["common"][m] = dict(n=len(common), acc=float(1 - y.mean()), entropy=float(A(y, ent)), end=float(A(y, end)), agent=float(A(y, p1)), calls_agent=ca, calls_random=cr)
        out.append(f"| {NAMES[m]} | {1 - y.mean():.3f} | {A(y, ent):.3f} | {A(y, end):.3f} | {A(y, p1):.3f} | {ca:.0%} / {cr:.0%} |")
    out += ["", "## Từ chối có bảo đảm và ECE của tác tử (khám phá; ngưỡng Clopper–Pearson 95% đặt trên 4 phần, áp cho phần còn lại)", "",
            "| Mô hình | Câu | ECE | Mức 10%: giữ / sai | Mức 20%: giữ / sai | Mức 30%: giữ / sai |", "|---|---|---|---|---|---|"]
    for g in guar:
        out.append(f"| {g['model']} | {g['n']} | {g['ece']:.3f} | " + " | ".join(f"{k:.2f} / {e:.3f}" + (" (vượt)" if e > al else "") for (k, e), al in zip(g["levels"], (.1, .2, .3))) + " |")
    t = "\n".join(out) + "\n"; (S.B.OUT / "extra_mm_14_11.md").write_text(t, encoding="utf-8"); json.dump(res, open(R / "results/thesis/viega/extra_mm_14_11.json", "w"), indent=1); print(t)


if __name__ == "__main__":
    main()
