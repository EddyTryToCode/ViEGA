"""Bảng so sánh xác suất đáp án p_sau với Dò-sau và bộ gộp năm công cụ trên các tập chấm (bổ sung theo nhận xét, khám phá).
Cần chạy scripts/p_sau_01_12.py trước. python scripts/p_sau_bang_01_12.py -> results/thesis/tables/viega/p_sau_01_12.md
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score as A

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "src")]
from thesis import bench  # noqa: E402


def main():
    P = json.load(open(R / "results/thesis/viega/p_sau_01_12.json")); bb = json.load(open(R / "results/thesis/viega/probe/bb_mmmu.json"))
    v1 = np.load(R / "results/thesis/viega/final_v1_scores.npz", allow_pickle=True); z = np.load(R / "results/thesis/viega/final_bench_v1_0_scores.npz", allow_pickle=True)
    res = set(json.load(open(R / "results/thesis/viega/reserve_order_07_11.json")))
    i0 = {s: i for i, s in enumerate(v1["sid"])}; i1 = {s: i for i, s in enumerate(z["sid"])}; st = dict(zip(z["sid"], z["set"]))
    ps = lambda s: 1 - (P[s]["p_sau"] if s in P else bb[s]["p_after"])  # noqa: E731
    vi = [s for s in z["sid"] if st[s] == "VMMU"]; en = [s for s in z["sid"] if st[s] == "EXAMS-V" and s not in res]
    du = [s for s in z["sid"] if s in res]; mm = [s for s in z["sid"] if st[s] == "MMMU-Pro"]
    rng = np.random.default_rng(2026)
    rows = [("Chấm, đáp án gốc", "VMMU", vi, "v1"), ("Chấm, đáp án gốc", "EXAMS-V", en, "v1"), ("Chấm, đáp án gốc", "Hai bộ", vi + en, "v1"),
            ("Dự trữ, đáp án gốc", "EXAMS-V", du, "v1"),
            ("Bộ chuẩn tổng hợp, đáp án gốc", "VMMU + EXAMS-V", vi + en + du, "v1"),
            ("Bộ chuẩn tổng hợp, nhãn đã kiểm", "VMMU + EXAMS-V", vi + en + du, "bench"),
            ("Bộ chuẩn tổng hợp, nhãn đã kiểm", "MMMU-Pro phụ", mm, "bench")]
    o = ["# Xác suất đáp án so với Dò-sau và bộ gộp năm công cụ (khám phá, bổ sung 01/12/2026)", "",
         "Rủi ro = 1 − p_sau. MMMU-Pro dùng p_sau đã lưu của lời giải tham lam (bb_mmmu.json), cùng lời giải với các công cụ khác ở cột đó.",
         "KTC 95% bootstrap 2.000 lần, lấy mẫu lại theo đề với VMMU, theo câu với bộ khác; hiệu ghép cặp trên cùng các câu.", "",
         "| Dữ liệu, nhãn | Bộ | Câu | p_sau AUROC [KTC] | Dò-sau AUROC | Bộ gộp 5 công cụ AUROC | p_sau − Dò-sau [KTC] | AURC p_sau / Dò-sau |", "|---|---|---|---|---|---|---|---|"]
    for nm, sub, ids, lab in rows:
        if lab == "v1":
            ids = [s for s in ids if s in i0]; y = np.array([v1["y"][i0[s]] for s in ids]); e = np.array([v1["end"][i0[s]] for s in ids]); a = np.array([v1["P1"][i0[s]] for s in ids])
        else:
            y = np.array([z["y"][i1[s]] for s in ids]); e = np.array([z["tool_end"][i1[s]] for s in ids]); a = np.array([z["P1"][i1[s]] for s in ids])
        p = np.array([ps(s) for s in ids]); ok = np.isfinite(p) & np.isfinite(e) & np.isfinite(a); y, p, e, a = y[ok], p[ok], e[ok], a[ok]; sid = np.array(ids)[ok]
        g = np.array([s if s.startswith(("EXAMSV", "MMMU")) else bench.exam(s) for s in sid]); u = np.unique(g); pos = {x: np.where(g == x)[0] for x in u}
        bp, bd = [], []
        for _ in range(2000):
            ix = np.concatenate([pos[x] for x in rng.choice(u, len(u))])
            if 0 < y[ix].sum() < len(ix):
                bp.append(A(y[ix], p[ix])); bd.append(A(y[ix], p[ix]) - A(y[ix], e[ix]))
        cp, cd = np.percentile(bp, [2.5, 97.5]), np.percentile(bd, [2.5, 97.5])
        o.append(f"| {nm} | {sub} | {len(y)} | {A(y, p):.3f} [{cp[0]:.3f}; {cp[1]:.3f}] | {A(y, e):.3f} | {A(y, a):.3f} | {A(y, p) - A(y, e):+.3f} [{cd[0]:+.3f}; {cd[1]:+.3f}] | {bench.aurc(y, p):.3f} / {bench.aurc(y, e):.3f} |")
    t = "\n".join(o) + "\n"; (R / "results/thesis/tables/viega/p_sau_01_12.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
