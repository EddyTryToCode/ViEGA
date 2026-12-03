"""Tác tử suy ngưỡng từ chi phí so với bộ định tuyến dò ngưỡng trên nhãn (docs/ke_hoach_21_11.md mục 2.3; khám phá, nhãn đã mở).
Bộ chuẩn 1.0, VMMU + EXAMS-V (1.612 câu), hành động sau khi trả lời: giữ hoặc gọi Gemini (chi phí c). Lợi ích = đúng − chi phí.
A, cùng chi phí: tác tử (so 1 − P1 với 1 − P(Gemini sai | P1) − c, P(Gemini sai | P1) ước lượng theo 10 nhóm trên nửa học) so với
   bộ định tuyến có ngưỡng trên P1 dò trên nửa học. B, đổi chi phí: bộ định tuyến dò ở chi phí cũ, dùng ở chi phí mới.
50 lần chia đôi ngẫu nhiên (hạt 2026). python scripts/agent_vs_rules_21_11.py -> results/thesis/tables/viega/agent_vs_rules_21_11.md
"""
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent


def binfit(p, t, b=10):
    e = np.quantile(p, np.linspace(0, 1, b + 1)); e[0], e[-1] = -1, 2; ix = np.clip(np.searchsorted(e, p) - 1, 0, b - 1)
    v = np.array([t[ix == i].mean() for i in range(b)]); return lambda q: v[np.clip(np.searchsorted(e, q) - 1, 0, b - 1)]


def main():
    z = np.load(R / "results/thesis/viega/final_bench_v1_0_scores.npz", allow_pickle=True)
    m = np.isin(z["set"], ["VMMU", "EXAMS-V"]) & np.isfinite(z["P1"]) & np.isfinite(z["gw"]); y, gw, P = z["y"][m], z["gw"][m], z["P1"][m]; n = len(y)
    U = lambda rt, i, c: (np.where(rt, 1 - gw[i], 1 - y[i]) - c * rt).mean()  # noqa: E731
    rng = np.random.default_rng(2026); o = ["# Tác tử suy ngưỡng từ chi phí so với bộ định tuyến dò ngưỡng (khám phá)", "",
         f"{n} câu VMMU + EXAMS-V, bộ chuẩn 1.0; 50 lần chia đôi; KTC = phân vị 5% và 95% của 50 lần.", "",
         "| Phép thử | Chi phí dò | Chi phí dùng | Bộ định tuyến | Dò lại trên nhãn | Tác tử | Tác tử − bộ định tuyến [5%; 95%] |", "|---|---|---|---|---|---|---|"]
    for ct, ce in ((0.05, 0.05), (0.1, 0.1), (0.2, 0.2), (0.3, 0.3), (0.05, 0.3), (0.3, 0.05), (0.1, 0.3), (0.3, 0.1)):
        a, b, r_ = [], [], []
        for _ in range(50):
            f = rng.random(n) < .5; tr, te = np.where(f)[0], np.where(~f)[0]; ts = np.quantile(P[tr], np.linspace(0, 1, 201))
            t1 = max(ts, key=lambda t: U(P[tr] > t, tr, ct)); t2 = max(ts, key=lambda t: U(P[tr] > t, tr, ce)); g = binfit(P[tr], gw[tr])
            r_.append(U(P[te] > t1, te, ce)); b.append(U(P[te] > t2, te, ce)); a.append(U((1 - g(P[te]) - ce) > (1 - P[te]), te, ce))
        a, b, r_ = map(np.array, (a, b, r_)); d = a - r_
        o.append(f"| {'A cùng chi phí' if ct == ce else 'B đổi chi phí'} | {ct} | {ce} | {r_.mean():.4f} | {b.mean():.4f} | {a.mean():.4f} | {d.mean():+.4f} [{np.quantile(d, .05):+.4f}; {np.quantile(d, .95):+.4f}] |")
    t = "\n".join(o) + "\n"; (R / "results/thesis/tables/viega/agent_vs_rules_21_11.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
