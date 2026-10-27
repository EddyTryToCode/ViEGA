"""EXPLORATORY replay of the final ViEGA agent (src/thesis/agent.py) on the recorded sampled traces, with honest splits:
for each test set (E11 MMMU-Pro 930, E11 VMMU 196) the memory holds only the OTHER sampled episodes and the prices are
re-calibrated on that memory alone (same rule as scripts/build_agent.py). Compared with the token cap at the same number of
Gemini calls (threshold chosen on the test set, favouring the cap) and with ViEGA-Kết hợp.
Output: results/thesis/tables/viega/agent.md, thesis/figures/tac_tu.pdf/.png
python scripts/analyze_agent.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import agent as ag  # noqa: E402
from src.thesis import paths  # noqa: E402

OUT = paths.TABLES_DIR / "viega" / "agent.md"
FIG = paths.BASE_DIR / "thesis" / "figures" / "tac_tu"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, AQUA, ORANGE = "#2a78d6", "#1baf7a", "#eb6834"   # categorical slots 1, 3, 2 (validated; aqua < 3:1 -> bars carry value labels)
NB, RNG = 2000, np.random.default_rng(2031)


def sub(m: ag.Memory, ix) -> ag.Memory:
    return ag.Memory(m.sid[ix], m.T[ix], m.q[ix], m.g[ix], m.r_loop[ix], m.r_wrong[ix], m.source[ix])


def cap_matched(T, q, g, m):
    s = np.sort(T)[::-1]; X = s[m] if m < len(s) else 0.0
    return np.minimum(T, X), np.where(T > X, g, q), float(X)


def kethop(T, q, g, rl, X, K=0.10):
    n = len(T); pre = np.zeros(n, bool); pre[np.argsort(-rl, kind="stable")[:int(round(K * n))]] = True
    call = pre | (T > X)
    return np.where(pre, 0, np.minimum(T, X)), np.where(call, g, q), call


def kethop_matched(T, q, g, rl, m):
    """Kết hợp (10% before thinking) with its cap X chosen on the test set so that it makes m calls (favouring Kết hợp)."""
    best = None
    for X in np.unique(np.r_[T, 0.0]):
        u, a, c = kethop(T, q, g, rl, X)
        if c.sum() <= m and (best is None or X < best[3]):
            best = (u, a, c, X)
    return best


def main() -> None:
    _, planner, cfg = ag.load_agent(paths.RESULTS_DIR / "viega" / "agent")
    M = planner.mem
    L = ["# Tác tử ViEGA (bản cuối) — phát lại có kiểm soát trên lời giải lấy mẫu (khám phá)", "",
         "Mỗi tập thử: bộ nhớ chỉ gồm các lời giải lấy mẫu **khác** (không có câu nào của tập thử), giá (V, R) hiệu chỉnh lại chỉ trên "
         "bộ nhớ đó bằng cùng luật (bỏ-một-ra, 25% ± 2 điểm lượt gọi, không kém hạn token, ít token nhất). Đối chứng chọn ngưỡng trên "
         "chính tập thử (có lợi cho đối chứng). Token tính theo phần trăm token của nghĩ hết; KTC 95% bootstrap 2.000 lần theo câu.", "",
         "| Tập thử | Chính sách | Độ chính xác | Token | Lượt gọi Gemini |", "|---|---|---|---|---|"]
    curves, budgets, bars = {}, {}, {}
    for test in ("E11-MMMU", "E11-VMMU"):
        te = M.source == test; mem = sub(M, ~te); S = sub(M, te)
        cal = ag.calibrate(mem); V, R = cal["best"]["V"], cal["best"]["R"]
        pl = ag.Planner(mem, V, R)
        r = ag.replay(pl, S.sid, S.r_loop, S.r_wrong, S.T, S.q, S.g, exclude_self=False)
        tot = S.T.sum(); m = int(r["call"].sum())
        ct, ca, X = cap_matched(S.T, S.q, S.g, m)
        k6u, k6a, k6c = kethop(S.T, S.q, S.g, S.r_loop, 6000)
        km = kethop_matched(S.T, S.q, S.g, S.r_loop, m)
        dt, da, dk = [], [], []
        for _ in range(NB):
            i = RNG.integers(0, len(S), len(S)); mi = int(r["call"][i].sum())
            cti, cai, _ = cap_matched(S.T[i], S.q[i], S.g[i], mi)
            dt.append(r["used"][i].sum() / S.T[i].sum() - cti.sum() / S.T[i].sum()); da.append(r["correct"][i].mean() - cai.mean())
        dt, da = np.array(dt), np.array(da)
        name = "MMMU-Pro (930)" if test == "E11-MMMU" else "VMMU Kiểm tra (196)"
        L += [f"| {name} | Nghĩ hết | {S.q.mean():.3f} | 100% | 0% |", f"| {name} | Gemini mọi câu | {S.g.mean():.3f} | 0% | 100% |",
              f"| {name} | Hạn token cùng lượt gọi (X' = {X:.0f}) | {ca.mean():.3f} | {ct.sum() / tot:.1%} | {m / len(S):.1%} |",
              f"| {name} | ViEGA-Kết hợp(6.000) | {k6a.mean():.3f} | {k6u.sum() / tot:.1%} | {k6c.mean():.1%} |",
              f"| {name} | ViEGA-Kết hợp cùng lượt gọi (X = {km[3]:.0f}) | {km[1].mean():.3f} | {km[0].sum() / tot:.1%} | {km[2].mean():.1%} |",
              f"| {name} | **Tác tử ViEGA** (V = {V}, R = {R}) | {r['correct'].mean():.3f} | {r['used'].sum() / tot:.1%} | {r['call'].mean():.1%} |",
              f"| {name} | Hiệu tác tử − hạn token cùng lượt gọi | {r['correct'].mean() - ca.mean():+.3f} [{np.percentile(da, 2.5):+.3f}; {np.percentile(da, 97.5):+.3f}] | "
              f"{(r['used'].sum() - ct.sum()) / tot:+.1%} [{np.percentile(dt, 2.5):+.1%}; {np.percentile(dt, 97.5):+.1%}] | |"]
        # every price pair: agent vs token cap / Kết hợp at the same number of calls
        pts = []
        for row in cal["rows"]:
            p2 = ag.Planner(mem, row["V"], row["R"])
            r2 = ag.replay(p2, S.sid, S.r_loop, S.r_wrong, S.T, S.q, S.g, exclude_self=False)
            m2 = int(r2["call"].sum())
            if m2 == 0 or m2 == len(S):
                continue
            c2t, c2a, _ = cap_matched(S.T, S.q, S.g, m2)
            k2 = kethop_matched(S.T, S.q, S.g, S.r_loop, m2)
            pts.append((m2 / len(S), (r2["used"].sum() - c2t.sum()) / tot, r2["correct"].mean() - c2a.mean(),
                        (k2[0].sum() - c2t.sum()) / tot if k2 else np.nan, k2[1].mean() - c2a.mean() if k2 else np.nan, row["V"], row["R"]))
        curves[name] = sorted(pts)
        budgets[name] = (S.r_loop, r["budget"])
        bars[name] = [("Hạn token", ct.sum() / tot, ca.mean()), ("ViEGA-Kết hợp", km[0].sum() / tot, km[1].mean()),
                      ("Tác tử ViEGA", r["used"].sum() / tot, r["correct"].mean()), m / len(S)]
        L.append("")
        L.append(f"{name}: ở {len(pts)} cặp giá cho số lượt gọi trong (0; 100%), tác tử dùng ít token hơn hạn token cùng lượt gọi ở "
                 f"{sum(p[1] < 0 for p in pts)} cặp; độ chính xác chênh từ {min(p[2] for p in pts):+.3f} đến {max(p[2] for p in pts):+.3f}. "
                 f"Kết hợp cùng lượt gọi: token chênh từ {np.nanmin([p[3] for p in pts]):+.1%} đến {np.nanmax([p[3] for p in pts]):+.1%}; tác tử ít token hơn Kết hợp ở "
                 f"{sum(p[1] < p[3] for p in pts if not np.isnan(p[3]))}/{sum(not np.isnan(p[3]) for p in pts)} cặp.")
        L.append("")
        L.append("Ngân sách tác tử chọn: " + ", ".join(f"{b}: {c}" for b, c in sorted(Counter(int(b) for b in r["budget"]).items())) + ".")
        L.append("")

    # forecast calibration on the full memory (leave-one-out)
    rr = ag.replay(planner, M.sid, M.r_loop, M.r_wrong, M.T, M.q, M.g, exclude_self=True)
    L += ["## Tác tử tự dự báo kết quả của mình (bộ nhớ đầy đủ, bỏ-một-ra, giá đã đóng băng)", "",
          "| Nguồn | Câu | Dự báo độ chính xác | Thực tế | Dự báo token/câu | Thực tế | Dự báo lượt gọi | Thực tế |", "|---|---|---|---|---|---|---|---|"]
    for src in ("E9", "E10", "E11-MMMU", "E11-VMMU"):
        ix = M.source == src
        L.append(f"| {src} | {ix.sum()} | {rr['f_acc'][ix].mean():.3f} | {rr['correct'][ix].mean():.3f} | {rr['f_tok'][ix].mean():.0f} | "
                 f"{rr['used'][ix].mean():.0f} | {rr['f_call'][ix].mean():.1%} | {rr['call'][ix].mean():.1%} |")
    L.append("")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURF)
    ax = axes[0]; ax.set_facecolor(SURF)
    w = 0.26
    for j, (name, col) in enumerate(zip(("Hạn token", "ViEGA-Kết hợp", "Tác tử ViEGA"), (BLUE, AQUA, ORANGE))):
        for i, bn in enumerate(bars):
            lab, u, a = bars[bn][j]
            x = i + (j - 1) * (w + 0.02)
            ax.bar(x, 100 * u, w, color=col, label=name if i == 0 else None)
            ax.annotate(f"{100 * u:.0f}%\n({a:.3f})", (x, 100 * u), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7, color=INK2)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([f"{bn}\ngọi Gemini {bars[bn][3]:.0%} câu" for bn in bars], fontsize=8)
    ax.set_ylabel("Token suy nghĩ (% so với nghĩ hết)", fontsize=9, color=INK2); ax.set_ylim(0, 92)
    ax.set_title("Cùng số lượt gọi Gemini (trong ngoặc: độ chính xác)", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper right"); ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax = axes[1]; ax.set_facecolor(SURF)
    rl, b = budgets["MMMU-Pro (930)"]
    dec = np.digitize(rl, np.quantile(rl, np.linspace(0, 1, 11)[1:-1]))
    means = [b[dec == d].mean() for d in range(10)]; pre = [100 * (b[dec == d] == 0).mean() for d in range(10)]
    ax.bar(np.arange(1, 11), means, color=ORANGE, width=0.7)
    for d in range(10):
        if pre[d] > 0:
            ax.annotate(f"{pre[d]:.0f}% hỏi ngay", (d + 1, means[d]), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7, color=INK2)
    ax.set_xlabel("Nhóm rủi ro không hội tụ tự đánh giá (1 = thấp nhất, 10 = cao nhất)", fontsize=9, color=INK2)
    ax.set_ylabel("Ngân sách suy nghĩ trung bình (token)", fontsize=9, color=INK2)
    ax.set_title("Tác tử tự cấp ngân sách theo rủi ro (MMMU-Pro)", fontsize=10, color=INK, loc="left")
    ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for a in axes:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG.with_suffix(".pdf")); fig.savefig(FIG.with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    main()
