"""EXPLORATORY (descriptive, on the frozen E11 data of docs/fresh_prereg.md): thinking tokens -> waiting time and Gemini dollars.
Output: results/thesis/tables/viega/cost.md and thesis/figures/chi_phi.pdf (+ .png for slides).
python scripts/analyze_cost.py
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_early_stop as ae  # noqa: E402
import analyze_fresh as af  # noqa: E402
import analyze_sampling as asm  # noqa: E402
from src.thesis import paths  # noqa: E402

FIG = paths.BASE_DIR / "thesis" / "figures" / "chi_phi"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1-2 (validated, dataviz reference palette)


def load():
    ae._PRED = {r: ae.ap.preds(r) for r in ("E4/thinking/C0", "E1/thinking/C0", "E5/thinking/C0", "E3/thinking/C0", "E1F/thinking/C0")}
    ae.STATES = paths.RESULTS_DIR / "viega" / "probe" / "states_ckpt"
    base = ae.load_items()
    pilot = set(ae.ids_file("mmmu_pilot_ids.txt"))
    train = [it for it in base if (it["run"] == "E4/thinking/C0" and it["sid"] in pilot) or it["run"] in ("E1/thinking/C0", "E5/thinking/C0", "E1F/thinking/C0")]
    e4 = {it["sid"]: it for it in base if it["run"] == "E4/thinking/C0" and it["sid"] not in pilot}
    e3 = {it["sid"]: it for it in base if it["run"] == "E3/thinking/C0"}
    old = set(ae.ap.preds("E9/thinking/SC1")) | set(ae.ap.preds("E10/thinking/SC1"))
    M = [it for it in asm.sampled("E11/thinking/SC1", e4) if it["sid"] not in old]
    V = asm.sampled("E11/thinking/SC1", e3)
    pr_loop, _ = ae.fit_probe(train, 0, "loop")
    return M, V, pr_loop


def main() -> None:
    recs = [json.loads(l) for l in open(paths.RUNS_DIR / "E11/thinking/SC1/predictions.jsonl", encoding="utf-8")]
    tps = statistics.median(r["timings"]["predicted_per_second"] for r in recs if r.get("timings"))
    gem = [json.loads(l) for l in open(paths.RUNS_DIR / "E4/gemini_flash/C0/predictions.jsonl", encoding="utf-8")]
    usd = statistics.mean(r.get("cost_usd") or 0 for r in gem)
    gsec = statistics.median(r["latency_ms"] / 1000 for r in gem if r.get("latency_ms"))
    M, V, pr_loop = load()
    L = ["# Chi phí thật của các chính sách — mô tả (khám phá) trên dữ liệu E11 (docs/fresh_prereg.md)", "",
         f"Tốc độ sinh của Qwen (trung vị mỗi luồng, Kaggle T4, llama.cpp): {tps:.1f} token/giây. Gemini 3.8 Flash: {usd * 1000:.2f} USD / 1.000 lượt gọi "
         f"(trung bình E4), độ trễ trung vị {gsec:.1f} giây/lượt. Thời gian nghĩ = token suy nghĩ / tốc độ (không tính đọc đề, như nhau mọi chính sách). "
         "Chi phí Gemini của VMMU tính theo cùng đơn giá (bản ghi VMMU không lưu chi phí).", "",
         "| Tập | Chính sách | Độ chính xác | Token nghĩ / câu | Thời gian nghĩ / câu (giây) | Lượt gọi Gemini | USD / 1.000 câu |",
         "|---|---|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURF)
    for ax, (name, T) in zip(axes, (("MMMU-Pro mới (930 câu)", M), ("VMMU Kiểm tra (196 câu)", V))):
        tok, q, g = af.arrays(T); n = len(T); s = pr_loop(T)
        row = lambda pol, acc, used, calls: L.append(
            f"| {name} | {pol} | {acc:.3f} | {used * tok.mean():.0f} | {used * tok.mean() / tps:.0f} | {calls:.1%} | {calls * usd * 1000:.2f} |")
        row("Nghĩ hết", q.mean(), 1.0, 0.0); row("Gemini mọi câu", g.mean(), 0.0, 1.0)
        pts = {"cap": [], "hyb": []}
        for X in (4000, 6000, 8000):
            ah, uh, mh = af.hybrid(tok, q, g, s, X); am, um, mm, Xm = af.cap_matched(tok, q, g, mh)
            row(f"Hạn token cùng lượt gọi (X' = {Xm:.0f})", am, um, mm / n); row(f"Kết hợp({X})", ah, uh, mh / n)
            pts["cap"].append((um * tok.mean() / tps, am, f"{mm / n:.0%}")); pts["hyb"].append((uh * tok.mean() / tps, ah, f"{mh / n:.0%}"))
        ax.set_facecolor(SURF)
        for k, col, lab in (("cap", BLUE, "Hạn token (cùng lượt gọi)"), ("hyb", ORANGE, "Kết hợp: bộ dò + hạn token")):
            xs, ys, cs = zip(*pts[k])
            ax.plot(xs, ys, color=col, lw=2, marker="o", ms=8, mec=SURF, mew=2, label=lab, zorder=3)
            if k == "hyb":  # each hybrid point and the blue point at the same height share the same Gemini call rate
                for x, y, c in zip(xs, ys, cs):
                    ax.annotate(f"gọi {c}", (x, y), textcoords="offset points", xytext=(6, -15), fontsize=8, color=INK2)
        t_all = tok.mean() / tps
        ax.scatter([t_all], [q.mean()], s=60, color=INK2, zorder=3); ax.annotate("Nghĩ hết", (t_all, q.mean()), textcoords="offset points", xytext=(-48, 6), fontsize=8, color=INK2)
        ax.set_title(name, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Thời gian nghĩ trung bình mỗi câu (giây)", fontsize=9, color=INK2); ax.set_ylabel("Độ chính xác", fontsize=9, color=INK2)
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG.with_suffix(".pdf")); fig.savefig(FIG.with_suffix(".png"), dpi=200)
    out = paths.TABLES_DIR / "viega" / "cost.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L)); print("figure:", FIG.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
