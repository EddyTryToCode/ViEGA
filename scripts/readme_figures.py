"""Figures for README.md (light and dark versions). Numbers come from the result tables named next to each block.
Palette: validated categorical slots 1-3 (dataviz reference palette); agent = slot 1 everywhere, Dò-sau = slot 2, entropy = slot 3.
python scripts/readme_figures.py -> docs/assets/*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

R = Path(__file__).resolve().parent.parent
OUT = R / "docs/assets"; OUT.mkdir(parents=True, exist_ok=True)
THEME = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781", grid="#e1e0d9", axis="#c3c2b7",
                  s1="#2a78d6", s2="#eb6834", s3="#1baf7a", ref="#898781"),
    "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", muted="#898781", grid="#2c2c2a", axis="#383835",
                 s1="#3987e5", s2="#d95926", s3="#199e70", ref="#898781"),
}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def frame(ax, t):
    ax.set_facecolor(t["surface"]); ax.figure.set_facecolor(t["surface"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"]); ax.tick_params(colors=t["muted"], length=0)
    ax.grid(axis="x", color=t["grid"], linewidth=0.8); ax.set_axisbelow(True)


def hbar(ax, y, x0, x1, h, color, t):
    """Horizontal bar from baseline x0 to x1: square at the baseline, rounded data-end."""
    fig = ax.figure; fig.canvas.draw()
    px = ax.transData.transform([(0, 0), (1, 1)]); sx, sy = px[1] - px[0]  # pixels per data unit
    r = 4 / sx  # 4 px rounding in data units along x
    ax.add_patch(FancyBboxPatch((x0, y - h / 2), x1 - x0, h, boxstyle=f"round,pad=0,rounding_size={r}", mutation_aspect=sx / sy, facecolor=color, edgecolor="none"))
    ax.add_patch(Rectangle((x0, y - h / 2), min(r * 1.5, (x1 - x0) / 2), h, facecolor=color, edgecolor="none"))


def title(fig, main, sub, t):
    fig.text(0.012, 0.965, main, ha="left", va="top", fontsize=13, fontweight="bold", color=t["ink"])
    fig.text(0.012, 0.895, sub, ha="left", va="top", fontsize=9.5, color=t["ink2"])


def routing(mode):
    # results/thesis/tables/viega (thesis Table "Độ chính xác cuối khi chuyển k% câu rủi ro nhất sang Gemini"), VMMU 417 test items
    t = THEME[mode]; k = [0, 10, 30, 50, 100]; agent = [75.8, 80.3, 86.6, 92.8, 95.0]; rand = [75.8, 77.7, 81.5, 85.3, 95.0]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200); fig.subplots_adjust(left=0.08, right=0.83, top=0.78, bottom=0.14); frame(ax, t); ax.grid(axis="y", color=t["grid"], linewidth=0.8); ax.grid(axis="x", visible=False)
    for ys, c, lab in ((rand, t["s2"], "Random selection"), (agent, t["s1"], "Agent: riskiest first")):
        ax.plot(k, ys, color=c, linewidth=2, solid_capstyle="round", solid_joinstyle="round", label=lab, zorder=3)
        ax.scatter(k, ys, s=42, color=c, edgecolors=t["surface"], linewidths=2, zorder=4)
    ax.annotate("92.8%", (50, 92.8), xytext=(-8, 8), textcoords="offset points", ha="right", color=t["ink"], fontsize=10, fontweight="bold")
    ax.annotate("85.3%", (50, 85.3), xytext=(6, -14), textcoords="offset points", ha="left", color=t["ink2"], fontsize=10)
    ax.text(101.5, 95.0, "Gemini alone\n95.0%", va="center", ha="left", color=t["ink2"], fontsize=9)
    ax.annotate("Qwen alone 75.8%", (0, 75.8), xytext=(10, -12), textcoords="offset points", va="top", ha="left", color=t["ink2"], fontsize=9)
    ax.set_xlim(-3, 103); ax.set_ylim(72, 98); ax.set_xticks(k); ax.set_xticklabels([f"{v}%" for v in k]); ax.set_yticks([75, 80, 85, 90, 95]); ax.set_yticklabels([f"{v}%" for v in (75, 80, 85, 90, 95)])
    ax.set_xlabel("Share of answers sent to Gemini for checking", color=t["muted"])
    leg = ax.legend(loc="lower right", frameon=False, labelcolor=t["ink2"], fontsize=9.5)
    title(fig, "Checking the riskiest half of the answers gets close to Gemini", "Accuracy on 417 unseen Vietnamese exam questions (VMMU), Qwen3-VL-8B-Thinking", t)
    fig.savefig(OUT / f"routing_{mode}.png", facecolor=t["surface"]); plt.close(fig)


def signals(mode):
    # thesis Table "Bộ chuẩn 1.0: AUROC của tự đánh giá" (results/thesis/tables/viega/final_v1_08_11.md), 1,612 audited items
    # colour = what the signal reads (same colours as the five-model figure): output = slot 3, hidden state = slot 2, agent = slot 1
    t = THEME[mode]; fam = {"out": t["s3"], "state": t["s2"], "agent": t["s1"]}
    rows = [("Thinking length (tokens)", .671, "out"), ("Pre-thinking probe (Dò-trước)", .735, "state"), ("Token entropy (DeepConf)", .749, "out"), ("Self-grading P(True)", .780, "out"),
            ("Text of the reasoning (TF-IDF)", .802, "out"), ("Answer-time probe (Dò-sau)", .808, "state"), ("Agent: pooled signals", .832, "agent")]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200); fig.subplots_adjust(left=0.34, right=0.95, top=0.80, bottom=0.25); frame(ax, t)
    ax.set_xlim(0.5, 0.87); ax.set_ylim(-0.6, len(rows) - 0.4); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], color=t["ink2"])
    for i, (lab, v, f) in enumerate(rows):
        hbar(ax, i, 0.5, v, 0.56, fam[f], t)
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", ha="left", fontsize=9.5, color=t["ink"], fontweight="bold" if f == "agent" else "normal")
    ax.set_xticks([0.5, 0.6, 0.7, 0.8]); ax.set_xticklabels(["0.5\n(chance)", "0.6", "0.7", "0.8"]); ax.set_xlabel("AUROC: how well the score ranks wrong answers above right ones", color=t["muted"], labelpad=6)
    handles = [Rectangle((0, 0), 1, 1, color=fam[k]) for k in ("agent", "state", "out")]
    ax.legend(handles, ["Agent (pools all signals)", "Reads the hidden state", "Reads the output"], loc="upper center", bbox_to_anchor=(0.32, -0.2), ncol=3, frameon=False, labelcolor=t["ink2"], fontsize=9)
    title(fig, "Reading the model's hidden state beats reading its output", "Self-assessment signals on 1,612 unseen exam questions (VMMU + EXAMS-V, audited keys)", t)
    fig.savefig(OUT / f"signals_{mode}.png", facecolor=t["surface"]); plt.close(fig)


def models(mode):
    # results/thesis/tables/viega/mm_14_11.md (each model on its own items, 5-fold by exam)
    t = THEME[mode]; res = {r["model"]: r for r in json.load(open(R / "results/thesis/viega/mm_14_11.json"))}
    names = [("Qwen3-VL-8B-Thinking", "Qwen3-VL-8B-Thinking"), ("Qwen3-VL-4B-Thinking", "Qwen3-VL-4B-Thinking"), ("Qwen3-VL-8B-Instruct", "Qwen3-VL-8B-Instruct"),
             ("GLM-4.6V-Flash (suy nghĩ dài)", "GLM-4.6V-Flash"), ("Ministral 3 8B Instruct (không suy nghĩ dài)", "Ministral 3 8B Instruct")]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200); fig.subplots_adjust(left=0.27, right=0.95, top=0.80, bottom=0.17); frame(ax, t)
    series = [("Token entropy", "entropy", t["s3"]), ("Answer-time probe (Dò-sau)", "end", t["s2"]), ("Agent", "agent", t["s1"])]
    h = 0.24; ax.set_xlim(0.5, 0.9); n = len(names); ax.set_ylim(-0.6, n - 0.4)
    for mi, (key, short) in enumerate(names[::-1]):
        r = res[key]
        for si, (lab, k, c) in enumerate(series):
            v = r["agent"] if k == "agent" else r["auc"][k]; y = mi + (1 - si) * (h + 0.03)
            hbar(ax, y, 0.5, v, h, c, t)
            if k == "agent":
                ax.text(v + 0.004, y, f"{v:.3f}", va="center", ha="left", fontsize=9, color=t["ink"], fontweight="bold")
    ax.set_yticks(range(n)); ax.set_yticklabels([s for _, s in names[::-1]], color=t["ink2"])
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9]); ax.set_xticklabels(["0.5", "0.6", "0.7", "0.8", "0.9"]); ax.set_xlabel("AUROC on the 917 test questions (5-fold by exam)", color=t["muted"])
    handles = [Rectangle((0, 0), 1, 1, color=c) for _, _, c in series[::-1]]
    ax.legend(handles, [s[0] for s in series[::-1]], loc="upper center", bbox_to_anchor=(0.36, -0.13), ncol=3, frameon=False, labelcolor=t["ink2"], fontsize=9)
    title(fig, "The same recipe holds on five models from three families", "Qwen3-VL (3 models), GLM-4.6V-Flash (thinking), Ministral 3 8B (no thinking)", t)
    fig.savefig(OUT / f"models_{mode}.png", facecolor=t["surface"]); plt.close(fig)


if __name__ == "__main__":
    for m in ("light", "dark"):
        routing(m); signals(m); models(m)
    print(sorted(p.name for p in OUT.glob("*.png")))
