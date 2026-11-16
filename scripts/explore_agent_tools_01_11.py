"""Offline replay of the user's idea: an agent holds tools and pays only for the ones worth it. Does adaptive choice beat a fixed order at the same cost? Exploratory, 01/11/2026, on data already scored once. Even-sha VMMU items stay unloaded.
Rows: traces with every tool (E4 or E3 first trace with a second trace in E11). Free after thinking: Dò-trước, entropy. Paid: Dò-sau (one re-read), second run, Gemini. Cost in dollars per question from stored usage at the llama.cpp rate.
Controls: tools at random with the same mean cost; fixed spending on the same share of questions; shuffled tool outputs.
python scripts/explore_agent_tools_01_11.py -> results/thesis/tables/viega/agent_tools_01_11.md
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score as A

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_light_model_01_11 as M  # noqa: E402
from src.thesis import paths  # noqa: E402

P = M.P; d = M.D(); Z = np.load(M.C / "layers.npz"); L = np.load(M.C / "linear.npz"); o = ["# Tác tử chọn công cụ, phát lại trên dữ liệu đã có (thăm dò 01/11/2026, không phải kết quả giữ riêng)", ""]
USD_PER_MTOK = 8.0
gm, gv = P.ap.preds("E4/gemini_flash/C0"), P.vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl"); G = {**gm, **gv}
run_of = {"pilot": "E4/thinking/C0", "held": "E4/thinking/C0", "T": "E3/thinking/C0"}; pr = {r: P.ap.preds(r) for r in set(run_of.values())}; e11 = P.ap.preds("E11/thinking/SC1")
a = lambda r: (r.get("parsed_answer") or "").strip().upper()
rows = [i for i in range(len(d.y)) if d.src[i] in run_of and d.sid[i] in e11 and a(e11[d.sid[i]]) and d.sid[i] in G and a(G[d.sid[i]]) and a(pr[run_of[d.src[i]]][d.sid[i]])]
rows = np.array(rows); y = d.y[rows]; dom = d.dom[rows]; fold = d.fold[rows]
first = [pr[run_of[d.src[i]]][d.sid[i]] for i in rows]; dis_r = np.array([a(f) != a(e11[d.sid[i]]) for f, i in zip(first, rows)], float); dis_g = np.array([a(f) != a(G[d.sid[i]]) for f, i in zip(first, rows)], float)
c2 = np.array([(e11[d.sid[i]].get("prompt_tokens") or 0) * .1 + (e11[d.sid[i]].get("completion_tokens") or 0) for i in rows]) * USD_PER_MTOK / 1e6
cg_raw = [G[d.sid[i]].get("cost_usd") for i in rows]; cg = np.array([x if x else np.nan for x in cg_raw], float); cg = np.nan_to_num(cg, nan=np.nanmean(cg) if np.isfinite(cg).any() else .001)
re_read = np.array([((f.get("prompt_tokens") or 0) + (f.get("completion_tokens") or 0)) for f in first]) * 0.8 / 1e6
print("cost per question: re-read", re_read.mean(), "second run", c2.mean(), "Gemini", cg.mean(), "n", len(rows), {k: int((dom == k).sum()) for k in "MV"})
pre, end, free = Z["0_5"][rows], Z["4_2"][rows], L["free|1|None|0|0"][rows]
TOOLS = {"Dò-sau": (end, re_read), "Chạy lần hai": (dis_r, c2), "Gemini": (dis_g, cg)}; names = list(TOOLS)
base = [pre, free]


def design(sub, shuffle=None):
    return np.column_stack(base + [TOOLS[n][0] if shuffle is None or n != shuffle else np.random.default_rng(7).permutation(TOOLS[n][0]) for n in sub])


# Probability of "Qwen wrong" for every subset of paid tools, fitted on the other folds.
subs = [tuple(c) for k in range(4) for c in combinations(names, k)]; Pr = {s: np.zeros(len(y)) for s in subs}; PrTr = {s: np.zeros((5, len(y))) for s in subs}
for f in range(5):
    tr = fold != f
    for s in subs:
        X = design(s); m = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr]); pv = m.predict_proba(X)[:, 1]; Pr[s][~tr] = pv[~tr]; PrTr[s][f] = pv
o += [f"{len(y)} câu có đủ công cụ: MMMU-Pro {(dom == 'M').sum()}, VMMU {(dom == 'V').sum()}. Chi phí trung bình mỗi câu: đọc lại ${re_read.mean():.4f}, chạy lần hai ${c2.mean():.4f}, Gemini ${cg.mean():.4f}.", "", "## Mỗi tập công cụ, dùng cho mọi câu", "", "| Công cụ trả phí | Chi phí một câu | AUROC MMMU-Pro | AUROC VMMU | Brier |", "|---|---|---|---|---|"]
cost = lambda s: sum(TOOLS[n][1] for n in s) if s else np.zeros(len(y))
for s in subs:
    o.append(f"| {' + '.join(s) or 'Không (Dò-trước + entropy)'} | ${np.mean(cost(s)):.4f} | {A(y[dom == 'M'], Pr[s][dom == 'M']):.3f} | {A(y[dom == 'V'], Pr[s][dom == 'V']):.3f} | {brier_score_loss(y, Pr[s]):.4f} |")


def ce(p, t):
    p = np.clip(p, 1e-4, 1 - 1e-4); return -(t * np.log2(p) + (1 - t) * np.log2(1 - p))


def adaptive(lam):
    """Value of each next tool, by belief bin, learned on the other folds only. Buy the best tool while its expected fall in cross-entropy per dollar exceeds lam."""
    out, spend = np.zeros(len(y)), np.zeros(len(y)); used = np.zeros(3)
    for f in range(5):
        tr = np.where(fold != f)[0]; te = np.where(fold == f)[0]; bins = np.linspace(0, 1, 6)
        def gain(s, n, idx):
            s2 = tuple(sorted(set(s) | {n}, key=names.index)); pa, pb = PrTr[s][f], PrTr[s2][f]; b = np.digitize(pa[idx], bins[1:-1]); g = np.zeros(5)
            for k in range(5):
                q = tr[np.digitize(pa[tr], bins[1:-1]) == k]; g[k] = (ce(pa[q], y[q]) - ce(pb[q], y[q])).mean() if len(q) >= 20 else 0.
            return g[b]
        for i in te:
            s = (); sp = 0.
            while True:
                opts = [n for n in names if n not in s]
                if not opts:
                    break
                v = {n: gain(s, n, np.array([i]))[0] / TOOLS[n][1][i] for n in opts}; n = max(v, key=v.get)
                if v[n] < lam:
                    break
                sp += TOOLS[n][1][i]; used[names.index(n)] += 1; s = tuple(sorted(set(s) | {n}, key=names.index))
            out[i], spend[i] = Pr[s][i], sp
    return out, spend, used / len(y)


def fixed_mix(tool_set, budget, seed=0):
    """Same mean cost, but the paid tool goes to a random share of questions: spending that ignores the belief."""
    r = np.random.default_rng(seed); c = np.mean(cost(tool_set)); share = min(1., budget / c) if c else 0.; on = r.random(len(y)) < share; return np.where(on, Pr[tool_set], Pr[()])


def random_order(budget, seed=0):
    """Tools bought in random order until the mean budget is reached, question by question."""
    r = np.random.default_rng(seed); out = np.zeros(len(y)); spend = 0.
    for i in r.permutation(len(y)):
        s = (); left = budget * len(y) - spend; left /= max(1, 1)
        for n in r.permutation(names):
            if TOOLS[n][1][i] <= budget * 2 and r.random() < .5 and spend + TOOLS[n][1][i] <= budget * len(y):
                s = tuple(sorted(set(s) | {n}, key=names.index)); spend += TOOLS[n][1][i]
        out[i] = Pr[s][i]
    return out


o += ["", "## Chọn theo từng câu, so với cùng mức chi", "", "| λ (bit trên đô) | Chi một câu | Lần dùng Dò-sau / lần hai / Gemini | Tác tử: MMMU-Pro / VMMU | Chi ngẫu nhiên cùng mức: MMMU-Pro / VMMU | Gemini cho ngẫu nhiên cùng mức: MMMU-Pro / VMMU |", "|---|---|---|---|---|---|"]
for lam in (1000, 300, 100, 30, 10, 3):
    p, sp, u = adaptive(lam); b = sp.mean()
    rd = np.mean([random_order(b, s) for s in range(5)], 0); gx = np.mean([fixed_mix(("Gemini",), b, s) for s in range(5)], 0)
    o.append(f"| {lam} | ${b:.4f} | {u[0]:.2f} / {u[1]:.2f} / {u[2]:.2f} | {A(y[dom == 'M'], p[dom == 'M']):.3f} / {A(y[dom == 'V'], p[dom == 'V']):.3f} | {A(y[dom == 'M'], rd[dom == 'M']):.3f} / {A(y[dom == 'V'], rd[dom == 'V']):.3f} | {A(y[dom == 'M'], gx[dom == 'M']):.3f} / {A(y[dom == 'V'], gx[dom == 'V']):.3f} |")
out_ = M.OUT.with_name("agent_tools_01_11.md"); out_.write_text("\n".join(o) + "\n", encoding="utf-8"); print("\n".join(o))
