"""A shield with a budget: with Gemini answers already stored (no new call), which questions should the agent check? Exploratory, 01/11/2026, on data already scored once. Even-sha VMMU items stay unloaded.
Belief before checking: Dò-trước + entropy (free) or + Dò-sau. Budget split equally inside each exam set. After checking, belief is refitted on the other folds with the agreement flag.
Selection compared: most uncertain, highest risk, lowest risk, random. Also shows the bits each stage holds and the cost of one Qwen trace against one Gemini call.
python scripts/explore_shield_budget_01_11.py -> results/thesis/tables/viega/shield_budget_01_11.md
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression as LR
from sklearn.metrics import roc_auc_score as A

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_light_model_01_11 as M  # noqa: E402
from src.thesis import paths  # noqa: E402

P = M.P; d = M.D(); Z = np.load(M.C / "layers.npz"); L = np.load(M.C / "linear.npz"); a = lambda r: (r.get("parsed_answer") or "").strip().upper()
gm, gv = P.ap.preds("E4/gemini_flash/C0"), P.vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl"); G = {**gm, **gv}
run_of = {"pilot": "E4/thinking/C0", "held": "E4/thinking/C0", "H": "E1/thinking/C0", "T": "E3/thinking/C0", "E12": "E12/thinking/SC1"}; pr = {r: P.ap.preds(r) for r in set(run_of.values())}
idx = np.array([i for i in range(len(d.y)) if d.src[i] in run_of and d.sid[i] in G and a(G[d.sid[i]]) and a(pr[run_of[d.src[i]]][d.sid[i]])]); y = d.y[idx]; dom = d.dom[idx]; fold = d.fold[idx]; sg = d.gid[idx]
agree = np.array([a(pr[run_of[d.src[i]]][d.sid[i]]) == a(G[d.sid[i]]) for i in idx], float); gem_ok = 1 - d.gem[idx]
E8 = np.stack([Z[f"4_{li}"] for li in range(8)]); z8 = ((E8 - E8.mean(1, keepdims=True)) / E8.std(1, keepdims=True)).mean(0)
pre, free, end = Z["0_5"][idx], L["free|1|None|0|0"][idx], z8[idx]


def fit(X):
    o = np.zeros(len(y)); t = {}
    for f in range(5):
        tr = fold != f; o[~tr] = LR(C=1., max_iter=2000).fit(X[tr], y[tr]).predict_proba(X[~tr])[:, 1]
    return o


ce = lambda p, t: -(t * np.log2(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - t) * np.log2(1 - np.clip(p, 1e-4, 1 - 1e-4)))
Hy = lambda q: -(q * np.log2(q) + (1 - q) * np.log2(1 - q))
S = {"Dò-trước + entropy": np.column_stack([pre, free]), "Dò-trước + entropy + Dò-sau": np.column_stack([pre, free, end])}; o = ["# Khiên có ngân sách (thăm dò 01/11/2026, không phải kết quả giữ riêng, Gemini đã lưu)", "", f"{len(y)} câu: MMMU-Pro {(dom == 'M').sum()}, VMMU {(dom == 'V').sum()}. Gemini đúng {gem_ok[dom == 'M'].mean():.3f} / {gem_ok[dom == 'V'].mean():.3f}; Qwen đúng {1 - y[dom == 'M'].mean():.3f} / {1 - y[dom == 'V'].mean():.3f}. Hai mô hình cùng sai: {((y == 1) & (gem_ok == 0))[dom == 'M'].mean():.3f} / {((y == 1) & (gem_ok == 0))[dom == 'V'].mean():.3f}.", "", "## Thông tin nằm ở đâu (bit mỗi câu, phần trăm của H(nhãn))", "", "| Công cụ | MMMU-Pro | VMMU |", "|---|---|---|"]
for nm, X in list(S.items()) + [("Chỉ so đáp án Gemini", agree[:, None]), ("Tất cả", np.column_stack([pre, free, end, agree]))]:
    p = fit(X); o.append(f"| {nm} | {Hy(y[dom == 'M'].mean()) - ce(p, y)[dom == 'M'].mean():.3f} ({(1 - ce(p, y)[dom == 'M'].mean() / Hy(y[dom == 'M'].mean())) * 100:.1f}%) | {Hy(y[dom == 'V'].mean()) - ce(p, y)[dom == 'V'].mean():.3f} ({(1 - ce(p, y)[dom == 'V'].mean() / Hy(y[dom == 'V'].mean())) * 100:.1f}%) |")
for name, X in S.items():
    p0 = fit(X); p1 = fit(np.column_stack([X, agree])); o += ["", f"## Niềm tin ban đầu: {name}", "", f"AUROC khi chưa kiểm: {A(y[dom == 'M'], p0[dom == 'M']):.3f} / {A(y[dom == 'V'], p0[dom == 'V']):.3f}. Kiểm hết: {A(y[dom == 'M'], p1[dom == 'M']):.3f} / {A(y[dom == 'V'], p1[dom == 'V']):.3f}.", "", "| Tỉ lệ câu được kiểm | Chọn bất định nhất: AUROC, CE | Rủi ro cao nhất: AUROC, CE | Rủi ro thấp nhất: AUROC, CE | Ngẫu nhiên (50 lần): AUROC, CE |", "|---|---|---|---|---|"]
    for k in (.1, .2, .3, .5):
        def pick(key, seed=None):
            on = np.zeros(len(y), bool)
            for D in "MV":
                i = np.where(dom == D)[0]; n = int(k * len(i))
                sc = np.random.default_rng(seed).random(len(i)) if key == "rand" else (-np.abs(p0[i] - .5) if key == "unc" else (p0[i] if key == "high" else -p0[i]))
                on[i[np.argsort(-sc)[:n]]] = True
            return np.where(on, p1, p0)
        cell = lambda q: f"{A(y[dom == 'M'], q[dom == 'M']):.3f} / {A(y[dom == 'V'], q[dom == 'V']):.3f}, {ce(q, y).mean():.3f}"
        rnd = [pick("rand", s) for s in range(50)]; ra = np.mean([(A(y[dom == 'M'], q[dom == 'M']), A(y[dom == 'V'], q[dom == 'V']), ce(q, y).mean()) for q in rnd], 0)
        o.append(f"| {k:.0%} | {cell(pick('unc'))} | {cell(pick('high'))} | {cell(pick('low'))} | {ra[0]:.3f} / {ra[1]:.3f}, {ra[2]:.3f} |")
M.OUT.with_name("shield_budget_01_11.md").write_text("\n".join(o) + "\n", encoding="utf-8"); print("\n".join(o))
