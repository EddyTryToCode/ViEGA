"""Experiment 6 of docs/plan_02_11.md: cheap tools on stored data. No GPU, no new call. Exploratory; these sets were already scored once. Even-sha VMMU items stay unloaded.
Tool rule, fixed in the plan: at least +0.02 AUROC on top of Dò-trước + entropy + Dò-sau, interval from resampling exams above 0, on every language where the tool has at least 150 items. Same items, same folds.
python scripts/explore_tools_02_11.py -> results/thesis/tables/viega/tools_02_11.md
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression as LR
from sklearn.metrics import roc_auc_score as A
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_light_model_01_11 as M  # noqa: E402
from src.thesis import paths  # noqa: E402

P = M.P; d = M.D(); Z = np.load(M.C / "layers.npz"); LAY = [6, 12, 16, 20, 24, 28, 32, 36]; a_ = lambda r: (r.get("parsed_answer") or "").strip().upper()
RUN = {"pilot": "E4/thinking/C0", "held": "E4/thinking/C0", "H": "E1/thinking/C0", "X": "E5/thinking/C0", "T": "E3/thinking/C0", "E12": "E12/thinking/SC1", "E11": "E11/thinking/SC1"}; pr = {r: P.ap.preds(r) for r in set(RUN.values())}; G = {**P.ap.preds("E4/gemini_flash/C0"), **P.vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")}
rec = [pr[RUN[d.src[i]]][d.sid[i]] for i in range(len(d.y))]; first = np.isin(d.src, ["pilot", "held", "H", "T", "E12"]); ev = {"MMMU-Pro": d.dom == "M", "VMMU": d.dom == "V"}; y = d.y; out = ["# Công cụ rẻ trên dữ liệu đã lưu (thăm dò 01/11/2026, không phải kết quả giữ riêng)", ""]


def cv(X, mask, yy=None, c=1.):
    yy = y if yy is None else yy; s = np.full(len(y), np.nan); X = X.reshape(len(y), -1)
    for f in range(5):
        tr, te = mask & (d.fold != f), mask & (d.fold == f)
        if te.any():
            s[te] = make_pipeline(StandardScaler(), LR(C=c, max_iter=2000)).fit(X[tr], yy[tr]).decision_function(X[te])
    return s


def gain(s, b, m, B=1500):
    g = np.unique(d.gid[m]); pos = {x: np.where(m & (d.gid == x))[0] for x in g}; r = np.random.default_rng(3407); v = []
    for _ in range(B):
        i = np.concatenate([pos[x] for x in r.choice(g, len(g))])
        if 0 < y[i].sum() < len(i):
            v.append(A(y[i], s[i]) - A(y[i], b[i]))
    return np.percentile(v, [2.5, 97.5])


train_all = first | (d.src == "X"); free = cv(d.F, train_all); pre, end = Z["0_5"], Z["4_2"]; base_cols = np.column_stack([pre, end, np.nan_to_num(free)])
# 1. Second opinions already on disk
OP = {"Lấy mẫu lại, nhiệt độ 0,6": ["E11/thinking/SC1"], "Câu lệnh tiếng Anh": ["E7/thinking/EN"], "Tự mô tả trước khi giải": ["E2/thinking/I5", "E3/thinking/I5", "E4/thinking/I5"], "Chạy lại cùng cấu hình": ["E1R/thinking/C0"], "Đề cắt, chữ + hình": ["E1/thinking/C1__human"], "Đề cắt, thêm mô tả": ["E1/thinking/C2__human"], "Chỉ chữ + mô tả, tự động": ["E3/thinking/C3__auto"], "Chỉ chữ, không hình": ["E1/thinking/C4__human"], "Qwen 4B": ["E8/thinking4b/C0"], "Lấy mẫu, nhiệt độ cao hơn": ["E9/thinking/SC2"]}
bb = {**json.load(open(P.ap.PD / "bb_L1.json")), **json.load(open(P.ap.PD / "bb_mmmu.json"))}
def op_answers(name):
    out_ = {}
    if name == "Trả lời thẳng, không nghĩ":
        for s, b in bb.items():
            dd = b.get("dist_direct") or {}
            if dd:
                out_[s] = (max(dd, key=dd.get).strip().upper(), 0)
        return out_
    if name == "Gemini đã lưu":
        return {s: (a_(r), 0) for s, r in G.items() if a_(r)}
    for run in OP[name]:
        for s, r in P.ap.preds(run).items():
            if a_(r):
                out_[s] = (a_(r), r.get("completion_tokens") or 0)
    return out_


out += ["## So đáp án với lần chạy khác", "", "Niềm tin gốc: Dò-trước + entropy + Dò-sau, học lại trên đúng những câu có công cụ.", "", "| Công cụ | Bộ đề | Câu | Khác | P(sai khi khác) | P(sai khi giống) | Một mình | Gốc → thêm | Hiệu [KTC 95%] | Token thêm |", "|---|---|---|---|---|---|---|---|---|---|"]; passed = {}
for name in list(OP) + ["Trả lời thẳng, không nghĩ", "Gemini đã lưu"]:
    ans = op_answers(name); dis = np.full(len(y), np.nan); tk = np.full(len(y), np.nan)
    for i in np.where(first)[0]:
        if d.sid[i] in ans and a_(rec[i]) and ans[d.sid[i]][0]:
            dis[i] = float(a_(rec[i]) != ans[d.sid[i]][0]); tk[i] = ans[d.sid[i]][1]
    for k, m0 in ev.items():
        m = m0 & ~np.isnan(dis)
        if m.sum() < 60 or y[m].sum() < 10 or (dis[m] == 1).sum() < 5:
            continue
        b = cv(base_cols, m); s = cv(np.column_stack([base_cols, np.nan_to_num(dis)]), m); c = gain(s, b, m); dl = A(y[m], s[m]) - A(y[m], b[m]); passed.setdefault(name, []).append((k, m.sum(), dl, c[0]))
        out.append(f"| {name} | {k} | {m.sum()} | {dis[m].mean():.3f} | {y[m & (dis == 1)].mean():.3f} | {y[m & (dis == 0)].mean():.3f} | {A(y[m], dis[m]):.3f} | {A(y[m], b[m]):.3f} → {A(y[m], s[m]):.3f} | {dl:+.3f} [{c[0]:+.3f}; {c[1]:+.3f}] | {np.nanmean(tk[m]):.0f} |")
out += ["", "Đạt quy tắc (ít nhất +0,02, cận dưới trên 0, mọi bộ đề có từ 150 câu): " + (", ".join(n for n, v in passed.items() if all(x[2] >= .02 and x[3] > 0 for x in v if x[1] >= 150) and any(x[1] >= 150 for x in v)) or "không có") + ".", ""]
# 2. Reading the words of the trace
txt = [(r.get("reasoning_content") or "") for r in rec]; CONC = re.compile(r"(?:answer|đáp án|option|choice|phương án)\s*(?:should be|must be|would be|is|là|:|=|đúng là)?\s*\(?\{?\*{0,2}([A-J])\b", re.I)
def flips(t):
    m = [x.upper() for x in CONC.findall(t)]; w = len(t.split()) or 1
    sw = sum(a != b for a, b in zip(m, m[1:])); return [np.log1p(len(m)), len(set(m)), np.log1p(sw), sw / (len(m) or 1), m.count(m[-1]) / len(m) if m else 0, np.log1p(w), np.log1p(len(re.findall(r"\b(?:wait|hmm|actually|however|nhưng|khoan)\b", t, re.I))), float(bool(m))]
FL = np.array([flips(t) for t in txt]); fl = cv(FL, train_all | (d.src == "E11"))
vec_oof = np.full(len(y), np.nan); shuf = np.full(len(y), np.nan); pool = train_all | (d.src == "E11")
for f in range(5):
    tr, te = np.where(pool & (d.fold != f))[0], np.where(pool & (d.fold == f))[0]; v = TfidfVectorizer(max_features=60000, ngram_range=(1, 2), sublinear_tf=True, min_df=3, dtype=np.float32); Xt = v.fit_transform([txt[i][-6000:] for i in tr]); Xe = v.transform([txt[i][-6000:] for i in te]); vec_oof[te] = LR(C=1., max_iter=500).fit(Xt, y[tr]).decision_function(Xe); shuf[te] = LR(C=1., max_iter=500).fit(Xt, np.random.default_rng(f).permutation(y[tr])).decision_function(Xe); print("tfidf", f, flush=True)
out += ["## Đọc chữ của lời giải, không dùng trạng thái ẩn", "", "| Tín hiệu | MMMU-Pro | VMMU |", "|---|---|---|"]; E_ = {k: m & first for k, m in ev.items()}
sc = {"Số lần đổi đáp án và đặc trưng chữ": fl, "Từ và cụm từ (TF-IDF, 6.000 ký tự cuối)": vec_oof, "Từ và cụm từ, xáo nhãn": shuf, "Số token": cv(np.log1p(d.ln), train_all | (d.src == "E11")), "Dò-sau": end, "Dò-trước": pre}
for nm, s in sc.items():
    out.append(f"| {nm} | {A(y[E_['MMMU-Pro']], s[E_['MMMU-Pro']]):.3f} | {A(y[E_['VMMU']], s[E_['VMMU']]):.3f} |")
out += ["", "| Thêm vào Dò-trước + entropy + Dò-sau | MMMU-Pro | VMMU |", "|---|---|---|"]
for nm, s in (("Số lần đổi đáp án và đặc trưng chữ", fl), ("Từ và cụm từ", vec_oof)):
    cell = []
    for k, m in E_.items():
        b, t = cv(base_cols, m), cv(np.column_stack([base_cols, np.nan_to_num(s)]), m); c = gain(t, b, m); cell.append(f"{A(y[m], b[m]):.3f} → {A(y[m], t[m]):.3f}, {A(y[m], t[m]) - A(y[m], b[m]):+.3f} [{c[0]:+.3f}; {c[1]:+.3f}]")
    out.append(f"| {nm} | {cell[0]} | {cell[1]} |")
# 3. Pairs: one question, one right trace, one wrong
fi = {s: i for i, s in enumerate(d.sid) if d.src[i] in ("pilot", "held", "T")}; sec = np.where(d.src == "E11")[0]; all_pairs = np.array([(fi[d.sid[i]], i) for i in sec if d.sid[i] in fi]); pairs = all_pairs[y[all_pairs[:, 0]] != y[all_pairs[:, 1]]]
def within(s):
    c = s.copy(); g = np.isin(d.src, ["pilot", "held", "T"]); c[d.src == "E11"] -= np.nanmean(s[sec]); c[g] -= np.nanmean(s[g]); w_ = np.where(y[pairs[:, 0]] == 1, pairs[:, 0], pairs[:, 1]); r_ = np.where(y[pairs[:, 0]] == 1, pairs[:, 1], pairs[:, 0]); h = (c[w_] > c[r_]).astype(float) + .5 * (c[w_] == c[r_]); rg = np.random.default_rng(3407); v = [h[rg.integers(0, len(h), len(h))].mean() for _ in range(3000)]; return h.mean(), np.percentile(v, 2.5), np.percentile(v, 97.5)
out += ["", f"## Cùng một câu, hai lời giải, một đúng một sai ({len(pairs)} cặp trong {len(all_pairs)} câu)", "", "| Tín hiệu | P(lời giải sai có điểm cao hơn) [KTC 95%] |", "|---|---|"]
for li, L in enumerate(LAY):
    v = within(Z[f"4_{li}"]); out.append(f"| Sau khi nghĩ, lớp {L} | {v[0]:.3f} [{v[1]:.3f}; {v[2]:.3f}] |")
for nm, s in (("Trước khi nghĩ, lớp 28 (đối chứng, phải quanh 0,5)", pre), ("75% lời giải, lớp 20", Z["3_3"]), ("Đặc trưng chữ", fl), ("Từ và cụm từ", vec_oof), ("Số token", sc["Số token"])):
    v = within(s); out.append(f"| {nm} | {v[0]:.3f} [{v[1]:.3f}; {v[2]:.3f}] |")
# 4. Probe trained on the difference between two traces of one question
Xe = np.asarray(d.H[:, 4, 3], np.float32); run_shift = (Xe[all_pairs[:, 1]] - Xe[all_pairs[:, 0]]).mean(0); sd = Xe.std(0) + 1e-6; dd = (Xe[pairs[:, 1]] - Xe[pairs[:, 0]] - run_shift) / sd; sign = np.where(y[pairs[:, 1]] == 1, 1., -1.); fp = d.fold[pairs[:, 0]]; ps = np.full(len(y), np.nan); acc = np.zeros(len(pairs)); cres = {}
for c_ in (1e-4, 1e-3, 1e-2):
    pr_s = np.full(len(y), np.nan); h = np.zeros(len(pairs))
    for f in range(5):
        tr, te = fp != f, fp == f; Xd = np.vstack([dd[tr] * sign[tr, None], -dd[tr] * sign[tr, None]]); yd = np.r_[np.ones(tr.sum()), np.zeros(tr.sum())]; m_ = LR(C=c_, fit_intercept=False, max_iter=2000).fit(Xd, yd); h[te] = (dd[te] @ m_.coef_[0] * sign[te] > 0); q = d.fold == f; pr_s[q] = (Xe[q] / sd) @ m_.coef_[0]
    cres[c_] = (h.mean(), pr_s)
best = max(cres, key=lambda k: cres[k][0]); ps = cres[best][1]; rg = np.random.default_rng(1); shufacc = []
for rep in range(20):
    sg = rg.choice([-1., 1.], len(pairs)); h = np.zeros(len(pairs))
    for f in range(5):
        tr, te = fp != f, fp == f; Xd = np.vstack([dd[tr] * sg[tr, None], -dd[tr] * sg[tr, None]]); yd = np.r_[np.ones(tr.sum()), np.zeros(tr.sum())]; m_ = LR(C=best, fit_intercept=False, max_iter=500).fit(Xd, yd); h[te] = (dd[te] @ m_.coef_[0] * sign[te] > 0)
    shufacc.append(h.mean())
cell = []
for k, m in E_.items():
    b, t = cv(base_cols, m), cv(np.column_stack([base_cols, np.nan_to_num(ps)]), m); c = gain(t, b, m); cell.append(f"{k}: {A(y[m], ps[m]):.3f}; thêm vào gốc {A(y[m], b[m]):.3f} → {A(y[m], t[m]):.3f}, {A(y[m], t[m]) - A(y[m], b[m]):+.3f} [{c[0]:+.3f}; {c[1]:+.3f}]")
out += ["", "## Bộ dò học riêng cho lỗi của lời giải (lớp 20, học trên hiệu giữa hai lời giải)", "", f"Theo C: " + ", ".join(f"{k}: {v[0]:.3f}" for k, v in cres.items()) + f". Chọn C = {best} trên chính các phần ngoài, nên số này lạc quan. Xáo chiều cặp 20 lần: {np.mean(shufacc):.3f}, cao nhất {np.max(shufacc):.3f}.", "", "AUROC trên toàn bộ câu: " + "; ".join(cell) + "."]
# 5. One model for both languages or one each
out += ["", "## Học chung hai bộ đề hay học riêng", "", "| Tín hiệu | Chung: MMMU-Pro / VMMU | Riêng: MMMU-Pro / VMMU |", "|---|---|---|"]
for nm, pos, li in (("Dò-trước, lớp 28", 0, 5), ("Dò-sau, lớp 16", 4, 2), ("Dò-sau, lớp 20", 4, 3)):
    s = np.full(len(y), np.nan); X_ = d.H[:, pos, li]
    for k, m in ev.items():
        for f in range(5):
            tr, te = np.where(m & (d.fold != f) & (d.src != "E11"))[0], np.where(m & (d.fold == f) & first)[0]; s[te] = make_pipeline(StandardScaler(), LR(C=.001, max_iter=3000)).fit(np.asarray(X_[tr], np.float32), y[tr]).decision_function(np.asarray(X_[te], np.float32))
    sh = Z[f"{pos}_{li}"]; out.append(f"| {nm} | {A(y[E_['MMMU-Pro']], sh[E_['MMMU-Pro']]):.3f} / {A(y[E_['VMMU']], sh[E_['VMMU']]):.3f} | {A(y[E_['MMMU-Pro']], s[E_['MMMU-Pro']]):.3f} / {A(y[E_['VMMU']], s[E_['VMMU']]):.3f} |")
M.OUT.with_name("tools_02_11.md").write_text("\n".join(out) + "\n", encoding="utf-8"); print("\n".join(out))
