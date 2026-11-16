"""Experiment 7 of docs/plan_02_11.md: asking the model after its own trace. Development data; the same items train every probe compared here, folds by exam or question.
Rule, fixed in the plan: on top of the internal signals, at least +0.02 AUROC on both languages, pooled interval above 0. Otherwise a reference point.
python scripts/score_ask_02_11.py -> results/thesis/tables/viega/ask_02_11.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression as LR
from sklearn.metrics import roc_auc_score as A
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_light_model_01_11 as M  # noqa: E402
import make_modal_ask_02_11 as K  # noqa: E402

P = M.P; d = M.D(); SD = P.ap.PD / "states_ask/ask"; idx = {(d.sid[i]): i for i in range(len(d.y)) if d.src[i] in ("pilot", "held", "H", "T")}; rows = []
for f in sorted(SD.glob("*.npz")):
    z = np.load(f); q = json.loads(str(z["meta"])); s = q["sid"]
    if s not in idx:
        continue
    L = json.loads(str(z["letters"])); c = K.code(s); yes, no = (L.get("1", 0), L.get("2", 0)) if c == 0 else (L.get("2", 0), L.get("1", 0)); rows.append(dict(sid=s, i=idx[s], code=c, ptrue=yes / (yes + no + 1e-12), mass=yes + no, H=z["H"][4].astype(np.float32)))
ii = np.array([r["i"] for r in rows]); y = d.y[ii]; dom = d.dom[ii]; code = np.array([r["code"] for r in rows]); pt = np.array([r["ptrue"] for r in rows]); H = np.stack([r["H"] for r in rows]); G = d.gid[ii]; u = np.unique(G); fold = np.zeros(len(y), int)
for k, (_, va) in enumerate(GroupKFold(5).split(y, groups=np.random.default_rng(3407).permutation(u.max() + 1)[np.searchsorted(u, G)])):
    fold[va] = k


def cv(X, yy=None, c=1.):
    yy = y if yy is None else yy; s = np.zeros(len(y)); X = X.reshape(len(y), -1)
    for k in range(5):
        s[fold == k] = make_pipeline(StandardScaler(), LR(C=c, max_iter=3000)).fit(X[fold != k], yy[fold != k]).decision_function(X[fold == k])
    return s


def row(nm, s):
    return f"| {nm} | {A(y[dom == 'M'], s[dom == 'M']):.3f} | {A(y[dom == 'V'], s[dom == 'V']):.3f} | {A(y, s):.3f} |"


def gain(s, b, B=2000):
    g = np.unique(G); pos = {x: np.where(G == x)[0] for x in g}; r = np.random.default_rng(3407); v = []
    for _ in range(B):
        i = np.concatenate([pos[x] for x in r.choice(g, len(g))])
        if 0 < y[i].sum() < len(i):
            v.append(A(y[i], s[i]) - A(y[i], b[i]))
    return np.percentile(v, [2.5, 97.5])


end16, end20, pre = np.asarray(d.H[ii, 4, 2], np.float32), np.asarray(d.H[ii, 4, 3], np.float32), np.asarray(d.H[ii, 0, 5], np.float32); fe = d.F[ii]; s16, s20, sp, sf = cv(end16, c=.001), cv(end20, c=.001), cv(pre, c=.001), cv(fe); base = cv(np.column_stack([sp, s20, sf]))
o = ["# Hỏi thẳng mô hình sau lời giải (thăm dò, không phải kết quả giữ riêng)", "", f"{len(y)} câu: MMMU-Pro {(dom == 'M').sum()}, VMMU {(dom == 'V').sum()}. Tổng xác suất đặt vào hai chữ số: trung vị {np.median([r['mass'] for r in rows]):.3f}.", "", "| Tín hiệu | MMMU-Pro | VMMU | Gộp |", "|---|---|---|---|", row("Tự đánh giá: 1 − P(đúng)", 1 - pt)]
for c_ in (0, 1):
    m = code == c_; o.append(f"| Tự đánh giá, mã {c_} ({m.sum()} câu) | {A(y[m & (dom == 'M')], (1 - pt)[m & (dom == 'M')]):.3f} | {A(y[m & (dom == 'V')], (1 - pt)[m & (dom == 'V')]):.3f} | {A(y[m], (1 - pt)[m]):.3f} |")
ask = {}
for L in (12, 16, 20, 24, 28, 32, 36):
    ask[L] = cv(H[:, L - 1], c=.001); o.append(row(f"Dò-hỏi, lớp {L}", ask[L]))
shv = np.array([[A(y[m_], s_[m_]) for m_ in (dom == "M", dom == "V", np.ones(len(y), bool))] for s_ in (cv(H[:, 19], yy=np.random.default_rng(rep).permutation(y), c=.001) for rep in range(20))]); o += [f"| Dò-hỏi, lớp 20, xáo nhãn 20 lần: trung bình (cao nhất) | {shv[:, 0].mean():.3f} ({shv[:, 0].max():.3f}) | {shv[:, 1].mean():.3f} ({shv[:, 1].max():.3f}) | {shv[:, 2].mean():.3f} ({shv[:, 2].max():.3f}) |", row("Dò-sau, lớp 16, cùng các câu", s16), row("Dò-sau, lớp 20, cùng các câu", s20), row("Dò-trước, lớp 28, cùng các câu", sp), row("Dò-trước + entropy + Dò-sau", base), "", "| Thêm vào Dò-trước + entropy + Dò-sau | MMMU-Pro | VMMU | Gộp [KTC 95%] |", "|---|---|---|---|"]; passed = False
for nm, extra in (("Tự đánh giá", 1 - pt), ("Dò-hỏi, lớp 20", ask[20]), ("Dò-hỏi, lớp 28", ask[28]), ("Tự đánh giá + Dò-hỏi, lớp 20", None)):
    X = np.column_stack([sp, s20, sf, extra] if extra is not None else [sp, s20, sf, 1 - pt, ask[20]]); s = cv(X); c = gain(s, base); dm, dv = A(y[dom == "M"], s[dom == "M"]) - A(y[dom == "M"], base[dom == "M"]), A(y[dom == "V"], s[dom == "V"]) - A(y[dom == "V"], base[dom == "V"]); o.append(f"| {nm} | {dm:+.3f} | {dv:+.3f} | {A(y, s) - A(y, base):+.3f} [{c[0]:+.3f}; {c[1]:+.3f}] |"); passed = passed or (dm >= .02 and dv >= .02 and c[0] > 0)
o += ["", f"Theo quy tắc: {'có công cụ đạt' if passed else 'không có công cụ đạt, chỉ dùng làm mốc so sánh'}."]; text = "\n".join(o) + "\n"; M.OUT.with_name("ask_02_11.md").write_text(text, encoding="utf-8"); print(text)
