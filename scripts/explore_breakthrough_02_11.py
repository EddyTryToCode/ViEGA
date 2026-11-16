"""Ideas with a mechanism, tested free on stored data before any money is spent. Exploratory, 01/11/2026, on sets already scored once. Even-sha VMMU items stay unloaded.
  1. Arbiter: when Qwen and Gemini disagree, can internal signals tell who is right, so that the pair beats Gemini alone?
  2. Sword behind the shield: when they agree, do internal signals find the questions both get wrong?
  3. Hidden knowledge: when Qwen is wrong, does its final state or its own second choice know the right letter?
  4. A second feature extractor: does the pre-thinking state of Qwen 4B, one forward pass and no thinking, add to the 8B signals?
  5. No re-read: Dò-trước + entropy + words of the trace against Dò-sau.
python scripts/explore_breakthrough_02_11.py -> results/thesis/tables/viega/breakthrough_02_11.md
"""
from __future__ import annotations

import json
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

P = M.P; d = M.D(); Z = np.load(M.C / "layers.npz"); a_ = lambda r: (r.get("parsed_answer") or "").strip().upper(); y = d.y; o = ["# Ý tưởng có cơ chế, thử trên dữ liệu đã lưu (thăm dò 01/11/2026, không phải kết quả giữ riêng)", ""]
RUN = {"pilot": "E4/thinking/C0", "held": "E4/thinking/C0", "H": "E1/thinking/C0", "X": "E5/thinking/C0", "T": "E3/thinking/C0", "E12": "E12/thinking/SC1", "E11": "E11/thinking/SC1"}; pr = {r: P.ap.preds(r) for r in set(RUN.values())}; G = {**P.ap.preds("E4/gemini_flash/C0"), **P.vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")}
rec = [pr[RUN[d.src[i]]][d.sid[i]] for i in range(len(y))]; first = np.isin(d.src, ["pilot", "held", "H", "T", "E12"]); dom = d.dom
qa = np.array([a_(r) for r in rec]); ga = np.array([a_(G[s]) if s in G else "" for s in d.sid]); gt = np.array([str(r.get("ground_truth") or "").strip().upper() for r in rec]); gw = np.array([float(not P.data.as_bool(G[s]["is_correct"])) if s in G else np.nan for s in d.sid]); gtok = np.array([np.log1p(G[s].get("completion_tokens") or 0) if s in G else 0. for s in d.sid])
pre, end = Z["0_5"], np.mean([(Z[f"4_{i}"] - np.nanmean(Z[f"4_{i}"])) / np.nanstd(Z[f"4_{i}"]) for i in range(8)], 0); ok = first & (qa != "") & (ga != "") & ~np.isnan(gw)


def cvm(X, t, mask, c=1.):
    s = np.full(len(y), np.nan); X = X.reshape(len(y), -1)
    for f in range(5):
        tr, te = mask & (d.fold != f), mask & (d.fold == f)
        if te.any() and len(set(t[tr])) > 1:
            s[te] = make_pipeline(StandardScaler(), LR(C=c, max_iter=2000)).fit(X[tr], t[tr]).predict_proba(X[te])[:, 1]
    return s


free = cvm(d.F, y, first | (d.src == "X")); feats = np.column_stack([pre, end, np.nan_to_num(free), np.log1p(d.ln), gtok])
def boot(fn, m, B=2000):
    g = np.unique(d.gid[m]); pos = {x: np.where(m & (d.gid == x))[0] for x in g}; r = np.random.default_rng(3407); v = []
    for _ in range(B):
        v.append(fn(np.concatenate([pos[x] for x in r.choice(g, len(g))])))
    return np.percentile(v, [2.5, 97.5])


# 1. Arbiter
dis = ok & (qa != ga); o += ["## 1. Trọng tài khi hai mô hình khác đáp án", "", "| Bộ đề | Câu | Qwen đúng | Gemini đúng | Khác nhau | Trong câu khác: Qwen đúng / Gemini đúng | Trọng tài chọn Qwen | Độ chính xác trọng tài | Hiệu với Gemini [KTC 95%] | Trần biết trước |", "|---|---|---|---|---|---|---|---|---|---|"]
for k in "MV":
    m = ok & (dom == k); q = dis & (dom == k); qr, gr = 1 - y, 1 - gw; pq = cvm(feats, qr, q); pg = cvm(feats, gr, q); pick_q = np.zeros(len(y), bool); pick_q[q] = pq[q] > pg[q]
    res = np.where(pick_q, qr, gr); per = res - gr; c = boot(lambda i: per[i].mean(), m)
    o.append(f"| {'MMMU-Pro' if k == 'M' else 'VMMU'} | {m.sum()} | {qr[m].mean():.3f} | {gr[m].mean():.3f} | {q.sum() / m.sum():.3f} | {qr[q].mean():.3f} / {gr[q].mean():.3f} | {pick_q[q].mean():.3f} | {res[m].mean():.3f} | {per[m].mean():+.3f} [{c[0]:+.3f}; {c[1]:+.3f}] | {np.maximum(qr, gr)[m].mean():.3f} |")
shp = []
for rep in range(5):
    t = (1 - y).copy(); rg = np.random.default_rng(rep); idx = np.where(dis)[0]; t[idx] = rg.permutation(t[idx]); ps = cvm(feats, t, dis); pick = np.zeros(len(y), bool); pick[dis] = ps[dis] > .5; shp.append((np.where(pick, 1 - y, 1 - gw)[ok].mean() - (1 - gw)[ok].mean()))
o += ["", f"Đối chứng, xáo nhãn phần học 5 lần: hiệu trung bình {np.mean(shp):+.3f}."]
# 2. Sword behind the shield
agr = ok & (qa == ga); o += ["", "## 2. Khi hai mô hình cùng đáp án, tín hiệu nội bộ có tìm được câu cả hai cùng sai không?", "", "| Tín hiệu | MMMU-Pro | VMMU |", "|---|---|---|"]; sig = {"Dò-trước": pre, "Dò-sau, trung bình 8 lớp": end, "Entropy và số token": free, "Số token Gemini": gtok, "Tất cả (học lại)": cvm(feats, y, agr)}
o.append(f"| Tỉ lệ sai trong các câu cùng đáp án | {y[agr & (dom == 'M')].mean():.3f} ({(agr & (dom == 'M')).sum()} câu) | {y[agr & (dom == 'V')].mean():.3f} ({(agr & (dom == 'V')).sum()} câu) |")
for nm, s in sig.items():
    o.append(f"| {nm} | {A(y[agr & (dom == 'M')], s[agr & (dom == 'M')]):.3f} | {A(y[agr & (dom == 'V')], s[agr & (dom == 'V')]):.3f} |")
# 3. Hidden knowledge
o += ["", "## 3. Khi Qwen sai, nó có biết đáp án đúng không?", "", "Chỉ xét câu sai. Xếp hạng các chữ cái khác đáp án đã chọn; đối chiếu với mức tần suất chữ cái.", "", "| Nguồn | MMMU-Pro: trúng / mức tần suất | VMMU: trúng / mức tần suất |", "|---|---|---|"]
bb = {**json.load(open(P.ap.PD / "bb_L1.json")), **json.load(open(P.ap.PD / "bb_mmmu.json"))}; let = np.array(list("ABCDEFGHIJ"))
def eval_rank(prob_fn, name):
    cell = []
    for k in "MV":
        hit, base = [], []; rows = np.where(first & (dom == k) & (y == 1) & np.isin(gt, let) & np.isin(qa, let))[0]
        for f in range(5):
            tr = np.where(first & (dom == k) & (d.fold != f) & np.isin(gt, let))[0]; te = rows[d.fold[rows] == f]; cnt = np.array([(gt[tr] == l).sum() for l in let], float); P_ = prob_fn(tr, te, k)
            for j, i in enumerate(te):
                mask = let != qa[i]; v = P_[j] * mask if P_ is not None else None; hit.append(let[v.argmax()] == gt[i] if v is not None else np.nan); base.append(let[(cnt * mask).argmax()] == gt[i])
        cell.append(f"{np.nanmean(hit):.3f} / {np.mean(base):.3f} ({len(hit)} câu)")
    o.append(f"| {name} | {cell[0]} | {cell[1]} |")
def state(pos, li):
    X = d.H[:, pos, li]
    def fn(tr, te, k):
        c = make_pipeline(StandardScaler(), LR(C=.001, max_iter=800)).fit(np.asarray(X[tr], np.float32), gt[tr]); pv = np.zeros((len(te), 10)); pv[:, [list(let).index(x) for x in c.classes_]] = c.predict_proba(np.asarray(X[te], np.float32)); return pv
    return fn
def second(tr, te, k):
    pv = np.zeros((len(te), 10))
    for j, i in enumerate(te):
        dd = (bb.get(d.sid[i]) or {}).get("dist_after") or {}
        for l, v in dd.items():
            if l.upper() in let:
                pv[j, list(let).index(l.upper())] = v
    return pv
for nm, fn in (("Lựa chọn thứ hai của chính mô hình sau khi nghĩ", second), ("Trạng thái sau khi nghĩ, lớp 28", state(4, 5)), ("Trạng thái sau khi nghĩ, lớp 16", state(4, 2)), ("Trạng thái trước khi nghĩ, lớp 28 (đối chứng)", state(0, 5))):
    eval_rank(fn, nm)
# 4. Second feature extractor
dir4 = P.ap.PD / "states_4b/E8__thinking4b__C0"; ids = [i for i in np.where(first & (dom == "M"))[0] if (dir4 / f"{d.sid[i]}.npz").exists()]; ids = np.array(ids); H4 = {}
for i in ids:
    z = np.load(dir4 / f"{d.sid[i]}.npz"); H4[i] = z["H"]
L4 = json.loads(str(np.load(dir4 / f"{d.sid[ids[0]]}.npz")["meta"]))["layers"]; o += ["", f"## 4. Trạng thái trước khi nghĩ của Qwen 4B, đoán lỗi của Qwen 8B ({len(ids)} câu MMMU-Pro, không cần 4B nghĩ)", "", "| Tín hiệu | AUROC |", "|---|---|"]; mk = np.zeros(len(y), bool); mk[ids] = True
s4 = {}
for li in (len(L4) // 2, len(L4) - 2):
    X = np.zeros((len(y), H4[ids[0]].shape[-1]), np.float32); X[ids] = np.stack([H4[i][0, li].astype(np.float32) for i in ids]); s = np.full(len(y), np.nan)
    for f in range(5):
        tr, te = mk & (d.fold != f), mk & (d.fold == f); s[te] = make_pipeline(StandardScaler(), LR(C=.001, max_iter=2000)).fit(X[tr], y[tr]).decision_function(X[te])
    s4[L4[li]] = s; o.append(f"| 4B, lớp {L4[li]} | {A(y[mk], s[mk]):.3f} |")
best4 = max(s4, key=lambda k: A(y[mk], s4[k][mk])); b0 = cvm(pre, y, mk, 1.); b1 = cvm(np.column_stack([pre, np.nan_to_num(s4[best4])]), y, mk, 1.); c = boot(lambda i: A(y[i], b1[i]) - A(y[i], b0[i]), mk); o.append(f"| 8B Dò-trước → thêm 4B | {A(y[mk], b0[mk]):.3f} → {A(y[mk], b1[mk]):.3f}, {A(y[mk], b1[mk]) - A(y[mk], b0[mk]):+.3f} [{c[0]:+.3f}; {c[1]:+.3f}] |")
b2 = cvm(np.column_stack([pre, end, np.nan_to_num(free)]), y, mk); b3 = cvm(np.column_stack([pre, end, np.nan_to_num(free), np.nan_to_num(s4[best4])]), y, mk); c = boot(lambda i: A(y[i], b3[i]) - A(y[i], b2[i]), mk); o.append(f"| 8B nội bộ → thêm 4B | {A(y[mk], b2[mk]):.3f} → {A(y[mk], b3[mk]):.3f}, {A(y[mk], b3[mk]) - A(y[mk], b2[mk]):+.3f} [{c[0]:+.3f}; {c[1]:+.3f}] |")
# 5. No re-read
txt = [(r.get("reasoning_content") or "") for r in rec]; pool = first | (d.src == "X") | (d.src == "E11"); tf = np.full(len(y), np.nan); tf2 = np.full(len(y), np.nan)
for f in range(5):
    tr, te = np.where(pool & (d.fold != f))[0], np.where(pool & (d.fold == f))[0]; v = TfidfVectorizer(max_features=80000, ngram_range=(1, 2), sublinear_tf=True, min_df=3, dtype=np.float32); Xt = v.fit_transform([txt[i][-6000:] for i in tr]); tf[te] = LR(C=1., max_iter=500).fit(Xt, y[tr]).decision_function(v.transform([txt[i][-6000:] for i in te])); print("tf", f, flush=True)
o += ["", "## 5. Không đọc lại: Dò-trước + entropy + chữ của lời giải", "", "| So sánh | MMMU-Pro | VMMU | Câu mới VMMU |", "|---|---|---|---|"]
E_ = [first & (dom == "M"), first & (dom == "V"), d.src == "E12"]; a0 = cvm(np.column_stack([pre, np.nan_to_num(free)]), y, first); a1 = cvm(np.column_stack([pre, np.nan_to_num(free), tf]), y, first); a2 = Z["4_3"]; a3 = cvm(np.column_stack([pre, np.nan_to_num(free), tf, a2]), y, first)
for nm, s in (("Dò-trước + entropy", a0), ("Dò-trước + entropy + chữ", a1), ("Dò-sau, lớp 20", a2), ("Tất cả", a3)):
    o.append(f"| {nm} | " + " | ".join(f"{A(y[m], s[m]):.3f}" for m in E_) + " |")
cells = []
for m in E_:
    c = boot(lambda i: A(y[i], a1[i]) - A(y[i], a2[i]), m); cells.append(f"{A(y[m], a1[m]) - A(y[m], a2[m]):+.3f} [{c[0]:+.3f}; {c[1]:+.3f}]")
o.append("| Dò-trước + entropy + chữ − Dò-sau | " + " | ".join(cells) + " |")
M.OUT.with_name("breakthrough_02_11.md").write_text("\n".join(o) + "\n", encoding="utf-8"); print("\n".join(o))
