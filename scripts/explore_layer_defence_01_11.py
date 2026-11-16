"""What can the stored data already say about 'why this layer'? Exploratory, 01/11/2026, on data already scored once. Even-sha VMMU items stay unloaded.
  1. Set of layers that cannot be told apart from the best (paired, exams resampled), and how often each layer ranks first.
  2. How stable a choice made on half of the exams is on the other half.
  3. Information in bits: H(y) minus the out-of-fold cross-entropy after calibrating on the other folds, per signal.
  4. Tool coverage and the answer-disagreement tools that need no state: second run, stored Gemini answer.
  5. Width of paired intervals at the sample sizes the plan could afford.
python scripts/explore_layer_defence_01_11.py -> results/thesis/tables/viega/layer_defence_01_11.md
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as A

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_light_model_01_11 as M  # noqa: E402
from src.thesis import paths  # noqa: E402

P = M.P; d = M.D(); LAYERS = [6, 12, 16, 20, 24, 28, 32, 36]; POS = {"trước khi nghĩ": 0, "25%": 1, "50%": 2, "75%": 3, "sau khi nghĩ": 4}; o = ["# Vì sao chọn lớp này? (thăm dò 01/11/2026, không phải kết quả giữ riêng)", ""]


def job(a):
    pos, li, f = a; te = np.where(d.fold == f)[0]; tr = M.train_rows(d, f, True); return pos, li, te, M.fit_pred(d.H[:, pos, li], d.y, tr, te)


with mp.get_context("fork").Pool(7) as p:
    S = {}
    for pos, li, te, s in p.imap_unordered(job, [(pos, li, f) for pos in POS.values() for li in range(8) for f in range(5)]):
        S.setdefault((pos, li), np.full(len(d.y), np.nan))[te] = s
np.savez(M.C / "layers.npz", **{f"{k[0]}_{k[1]}": v for k, v in S.items()})
ev = {"MMMU-Pro": d.ev_m, "VMMU": d.ev_v}
g_all = {k: np.unique(d.gid[m]) for k, m in ev.items()}; pos_of = {k: {x: np.where(m & (d.gid == x))[0] for x in g_all[k]} for k, m in ev.items()}


def boot_auc(scores, k, B=1000, seed=3407):
    """B resamples of exams, AUROC of every column in scores. Returns B x columns."""
    r = np.random.default_rng(seed); out = np.zeros((B, scores.shape[0])); y = d.y
    for b in range(B):
        i = np.concatenate([pos_of[k][x] for x in r.choice(g_all[k], len(g_all[k]))]); yy = y[i]
        rk = scores[:, i].argsort(1).argsort(1); n1 = yy.sum(); n0 = len(i) - n1; out[b] = (rk[:, yy == 1].sum(1) + n1 - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


for pname, pos in (("trước khi nghĩ", 0), ("sau khi nghĩ", 4)):
    o += [f"## Lớp, {pname}", "", "| Bộ đề | AUROC theo lớp (6, 12, 16, 20, 24, 28, 32, 36) | Tập không phân biệt được với lớp tốt nhất | Tần suất đứng đầu |", "|---|---|---|---|"]
    for k, m in ev.items():
        Z = np.stack([S[pos, li] for li in range(8)]); B = boot_auc(Z, k); point = np.array([A(d.y[m], z[m]) for z in Z]); best = point.argmax(); diff = B[:, best:best + 1] - B; hi = np.percentile(diff, 95, axis=0); conf = [LAYERS[i] for i in range(8) if hi[i] >= 0 and np.percentile(diff[:, i], 5) <= 0 or i == best]; top = np.bincount(B.argmax(1), minlength=8) / len(B)
        o.append(f"| {k} | {' '.join(f'{x:.3f}' for x in point)} | {conf} | {' '.join(f'{LAYERS[i]}:{top[i]:.2f}' for i in np.argsort(-top)[:3])} |")
    o.append("")
    r = np.random.default_rng(1); hit = []; regret = []; Zall = np.stack([S[pos, li] for li in range(8)]); both = d.ev_m | d.ev_v; ids = np.unique(d.gid[both])
    for _ in range(200):
        r.shuffle(ids); a, b = ids[:len(ids) // 2], ids[len(ids) // 2:]; ma, mb = both & np.isin(d.gid, a), both & np.isin(d.gid, b); pa = [A(d.y[ma], z[ma]) for z in Zall]; pb = [A(d.y[mb], z[mb]) for z in Zall]; i = int(np.argmax(pa)); hit.append(LAYERS[i]); regret.append(max(pb) - pb[i])
    v, c = np.unique(hit, return_counts=True); o += [f"Chọn lớp trên nửa số đề rồi đo trên nửa còn lại, 200 lần: chọn {dict(zip(v.tolist(), c.tolist()))}; mất so với lớp tốt nhất của nửa kia: trung bình {np.mean(regret):.4f}, phân vị 95 {np.percentile(regret, 95):.4f}.", ""]


def bits(s, m):
    """Out-of-fold information: calibrate on the other folds, H(y) - cross-entropy on this fold, in bits."""
    ce = np.zeros(len(d.y))
    for f in range(5):
        t = m & (d.fold != f); q = m & (d.fold == f); c = LogisticRegression(C=1e4).fit(s[t, None], d.y[t]); pr = np.clip(c.predict_proba(s[q, None])[:, 1], 1e-6, 1 - 1e-6); ce[q] = -(d.y[q] * np.log2(pr) + (1 - d.y[q]) * np.log2(1 - pr))
    py = d.y[m].mean(); h = -(py * np.log2(py) + (1 - py) * np.log2(1 - py)); return h, ce[m].mean()


L = np.load(M.C / "linear.npz"); o += ["## Thông tin, tính bằng bit mỗi câu", "", "| Tín hiệu | MMMU-Pro: bit (phần trăm của H(nhãn)) | VMMU: bit (phần trăm của H(nhãn)) |", "|---|---|---|"]
E8 = np.stack([S[4, li] for li in range(8)]); z8 = ((E8 - E8.mean(1, keepdims=True)) / E8.std(1, keepdims=True)).mean(0)
for nm, s in (("Dò-trước", S[0, 5]), ("Dò-sau", S[4, 2]), ("Dò-sau, trung bình 8 lớp", z8), ("Chỉ entropy và số token", L["free|1|None|0|0"]), ("Dò-trước + Dò-sau + entropy", L["all|1|None|0|0"])):
    a = bits(s, d.ev_m); b = bits(s, d.ev_v); o.append(f"| {nm} | {a[0] - a[1]:.3f} ({(a[0] - a[1]) / a[0] * 100:.1f}%) | {b[0] - b[1]:.3f} ({(b[0] - b[1]) / b[0] * 100:.1f}%) |")

# Answer-disagreement tools, no states needed
def pa(run):
    return P.ap.preds(run)
ans = {r: {s: (x.get("parsed_answer") or "").strip().upper() for s, x in pa(r).items()} for r in ("E4/thinking/C0", "E3/thinking/C0", "E11/thinking/SC1", "E1/thinking/C0", "E12/thinking/SC1", "E5/thinking/C0")}
gm, gv = P.ap.preds("E4/gemini_flash/C0"), P.vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")
gem_ans = {s: (x.get("parsed_answer") or "").strip().upper() for src in (gm, gv) for s, x in src.items()}
run_of = {"pilot": "E4/thinking/C0", "held": "E4/thinking/C0", "H": "E1/thinking/C0", "T": "E3/thinking/C0", "E12": "E12/thinking/SC1"}
idx = np.where(d.ev_m | d.ev_v)[0]; dis_g = np.full(len(d.y), np.nan); dis_r = np.full(len(d.y), np.nan)
for i in idx:
    s = d.sid[i]; a = ans[run_of[d.src[i]]].get(s, "")
    if s in gem_ans and a and gem_ans[s]:
        dis_g[i] = float(a != gem_ans[s])
    if d.src[i] != "E12" and s in ans["E11/thinking/SC1"] and a:
        dis_r[i] = float(a != ans["E11/thinking/SC1"][s])
o += ["", "## Công cụ so đáp án, không cần trạng thái", "", "| Công cụ | Bộ đề | Số câu | Khác nhau | P(sai khi khác) | P(sai khi giống) | AUROC một mình | Cộng vào Dò-sau |", "|---|---|---|---|---|---|---|---|"]
for nm, dis in (("Khác đáp án Gemini đã lưu", dis_g), ("Khác lần chạy thứ hai", dis_r)):
    for k, m in ev.items():
        q = m & ~np.isnan(dis)
        if q.sum() < 50:
            continue
        Z = np.column_stack([S[4, 2], dis]); st = np.zeros(len(d.y))
        for f in range(5):
            tr = q & (d.fold != f); te = q & (d.fold == f); st[te] = LogisticRegression(C=1.0).fit(Z[tr], d.y[tr]).decision_function(Z[te])
        o.append(f"| {nm} | {k} | {q.sum()} | {dis[q].mean():.3f} | {d.y[q & (dis == 1)].mean():.3f} | {d.y[q & (dis == 0)].mean():.3f} | {A(d.y[q], dis[q]):.3f} | {A(d.y[q], S[4, 2][q]):.3f} → {A(d.y[q], st[q]):.3f} |")

# Widths
o += ["", "## Độ rộng khoảng tin cậy của hiệu AUROC giữa hai lớp kề nhau (lấy mẫu lại, ước tính)", "", "| Số câu | Sau khi nghĩ, lớp 16 và 20: nửa độ rộng KTC 95% | Trước khi nghĩ, lớp 24 và 28 |", "|---|---|---|"]
for n in (270, 500, 748, 1130, 1730):
    r = np.random.default_rng(n); pool = np.where(d.ev_m | d.ev_v)[0]; v, w = [], []
    for _ in range(400):
        i = r.choice(pool, n); v.append(A(d.y[i], S[4, 2][i]) - A(d.y[i], S[4, 3][i])); w.append(A(d.y[i], S[0, 4][i]) - A(d.y[i], S[0, 5][i]))
    o.append(f"| {n} | ±{(np.percentile(v, 97.5) - np.percentile(v, 2.5)) / 2:.3f} | ±{(np.percentile(w, 97.5) - np.percentile(w, 2.5)) / 2:.3f} |")
M.OUT.with_name("layer_defence_01_11.md").write_text("\n".join(o) + "\n", encoding="utf-8"); print("\n".join(o))
