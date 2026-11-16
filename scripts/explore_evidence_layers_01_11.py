"""Three questions about the user's agent-with-tools idea, exploratory, 01/11/2026, on data already scored once (never a held-out result). Even-sha VMMU items stay unloaded.
  1. Where does the image reach the last prompt token, and does the probe need it? Real page vs a white page of the same size (states_blank), layer by layer: distance between states, probe AUROC on each, correlation of risks, subject decoding. MMMU-Pro keeps its question text under a white page; in VMMU the question lives in the image, so a white page must fall to chance (built-in control).
  2. Does choosing a layer per question add anything? Probes at all 8 layers on the same folds: correlation between them, mean ensemble, and picking the most confident layer per question.
  3. Is "experience" worth anything? Risk from the labels of the nearest earlier questions (other exams only), against the subject base rate and a shuffled control.
python scripts/explore_evidence_layers_01_11.py -> results/thesis/tables/viega/evidence_layers_01_11.md
"""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as A

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_light_model_01_11 as M  # noqa: E402

P = M.P; d = M.D(); o = ["# Bằng chứng, lớp và kinh nghiệm (thăm dò 01/11/2026, không phải kết quả giữ riêng)", ""]
LAYERS = [6, 12, 16, 20, 24, 28, 32, 36]; dev = np.isin(d.src, ["pilot", "H", "X"])


def layer_job(a):
    pos, li, f = a; te = np.where(d.fold == f)[0]; tr = M.train_rows(d, f, True); return pos, li, te, M.fit_pred(d.H[:, pos, li], d.y, tr, te)


def dev_job(li):
    tr = np.where(dev)[0]; X = np.asarray(d.H[tr, 0, li], np.float32); return li, M.lr(.001).fit(X, d.y[tr])


with mp.get_context("fork").Pool(7) as p:
    fits = dict(p.map(dev_job, range(8)))
    S = {}
    for pos, li, te, s in p.imap_unordered(layer_job, [(pos, li, f) for pos in (0, 4) for li in range(8) for f in range(5)]):
        S.setdefault((pos, li), np.full(len(d.y), np.nan))[te] = s

# 1. Blank page
o += ["## 1. Trang thật và trang trắng, token cuối của câu lệnh", "", "Bộ dò học trên phần phát triển, trang thật. Đo trên các câu không dùng để học.", ""]
sets = [("MMMU-Pro", "E4__thinking__C0", d.src == "held"), ("VMMU", "E3__thinking__C0", d.src == "T")]
for name, tag, m in sets:
    idx = np.where(m)[0]; B = np.zeros((len(idx), 8, 4096), np.float32); ok = np.zeros(len(idx), bool)
    for j, i in enumerate(idx):
        f = P.ap.PD / "states_blank" / tag / f"{d.sid[i]}.npz"
        if f.exists():
            B[j] = np.load(f)["H"][0]; ok[j] = True
    idx, B = idx[ok], B[ok]; y = d.y[idx]; real = np.asarray(d.H[idx, 0], np.float32); pool = np.asarray(d.H[np.where(dev)[0][::2], 0], np.float32)
    o += [f"### {name} ({len(idx)} câu)", "", "| Lớp | Khoảng cách thật–trắng (so với khoảng cách giữa hai câu) | AUROC trang thật | AUROC trang trắng | Tương quan điểm rủi ro |", "|---|---|---|---|---|"]
    for li, L in enumerate(LAYERS):
        mu, sd = pool[:, li].mean(0), pool[:, li].std(0) + 1e-6; a, b = (real[:, li] - mu) / sd, (B[:, li] - mu) / sd; between = np.linalg.norm(a - np.roll(a, 1, 0), axis=1).mean(); dist = np.linalg.norm(a - b, axis=1).mean()
        ra, rb = fits[li].decision_function(real[:, li]), fits[li].decision_function(B[:, li]); o.append(f"| {L} | {dist / between:.2f} | {A(y, ra):.3f} | {A(y, rb):.3f} | {np.corrcoef(ra, rb)[0, 1]:.2f} |")
    o.append("")

# 2. Layers
ev = {"MMMU-Pro": d.ev_m, "VMMU": d.ev_v}
o += ["## 2. Bộ dò ở từng lớp, cùng các phần chia", "", "| Lớp | Trước khi nghĩ: MMMU-Pro / VMMU | Sau khi nghĩ: MMMU-Pro / VMMU |", "|---|---|---|"]
for li, L in enumerate(LAYERS):
    o.append(f"| {L} | {A(d.y[d.ev_m], S[0, li][d.ev_m]):.3f} / {A(d.y[d.ev_v], S[0, li][d.ev_v]):.3f} | {A(d.y[d.ev_m], S[4, li][d.ev_m]):.3f} / {A(d.y[d.ev_v], S[4, li][d.ev_v]):.3f} |")
o += ["", "| Sau khi nghĩ | MMMU-Pro | VMMU |", "|---|---|---|"]
E_ = np.stack([S[4, li] for li in range(8)]); z = (E_ - np.nanmean(E_, 1, keepdims=True)) / np.nanstd(E_, 1, keepdims=True); up = np.arange(8)
cor = np.corrcoef(z[:, d.ev_m | d.ev_v])[np.triu_indices(8, 1)]; base = S[4, 2]; pick = z[np.abs(z).argmax(0), np.arange(z.shape[1])]; mean = z.mean(0); spread = z.std(0)
for nm, s in (("Lớp 16 (mốc)", base), ("Trung bình 8 lớp", mean), ("Mỗi câu chọn lớp tự tin nhất", pick), ("Chỉ độ lệch giữa các lớp", spread)):
    o.append(f"| {nm} | {A(d.y[d.ev_m], s[d.ev_m]):.3f} | {A(d.y[d.ev_v], s[d.ev_v]):.3f} |")
wrong = d.y == 1; best = np.stack([np.where(wrong, z[i], -z[i]) for i in range(8)]).max(0); o += ["", f"Tương quan điểm giữa các lớp: trung vị {np.median(cor):.2f}, thấp nhất {cor.min():.2f}, cao nhất {cor.max():.2f}.", f"Trần không dùng được: nếu biết trước đáp án và mỗi câu chọn lớp có lợi nhất: MMMU-Pro {A(d.y[d.ev_m], np.where(wrong, best, -best)[d.ev_m]):.3f}, VMMU {A(d.y[d.ev_v], np.where(wrong, best, -best)[d.ev_v]):.3f}.", ""]

# 3. Experience
first = np.where(d.src != "E11")[0]; X = np.asarray(d.H[first, 0, 5], np.float32); X = (X - X.mean(0)) / (X.std(0) + 1e-6); X /= np.linalg.norm(X, axis=1, keepdims=True); Sim = X @ X.T; Sim[d.fold[first][:, None] == d.fold[first][None]] = -2; np.fill_diagonal(Sim, -2)
pos = np.full(len(d.y), -1); pos[first] = np.arange(len(first)); pre = S[0, 5]; end = S[4, 2]
subj = np.zeros(len(d.y))
for f in range(5):
    tr = (d.fold != f) & (d.src != "E11")
    for x in np.unique(d.subj):
        subj[(d.fold == f) & (d.subj == x)] = d.y[tr & (d.subj == x)].mean() if (tr & (d.subj == x)).any() else d.y[tr].mean()


def knn(k, y):
    out = np.full(len(d.y), np.nan); top = np.argpartition(-Sim, k, axis=1)[:, :k]; w = np.take_along_axis(Sim, top, 1) ** 8; out[first] = (w * y[first][top]).sum(1) / w.sum(1); return out


def within(s, m):
    v, w = [], []
    for x in np.unique(d.subj[m]):
        i = m & (d.subj == x)
        if 5 <= d.y[i].sum() <= i.sum() - 5:
            v.append(A(d.y[i], s[i])); w.append(i.sum())
    return np.average(v, weights=w)


def stack(a, b, m):
    Z = np.column_stack([a, b]); r = np.zeros(len(d.y))
    for f in range(5):
        tr = (d.fold != f) & (d.src != "E11") & ~np.isnan(Z).any(1); te = d.fold == f; ok = te & ~np.isnan(Z).any(1); r[ok] = LogisticRegression(C=1.0).fit(Z[tr], d.y[tr]).decision_function(Z[ok])
    return r


K = knn(30, d.y); sh = knn(30, np.random.default_rng(3407).permutation(d.y)); o += ["## 3. Kinh nghiệm: nhãn của 30 câu giống nhất ở đề hoặc câu khác", "", "| Tín hiệu | MMMU-Pro (toàn bộ / trong môn) | VMMU (toàn bộ / trong môn) |", "|---|---|---|"]
for nm, s in (("Tỉ lệ sai theo môn", subj), ("Kinh nghiệm", K), ("Kinh nghiệm, nhãn xáo", sh), ("Dò-trước", pre), ("Dò-trước + kinh nghiệm", stack(pre, K, None)), ("Dò-sau", end), ("Dò-sau + kinh nghiệm", stack(end, K, None))):
    o.append(f"| {nm} | {A(d.y[d.ev_m], s[d.ev_m]):.3f} / {within(s, d.ev_m):.3f} | {A(d.y[d.ev_v], s[d.ev_v]):.3f} / {within(s, d.ev_v):.3f} |")
M.OUT.with_name("evidence_layers_01_11.md").write_text("\n".join(o) + "\n", encoding="utf-8"); print("\n".join(o))

# Exam-resampled interval for the 8-layer mean against layer 16, on the same folds. The per-layer probes are the same fits as above.
def gain(s, m, B=2000):
    g = np.unique(d.gid[m]); pos_ = {x: np.where(m & (d.gid == x))[0] for x in g}; r = np.random.default_rng(3407); v = []
    for _ in range(B):
        i = np.concatenate([pos_[x] for x in r.choice(g, len(g))]); v.append(A(d.y[i], s[i]) - A(d.y[i], base[i]))
    return np.percentile(v, [2.5, 97.5])


x = ["", "## Khoảng tin cậy theo đề, so với lớp 16 sau khi nghĩ", "", "| Tín hiệu | MMMU-Pro | VMMU |", "|---|---|---|"]
for nm, s in (("Trung bình 8 lớp", mean), ("Mỗi câu chọn lớp tự tin nhất", pick)):
    a_, b_ = gain(s, d.ev_m), gain(s, d.ev_v); x.append(f"| {nm} | {A(d.y[d.ev_m], s[d.ev_m]) - A(d.y[d.ev_m], base[d.ev_m]):+.3f} [{a_[0]:+.3f}; {a_[1]:+.3f}] | {A(d.y[d.ev_v], s[d.ev_v]) - A(d.y[d.ev_v], base[d.ev_v]):+.3f} [{b_[0]:+.3f}; {b_[1]:+.3f}] |")
for nm, s in (("Dò-trước + kinh nghiệm so với Dò-trước", None),):
    pass
print("\n".join(x))
with open(M.OUT.with_name("evidence_layers_01_11.md"), "a", encoding="utf-8") as f:
    f.write("\n".join(x) + "\n")
