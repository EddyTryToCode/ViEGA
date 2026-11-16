"""Is the rise of the VMMU learning curve real, or a batch effect? Pooled VMMU mixes H, T (greedy, bf16) and E12 (sampled, fp16) with different error rates, so a probe can gain by telling the sets apart. Reports AUROC within each source and within subject, and the exam-resampled gain from about 1,160 rows to the full pool. Exploratory, 01/11/2026.
python scripts/explore_light_model_check_01_11.py -> appended to results/thesis/tables/viega/light_model_01_11.md
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score as A

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_light_model_01_11 as M  # noqa: E402

d = M.D(); L = np.load(M.C / "linear.npz"); N = np.load(M.C / "neural.npz")
curve = lambda nm, n: np.mean([L[k] for k in L.files if k.startswith(f"{nm}|1|{n}|") and k.endswith("|0")], 0)
sets = {"MMMU-Pro": d.ev_m, "VMMU Phát triển": d.src == "H", "VMMU Kiểm tra": d.src == "T", "VMMU câu mới": d.src == "E12"}


def within(s, m):
    v, w = [], []
    for x in np.unique(d.subj[m]):
        i = m & (d.subj == x)
        if 5 <= d.y[i].sum() <= i.sum() - 5:
            v.append(A(d.y[i], s[i])); w.append(i.sum())
    return np.average(v, weights=w)


def gain(a, b, m, B=2000):
    g = np.unique(d.gid[m]); pos = {x: np.where(m & (d.gid == x))[0] for x in g}; r = np.random.default_rng(3407); v = []
    for _ in range(B):
        i = np.concatenate([pos[x] for x in r.choice(g, len(g))])
        if 0 < d.y[i].sum() < len(i):
            v.append(A(d.y[i], b[i]) - A(d.y[i], a[i]))
    return np.percentile(v, [2.5, 97.5])


o = ["", "## Kiểm tra sau: đường học có phải do trộn bộ dữ liệu không", "", "Tỉ lệ sai: " + ", ".join(f"{k} {d.y[m].mean():.3f}" for k, m in sets.items()) + ".", "", "| Tập | Dò-sau, 1.163 dòng | Dò-sau, đủ | Hiệu [KTC 95%] | Trong cùng môn: 1.163 / đủ | Mô hình nhẹ một trạng thái | Mô hình nhẹ 40 trạng thái | Dò-trước + entropy | Dò-trước + Dò-sau + entropy |", "|---|---|---|---|---|---|---|---|---|"]
a, b = curve("end", 1160), L["end|1|None|0|0"]
for k, m in sets.items():
    c = gain(a, b, m)
    o.append(f"| {k} ({m.sum()}) | {A(d.y[m], a[m]):.3f} | {A(d.y[m], b[m]):.3f} | {A(d.y[m], b[m]) - A(d.y[m], a[m]):+.3f} [{c[0]:+.3f}; {c[1]:+.3f}] | {within(a, m):.3f} / {within(b, m):.3f} | {A(d.y[m], N['mlp|0'][m]):.3f} | {A(d.y[m], N['fuse|0'][m]):.3f} | {A(d.y[m], L['c1|1|None|0|0'][m]):.3f} | {A(d.y[m], L['all|1|None|0|0'][m]):.3f} |")
print("\n".join(o))
with open(M.OUT, "a", encoding="utf-8") as f:
    f.write("\n".join(o) + "\n")

# Near-duplicate audit: exams differ but the question may repeat. Nearest neighbour of the pre-thinking state among items of other groups.
first = np.where(d.src != "E11")[0]; X = np.asarray(d.H[first, M.POS_PRE, M.L28], np.float32); X = (X - X.mean(0)) / (X.std(0) + 1e-6); X /= np.linalg.norm(X, axis=1, keepdims=True)
Sim = X @ X.T; gid = d.gid[first]; Sim[gid[:, None] == gid[None]] = -1; nn_s, nn_i = Sim.max(1), Sim.argmax(1)
m = d.ev_v[first] | d.ev_m[first]; o = ["", "## Kiểm tra sau: câu gần trùng giữa các đề khác nhau", "", "Độ tương đồng cosin lớn nhất của trạng thái trước khi nghĩ với câu thuộc đề hoặc câu khác:", "", "| Tập | Trung vị | ≥ 0,90 | ≥ 0,95 | ≥ 0,98 | Nhãn trùng với câu gần nhất khi ≥ 0,95 |", "|---|---|---|---|---|---|"]
for k, ms in sets.items():
    i = np.where(ms[first])[0]; s = nn_s[i]; h = i[s >= .95]
    o.append(f"| {k} | {np.median(s):.3f} | {(s >= .9).mean():.3f} | {(s >= .95).mean():.3f} | {(s >= .98).mean():.3f} | {(d.y[first][h] == d.y[first][nn_i[h]]).mean() if len(h) else float('nan'):.3f} ({len(h)}) |")
b_ = L["end|1|None|0|0"]; o += ["", "Bỏ các câu có láng giềng ≥ 0,90 khỏi phần đo (phần học giữ nguyên):", "", "| Tập | Dò-sau, 1.163 dòng | Dò-sau, đủ |", "|---|---|---|"]
for k, ms in sets.items():
    keep = np.zeros(len(d.y), bool); keep[first[nn_s < .9]] = True; q = ms & keep
    o.append(f"| {k} ({q.sum()}) | {A(d.y[q], a[q]):.3f} | {A(d.y[q], b_[q]):.3f} |")


def route(s, ms, k=.25):
    t = np.where(ms & ~np.isnan(d.gem))[0]; r = np.zeros(len(t), bool); r[np.argsort(-s[t])[:int(k * len(t))]] = True; return float(1 - np.where(r, d.gem[t], d.y[t]).mean())


e12 = sets["VMMU câu mới"]; pre1 = curve("pre", 1160); o += ["", "## Câu mới VMMU, học thêm dữ liệu (cùng câu, không phải lần chấm đã đăng ký)", "", "| Tín hiệu | AUROC | Chuyển 25% |", "|---|---|---|"]
for nm, s in (("Dò-trước, 1.163 dòng", pre1), ("Dò-trước, đủ", L["pre|1|None|0|0"]), ("Dò-trước + entropy, đủ", L["c1|1|None|0|0"]), ("Dò-sau, 1.163 dòng", a), ("Dò-sau, đủ", b_), ("Mô hình nhẹ một trạng thái, đủ", N["mlp|0"])):
    o.append(f"| {nm} | {A(d.y[e12], s[e12]):.3f} | {route(s, e12):.3f} |")
c = gain(L["end|1|None|0|0"], L["c1|1|None|0|0"], e12); o += ["", f"Dò-trước + entropy − Dò-sau, cả hai học đủ, trên câu mới: {A(d.y[e12], L['c1|1|None|0|0'][e12]) - A(d.y[e12], b_[e12]):+.3f} [{c[0]:+.3f}; {c[1]:+.3f}]."]
print("\n".join(o))
with open(M.OUT, "a", encoding="utf-8") as f:
    f.write("\n".join(o) + "\n")
