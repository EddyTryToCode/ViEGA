"""Experiment 1 of docs/plan_02_11.md: which layer, and is anything in the states left unused? Development data only.
Rule, fixed before the data: the layers that the exam-resampled comparison cannot separate from the best layer form a set for each language (one-sided 95%). The registered layer stays if it is in both sets. Otherwise the layer in both sets and among the 8 stored layers with the highest mean AUROC over the two languages replaces it; only if no stored layer qualifies do the other 28 count. If no layer is in both, the result does not transfer and the registered layer stays, reported as such.
Enough information: nothing else in the stored states may add at least +0.02 AUROC on both languages with the interval above 0.
  python scripts/score_layers_02_11.py --dry-run   # 8 stored layers, code path only
  python scripts/score_layers_02_11.py --run       # states_g -> results/thesis/tables/viega/layers_02_11.md, layer_choice_02_11.json
Benchmark rule (docs/benchmark_02_11.md): --run uses only the rows of tập Huấn luyện. Rows of Val and rows of test exams never enter the choice.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "2")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as A
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_prereg_01_11 as P  # noqa: E402
from src.thesis import bench, paths  # noqa: E402

SD = P.ap.PD / "states_g"; CACHE = Path(os.environ.get("LIGHT_CACHE", str(R / "results/thesis/viega/cache_02_11"))); OUT = paths.TABLES_DIR / "viega" / "layers_02_11.md"; POS = ["trước khi nghĩ", "25%", "50%", "75%", "sau khi nghĩ"]; REG = {0: 28, 4: 16}
X = None


def load(dry):
    if dry:
        import explore_light_model_01_11 as M
        d = M.D(); keep = np.where(np.isin(d.src, ["pilot", "held", "H", "T", "E12"]))[0][::2]; L = [6, 12, 16, 20, 24, 28, 32, 36]
        return d.H[keep], L, d.y[keep], d.sid[keep], np.where(np.isin(d.src[keep], ["pilot", "held"]), "E4", d.src[keep]), d.subj[keep], d.ln[keep]
    files = sorted(x for x in SD.glob("*/*.npz") if not x.name.endswith(".tmp.npz")); f = CACHE / "H_g.npy"; meta = CACHE / "H_g.json"
    if not meta.exists():
        H = np.lib.format.open_memmap(f, "w+", dtype=np.float16, shape=(len(files), 5, 36, 4096)); m = []
        for i, p in enumerate(files):
            z = np.load(p); H[i] = z["H"]; q = json.loads(str(z["meta"])); r = P.ap.preds(q["run"])[q["sid"]]; assert bool(r["is_correct"]) == q["correct"] or P.data.as_bool(r["is_correct"]) == q["correct"]; m.append([q["sid"], q["run"], float(not q["correct"]), str(r.get("subject")), int(q["n_reason"])])
        H.flush(); json.dump(m, open(meta, "w"))
    m = json.load(open(meta)); return np.load(f, mmap_mode="r"), list(range(1, 37)), np.array([x[2] for x in m]), np.array([x[0] for x in m]), np.array([x[1].split("/")[0] for x in m]), np.array([x[3] for x in m]), np.array([x[4] for x in m], float)


def fit(a):
    p, l, f = a; te = np.where(FOLD == f)[0]; tr = np.where(FOLD != f)[0]; return p, l, te, make_pipeline(StandardScaler(), LogisticRegression(C=.001, max_iter=3000)).fit(np.asarray(X[tr, p, l], np.float32), Y[tr]).decision_function(np.asarray(X[te, p, l], np.float32))


def aucs(Z, y):
    r = Z.argsort(1).argsort(1); n1 = y.sum(); n0 = len(y) - n1; return (r[:, y == 1].sum(1) + n1 - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot(Z, m, G, B=1000, seed=3407):
    g = np.unique(G[m]); pos = {x: np.where(m & (G == x))[0] for x in g}; r = np.random.default_rng(seed); out = np.zeros((B, Z.shape[0]))
    for b in range(B):
        i = np.concatenate([pos[x] for x in r.choice(g, len(g))]); out[b] = aucs(Z[:, i], Y[i])
    return out


def bits(s, m):
    ce = np.zeros(len(Y))
    for f in range(5):
        t, q = m & (FOLD != f), m & (FOLD == f); pr = np.clip(LogisticRegression(C=1e4).fit(s[t, None], Y[t]).predict_proba(s[q, None])[:, 1], 1e-6, 1 - 1e-6); ce[q] = -(Y[q] * np.log2(pr) + (1 - Y[q]) * np.log2(1 - pr))
    py = Y[m].mean(); return -(py * np.log2(py) + (1 - py) * np.log2(1 - py)) - ce[m].mean()


def main():
    global X, Y, FOLD
    ag = argparse.ArgumentParser(); mx = ag.add_mutually_exclusive_group(required=True); mx.add_argument("--dry-run", action="store_true"); mx.add_argument("--run", action="store_true"); a = ag.parse_args()
    X, LAY, Y, sid, src, subj, ln = load(a.dry_run)
    if a.run:
        sp = bench.load_split(); keep = np.array([sp.get(x) == "train" for x in sid]); X, Y, sid, src, subj, ln = np.asarray(X[np.where(keep)[0]]), Y[keep], sid[keep], src[keep], subj[keep], ln[keep]
    G = np.unique([P.exam(s) for s in sid], return_inverse=True)[1]; FOLD = np.zeros(len(Y), int)
    for f, (_, va) in enumerate(GroupKFold(5).split(Y, groups=np.random.default_rng(3407).permutation(G.max() + 1)[G])):
        FOLD[va] = f
    S = np.full((5, len(LAY), len(Y)), np.nan); jobs = [(p, l, f) for p in range(5) for l in range(len(LAY)) for f in range(5)]
    with mp.get_context("fork").Pool(7) as pool:
        for p, l, te, s in pool.imap_unordered(fit, jobs, chunksize=2):
            S[p, l, te] = s
    M_, V_ = src == "E4", np.isin(src, ["E1", "E3", "E12", "H", "T"]); ev = {"MMMU-Pro": M_, "VMMU": V_}; o = ["# Lớp nào, và trạng thái còn gì chưa dùng? (chỉ các dòng tập Huấn luyện)", "", f"{len(Y)} lời giải: MMMU-Pro {M_.sum()}, VMMU {V_.sum()}. 5 phần theo đề hoặc câu.", ""]; choice = {}
    for p in (0, 4):
        Z = S[p]; sets = {}; o += [f"## {POS[p]}", "", "| Lớp | MMMU-Pro | Trong tập | VMMU | Trong tập | Bit MMMU-Pro / VMMU |", "|---|---|---|---|---|---|"]; rows = {}
        table = {}
        for k, m in ev.items():
            B = boot(Z, m, G); pt = aucs(Z[:, m], Y[m]); best = pt.argmax(); d = B[:, best:best + 1] - B; sets[k] = {LAY[i] for i in range(len(LAY)) if i == best or np.percentile(d[:, i], 5) <= 0}; table[k] = (pt, np.bincount(B.argmax(1), minlength=len(LAY)) / len(B))
        for i, L in enumerate(LAY):
            o.append(f"| {L} | {table['MMMU-Pro'][0][i]:.3f} | {'có' if L in sets['MMMU-Pro'] else ''} | {table['VMMU'][0][i]:.3f} | {'có' if L in sets['VMMU'] else ''} | {bits(Z[i], M_):.3f} / {bits(Z[i], V_):.3f} |")
        joint = sorted(sets["MMMU-Pro"] & sets["VMMU"]); reg = REG[p]; mean_auc = {L: (table["MMMU-Pro"][0][LAY.index(L)] + table["VMMU"][0][LAY.index(L)]) / 2 for L in joint}; stored = [L for L in joint if L in (6, 12, 16, 20, 24, 28, 32, 36)]; pick = reg if reg in joint else (max(stored or joint, key=lambda L: (round(mean_auc[L], 4), -L)) if joint else reg)
        choice[POS[p]] = dict(registered=reg, joint=joint, chosen=pick, per_language={k: sorted(v) for k, v in sets.items()})
        Sh = np.random.default_rng(1); ids = np.unique(G[M_ | V_]); hit, regret = [], []
        for _ in range(200):
            Sh.shuffle(ids); h = len(ids) // 2; am, bm = (M_ | V_) & np.isin(G, ids[:h]), (M_ | V_) & np.isin(G, ids[h:]); pa, pb = aucs(Z[:, am], Y[am]), aucs(Z[:, bm], Y[bm]); i = int(pa.argmax()); hit.append(LAY[i]); regret.append(pb.max() - pb[i])
        v, c = np.unique(hit, return_counts=True); top = sorted(zip(c.tolist(), v.tolist()), reverse=True)[:5]
        o += ["", f"Lớp đã đăng ký {reg}; tập chung {joint}; **chọn {pick}**. Đứng đầu nhiều nhất: MMMU-Pro {[LAY[i] for i in np.argsort(-table['MMMU-Pro'][1])[:3]]}, VMMU {[LAY[i] for i in np.argsort(-table['VMMU'][1])[:3]]}. Chọn trên nửa số đề, đo trên nửa kia, 200 lần: {top}; mất trung bình {np.mean(regret):.4f}, phân vị 95 {np.percentile(regret, 95):.4f}.", ""]
    z = lambda s: (s - s.mean(-1, keepdims=True)) / s.std(-1, keepdims=True)
    pe, en = LAY.index(choice[POS[0]]["chosen"]), LAY.index(choice[POS[4]]["chosen"]); base = {0: S[0, pe], 4: S[4, en]}; Zp, Ze = z(S[0]), z(S[4])
    joint_e = [LAY.index(x) for x in choice[POS[4]]["joint"]] or [en]; joint_p = [LAY.index(x) for x in choice[POS[0]]["joint"]] or [pe]
    def stack(a_):
        o2 = np.zeros(len(Y)); a_ = np.column_stack(a_)
        for f in range(5):
            o2[FOLD == f] = LogisticRegression(C=1.).fit(a_[FOLD != f], Y[FOLD != f]).decision_function(a_[FOLD == f])
        return o2
    cand = {"Trung bình các lớp trong tập, sau khi nghĩ": (Ze[joint_e].mean(0), 4), "Trung bình mọi lớp, sau khi nghĩ": (Ze.mean(0), 4), "Mỗi câu chọn lớp tự tin nhất, sau khi nghĩ": (Ze[np.abs(Ze).argmax(0), np.arange(Ze.shape[1])], 4), "Trung bình các lớp trong tập, trước khi nghĩ": (Zp[joint_p].mean(0), 0), "Mỗi câu chọn lớp tự tin nhất, trước khi nghĩ": (Zp[np.abs(Zp).argmax(0), np.arange(Zp.shape[1])], 0), "Ghép 5 vị trí ở lớp đã chọn": (stack([S[q, en] for q in range(5)]), 4)}
    o += ["## Còn thông tin chưa dùng không?", "", "| Cách đọc | MMMU-Pro: hiệu với lớp đã chọn | VMMU: hiệu với lớp đã chọn |", "|---|---|---|"]
    for nm, (s, p) in cand.items():
        c = []
        for k, m in ev.items():
            B = boot(np.stack([s, base[p]]), m, G, 1000); dif = B[:, 0] - B[:, 1]; c.append(f"{A(Y[m], s[m]) - A(Y[m], base[p][m]):+.3f} [{np.percentile(dif, 2.5):+.3f}; {np.percentile(dif, 97.5):+.3f}]")
        o.append(f"| {nm} | {c[0]} | {c[1]} |")
    corr = np.corrcoef(Ze[:, M_ | V_])[np.triu_indices(len(LAY), 1)]; o += ["", f"Tương quan điểm giữa các lớp sau khi nghĩ: trung vị {np.median(corr):.2f}, thấp nhất {corr.min():.2f}.", "", "## Vị trí, ở lớp đã chọn sau khi nghĩ", "", "| Vị trí | MMMU-Pro | VMMU |", "|---|---|---|"]
    for q in range(5):
        o.append(f"| {POS[q]} | {A(Y[M_], S[q, en][M_]):.3f} | {A(Y[V_], S[q, en][V_]):.3f} |")
    def cv(Xc, y=None):
        y = Y if y is None else y; o2 = np.zeros(len(Y))
        for f in range(5):
            o2[FOLD == f] = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=2000)).fit(Xc[FOLD != f], y[FOLD != f]).decision_function(Xc[FOLD == f])
        return o2
    u = np.unique(subj); sb = np.zeros(len(Y))
    for f in range(5):
        for x in u:
            q, t = (FOLD == f) & (subj == x), (FOLD != f) & (subj == x); sb[q] = Y[t].mean() if t.any() else Y[FOLD != f].mean()
    def shuf(p, li):
        v = []
        for rep in range(3):
            o2 = np.zeros(len(Y))
            for f in range(5):
                tr, te = FOLD != f, FOLD == f; o2[te] = make_pipeline(StandardScaler(), LogisticRegression(C=.001, max_iter=3000)).fit(np.asarray(X[np.where(tr)[0], p, li], np.float32), np.random.default_rng(100 * rep + f).permutation(Y[tr])).decision_function(np.asarray(X[np.where(te)[0], p, li], np.float32))
            v.append((A(Y[M_], o2[M_]), A(Y[V_], o2[V_])))
        return np.mean(v, 0)
    def per_language(p, li):
        o2 = np.zeros(len(Y))
        for dm in (M_, V_):
            for f in range(5):
                tr, te = np.where(dm & (FOLD != f))[0], np.where(dm & (FOLD == f))[0]; o2[te] = make_pipeline(StandardScaler(), LogisticRegression(C=.001, max_iter=3000)).fit(np.asarray(X[tr, p, li], np.float32), Y[tr]).decision_function(np.asarray(X[te, p, li], np.float32))
        return o2
    Xn = np.asarray(X[:, 0, LAY.index(28)], np.float32); Xn = (Xn - Xn.mean(0)) / (Xn.std(0) + 1e-6); Xn /= np.linalg.norm(Xn, axis=1, keepdims=True); Sim = Xn @ Xn.T; Sim[G[:, None] == G[None]] = -1; far = Sim.max(1) < .9
    sp, se = shuf(0, pe), shuf(4, en); lp, le = per_language(0, pe), per_language(4, en); o += ["", "## Đối chứng", "", "| Tín hiệu | MMMU-Pro | VMMU |", "|---|---|---|"]
    for nm, s_ in (("Chỉ số token", cv(np.log1p(ln)[:, None])), ("Tỉ lệ sai theo môn", sb), ("Trước khi nghĩ, học riêng từng bộ đề", lp), ("Sau khi nghĩ, học riêng từng bộ đề", le)):
        o.append(f"| {nm} | {A(Y[M_], s_[M_]):.3f} | {A(Y[V_], s_[V_]):.3f} |")
    o += [f"| Xáo nhãn phần học, trước khi nghĩ, 3 lần | {sp[0]:.3f} | {sp[1]:.3f} |", f"| Xáo nhãn phần học, sau khi nghĩ, 3 lần | {se[0]:.3f} | {se[1]:.3f} |"]
    for nm, s_ in (("Lớp đã chọn trước khi nghĩ", base[0]), ("Lớp đã chọn sau khi nghĩ", base[4]), ("Lớp 16 sau khi nghĩ", S[4, LAY.index(16)])):
        o.append(f"| {nm}, bỏ câu gần trùng ({(M_ & far).sum()} / {(V_ & far).sum()} câu) | {A(Y[M_ & far], s_[M_ & far]):.3f} | {A(Y[V_ & far], s_[V_ & far]):.3f} |")
    np.savez_compressed(CACHE / ("layers_g_dry.npz" if a.dry_run else "layers_g.npz"), S=S, Y=Y, sid=sid, src=src, FOLD=FOLD, LAY=np.array(LAY)); text = "\n".join(o) + "\n"
    if a.dry_run:
        print("CHẠY THỬ MÃ, không phải kết quả\n" + text)
    else:
        OUT.write_text(text, encoding="utf-8"); json.dump(choice, open(OUT.with_name("layer_choice_02_11.json"), "w"), ensure_ascii=False, indent=1); print(text)
    print(json.dumps(choice, ensure_ascii=False))


if __name__ == "__main__":
    main()
