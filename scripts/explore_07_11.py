"""EXPLORATORY (07/11/2026), labels of every set used here are already open. Two questions before the reserve scoring:
 A. Can the risk guarantee on a new exam set be set with fewer human labels when Gemini's answers are used as stand-in labels,
    corrected by a small audit (prediction-powered inference, Angelopoulos et al. 2023; semi-supervised risk control, Einbinder et al. arXiv 2412.11174)?
 B. Does label-free per-set centering of the hidden states help Dò-sau transfer to a held-out exam set?
python scripts/explore_07_11.py -> results/thesis/tables/viega/explore_07_11.md
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression as LR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_reserve_07_11 as S  # noqa: E402

A, bench, logit = S.A, S.bench, S.logit; ND, Z = 300, 1.645


def cp_thr(p, y, al, nmin=10):
    o = np.argsort(p); e = np.cumsum(y[o]); k = np.arange(1, len(o) + 1); ok = np.where((k >= nmin) & (beta.ppf(.95, e + 1, k - e) <= al))[0]; return p[o[ok[-1]]] if len(ok) else -np.inf


def ppi_thr(p, f, lab, y, al, nmin=10):
    """Largest threshold whose PPI upper bound of the kept-set error is <= al. f: stand-in error on every row; lab: audited rows with true y."""
    o = np.argsort(p); ps, fs = p[o], f[o]; isl = np.zeros(len(p), bool); isl[lab] = True; isl = isl[o]; rr = np.zeros(len(p)); rr[isl] = (y[o] - fs)[isl]
    nK = np.arange(1, len(p) + 1); sf, sf2 = np.cumsum(fs), np.cumsum(fs ** 2); nL, sr, sr2 = np.cumsum(isl), np.cumsum(rr), np.cumsum(rr ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        mf = sf / nK; vf = (sf2 - nK * mf ** 2) / np.maximum(nK - 1, 1); mr = sr / nL; vr = (sr2 - nL * mr ** 2) / np.maximum(nL - 1, 1)
        ucb = mf + mr + Z * np.sqrt(np.maximum(vf, 0) / nK + np.maximum(vr, 0) / nL)
    ok = np.where((nL >= nmin) & (ucb <= al))[0]; return ps[ok[-1]] if len(ok) else -np.inf


def part_a(Tr, Ev, name):
    oof, ev = S.fit_tools(Tr, Ev); P1, P1o = S.head(oof, ev, Tr, ["pre", "entropy", "text", "end", "self"]); PG, _ = S.head(oof, ev, Tr, ["pre", "entropy", "text", "end", "self", "gem"])
    q = np.isfinite(P1) & np.isfinite(PG); y, p, fg, fd = Ev["y"][q], P1[q], PG[q], Ev["gem"][q]; n = len(y); trp = np.isfinite(P1o); rng = np.random.default_rng(2026)
    o = [f"### Bộ mới giả định: {name} ({n} câu, Qwen sai {y.mean():.3f}; Gemini khác Qwen {fd.mean():.3f})", "",
         f"Nhãn thay thế: AUROC của 'Gemini khác Qwen' {A(y, fd):.3f}, của tác tử có thêm Gemini {A(y, fg):.3f}. Phương sai của nhãn {y.var():.3f}; của phần dư y − f: Gemini khác {np.var(y - fd):.3f}, tác tử + Gemini {np.var(y - fg):.3f}.", "",
         f"{ND} lần rút ngẫu nhiên tập kiểm toán; giữ và sai đo trên các câu ngoài tập kiểm toán. 'Vượt' = tỉ lệ lần rút có sai thực tế lớn hơn mức cho phép (bảo đảm 95% thì phải quanh hoặc dưới 5%).", "",
         "| Mức | Cách đặt ngưỡng | Nhãn người | Giữ | Sai | Vượt |", "|---|---|---|---|---|---|"]
    for al in (.1, .2, .3):
        t0 = cp_thr(P1o[trp], Tr["y"][trp], al, 30); rows = {}
        for na in (25, 50, 100):
            for d in range(ND):
                lab = rng.choice(n, na, replace=False); rest = np.ones(n, bool); rest[lab] = False
                for key, t in ((("Không kiểm toán (ngưỡng từ dữ liệu học)", 0), t0), (("Chỉ Gemini làm nhãn, không nhãn người", 0), cp_thr(p, fd, al)),
                               (("Kiểm toán, Clopper–Pearson (cách đã khóa)", na), cp_thr(p[lab], y[lab], al)), (("Kiểm toán + Gemini khác Qwen (PPI)", na), ppi_thr(p, fd, lab, y, al)),
                               (("Kiểm toán + tác tử có Gemini (PPI)", na), ppi_thr(p, fg, lab, y, al))):
                    k = rest & (p <= t); rows.setdefault(key, []).append((k.sum() / rest.sum(), y[k].mean() if k.any() else 0.))
        for (nm, na), v in rows.items():
            v = np.array(v); o.append(f"| {al:.0%} | {nm} | {na} | {v[:, 0].mean():.3f} | {v[:, 1].mean():.3f} | {(v[:, 1] > al).mean():.1%} |")
    return o + [""]


def dom(D):
    s = D["src"].astype(str); return np.where(s == "dev", np.where(np.char.startswith(D["sid"].astype(str), "MMMUPro"), "M", "V"), np.select([s == "test_mmmu", s == "test_vi", s == "test_en"], ["M", "V", "E"], "?"))


def center(X, d, how):
    X = X.astype(np.float32).copy()
    for k in np.unique(d):
        m = d == k; mu = X[m].mean(0); X[m] -= mu
        if how == "std":
            X[m] /= X[m].std(0) + 1e-6
    return X


def part_b(dev, mmr, te):
    allr = S.cat(dev, mmr, te); d = dom(allr); o = ["## B. Dò-sau khi chuyển sang bộ đề không có trong dữ liệu học: căn giữa trạng thái theo từng bộ (không cần nhãn)", "",
                                                   "Học trên hai bộ còn lại (mọi câu đã có nhãn), chấm trên bộ bị bỏ ra. Căn giữa: trừ trung bình trạng thái của từng bộ, tính trên chính các câu của bộ đó, không dùng nhãn. Cùng C = 0,001.", "",
                                                   "| Bộ bỏ ra | Câu | Phân biệt bộ đề từ trạng thái (AUROC) | Gốc | Căn giữa | Căn giữa + chuẩn hóa | Hiệu căn giữa [KTC 95%] |", "|---|---|---|---|---|---|---|"]
    tgt = {"E": "EXAMS-V cũ", "V": "VMMU", "M": "MMMU-Pro"}
    for k, nm in tgt.items():
        ev = d == k; tr = ~ev; y = allr["y"]; X = allr["end"]; sc = {}
        dc = make_pipeline(StandardScaler(), LR(C=.001, max_iter=3000)); idx = np.random.default_rng(0).permutation(len(y)); h = len(y) // 2; lab = ev.astype(float)
        dauc = A(lab[idx[h:]], dc.fit(X[idx[:h]], lab[idx[:h]]).decision_function(X[idx[h:]]))
        for how, Xh in (("raw", X), ("c", center(X, d, "c")), ("std", center(X, d, "std"))):
            m = make_pipeline(StandardScaler(), LR(C=.001, max_iter=3000)).fit(Xh[tr], y[tr]); sc[how] = m.decision_function(Xh[ev])
        yy = y[ev]; _, ci = S.p_greater(lambda i: A(yy[i], sc["c"][i]) - A(yy[i], sc["raw"][i]), len(yy))
        o.append(f"| {nm} | {ev.sum()} | {dauc:.3f} | {A(yy, sc['raw']):.3f} | {A(yy, sc['c']):.3f} | {A(yy, sc['std']):.3f} | {A(yy, sc['c']) - A(yy, sc['raw']):+.3f} [{ci[0]:+.3f}; {ci[1]:+.3f}] |"); print(o[-1], flush=True)
    return o + [""]


def main():
    dev, mmr, te = S.rows_dev(); out = ["# KHÁM PHÁ 07/11 (nhãn mọi bộ ở đây đã mở; không phải kết quả xác nhận)", ""]
    out += part_b(dev, mmr, te)
    out += ["## A. Đặt ngưỡng bảo đảm trên bộ đề mới với ít nhãn người: dùng câu trả lời Gemini làm nhãn thay thế, sửa lệch bằng tập kiểm toán nhỏ (PPI)", ""]
    vi = te["src"] == "test_vi"; out += part_a(S.cat(dev, mmr, S.take(te, ~vi)), S.take(te, vi), "VMMU phần Chấm")
    out += part_a(S.cat(dev, te), mmr, "MMMU-Pro phần Chấm phụ")
    t = "\n".join(out) + "\n"; (S.B.OUT / "explore_07_11.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
