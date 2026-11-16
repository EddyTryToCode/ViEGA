"""What do the stored hidden states actually contain, and how much is there to find? Exploratory, 31/10/2026, no pre-registration.
Part 1 (labels only, no probe, no method selection): how predictable is "Qwen wrong" at all? Other runs and other models as ceilings.
Part 2 (DEV core only: MMMU-Pro pilot 400 + VMMU H 210 + X 550; never loads held-out states or VMMU T):
  map of AUROC by position and layer, positive controls (subject, own final letter, correct letter, thinking length), shuffled labels,
  non-linear probes, within-subject AUROC, and whether the same state predicts Gemini's errors as well as Qwen's.
  python scripts/explore_probe_information_31_10.py  -> results/thesis/tables/viega/probe_information_31_10.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import analyze_probe as ap  # noqa: E402
import analyze_vmmu_pre as vp  # noqa: E402
from src.thesis import data, paths  # noqa: E402

LAYERS = [6, 12, 16, 20, 24, 28, 32, 36]
POS = ap.POS
RNG = np.random.default_rng(3407)
L = ["# Bộ dò đọc được gì? (thăm dò 31/10/2026, không đăng ký trước)", ""]


def out(s=""):
    L.append(s)
    print(s, flush=True)


def f3(x):
    return f"{x:.3f}".replace(".", ",")


def wr(pr, s):
    return float(not data.as_bool(pr[s]["is_correct"]))


def letter(v):
    v = (v or "").strip().upper()
    return v[0] if v and v[0] in "ABCDEFGHIJ" and len(v) == 1 else None


def part1():
    out("## 1. Câu sai đoán được đến đâu? (chỉ dùng nhãn, không dùng bộ dò)")
    out()
    out("Tín hiệu nhị phân có nhiều giá trị trùng nên AUROC của chúng là cận dưới của thông tin thật.")
    out()
    e4, e8, gem = ap.preds("E4/thinking/C0"), ap.preds("E8/thinking4b/C0"), ap.preds("E4/gemini_flash/C0")
    pilot, held = ap.ids_file("mmmu_pilot_ids.txt"), ap.ids_file("mmmu_heldout_ids.txt")
    out("| Dự đoán 'Qwen 8B tham lam sai' bằng | Tập | Số câu | AUROC |")
    out("|---|---|---|---|")
    for nm, ids in (("phần thử", pilot), ("giữ riêng", held)):
        i4 = [s for s in ids if s in e8 and s in gem]
        y = np.array([wr(e4, s) for s in i4])
        a, b = np.array([wr(e8, s) for s in i4]), np.array([wr(gem, s) for s in i4])
        out(f"| 4B sai | {nm} | {len(i4)} | {f3(roc_auc_score(y, a))} |")
        out(f"| Gemini sai | {nm} | {len(i4)} | {f3(roc_auc_score(y, b))} |")
        out(f"| 4B sai + Gemini sai (đếm) | {nm} | {len(i4)} | {f3(roc_auc_score(y, a + b))} |")
    e11 = ap.preds("E11/thinking/SC1")
    i = [s for s in held if s in e11]
    y, o = np.array([wr(e4, s) for s in i]), np.array([wr(e11, s) for s in i])
    out(f"| Chính 8B, lần lấy mẫu khác (E11, nhiệt độ 0,6) sai | giữ riêng | {len(i)} | {f3(roc_auc_score(y, o))} |")
    out()
    out(f"Hai lần chạy 8B trùng đúng/sai ở {100 * (y == o).mean():.1f}% số câu; tỉ lệ sai {y.mean():.3f} (tham lam), {o.mean():.3f} (lấy mẫu).")
    # E9: 3-4 samples per item, same model, temperature 0.6
    runs = [ap.preds(f"E9/thinking/SC{k}") for k in range(1, 5)]
    items = {}
    for r in runs:
        for s in r:
            items.setdefault(s, []).append(wr(r, s))
    items = {s: v for s, v in items.items() if len(v) >= 3}
    ys, sc = [], []
    for v in items.values():
        for j in range(len(v)):
            ys.append(v[j]); sc.append(np.mean(v[:j] + v[j + 1:]))
    k = np.array([sum(v) for v in items.values()], float); n = np.array([len(v) for v in items.values()], float)
    mixed = int(((k > 0) & (k < n)).sum())
    p = k / n; mu = p.mean(); s2 = p.var(ddof=1); nb = n.mean()
    # beta-binomial moments: var(p_hat) = mu(1-mu)/n * (1 + (n-1) rho)
    rho = max(1e-3, min(.999, (s2 * nb / (mu * (1 - mu)) - 1) / (nb - 1)))
    ab = (1 - rho) / rho
    pi = RNG.beta(mu * ab, (1 - mu) * ab, 200000)
    yy = RNG.random(200000) < pi
    out()
    out(f"E9 ({len(items)} câu, 3–4 lần lấy mẫu): dùng các lần khác của chính câu đó đoán lần còn lại, AUROC {f3(roc_auc_score(ys, sc))}. "
        f"{mixed} câu có cả đúng lẫn sai; tương quan trong câu ρ = {f3(rho)}.")
    out(f"Trần ước theo mô hình beta-nhị thức: nếu biết chính xác xác suất sai của từng câu, AUROC ≈ {f3(roc_auc_score(yy, pi))}. "
        "Đây là giới hạn trên cho mọi tín hiệu chỉ theo câu như Dò-trước. Ước trên 130 câu ở nhiệt độ 0,6, không phải nhiệt độ 0.")
    out()


def load_dev():
    pilot = ap.ids_file("mmmu_pilot_ids.txt")
    held = set(ap.ids_file("mmmu_heldout_ids.txt")); T = {r["sample_id"] for r in data.read_set("T")}
    gem_m, gem_v = ap.preds("E4/gemini_flash/C0"), vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")
    rows = []
    for dom, run, ids in (("M", "E4/thinking/C0", pilot), ("V", "E1/thinking/C0", [r["sample_id"] for r in data.read_set("H")]),
                          ("V", "E5/thinking/C0", [r["sample_id"] for r in data.read_set("X")])):
        pr = ap.preds(run)
        for s, (H, _tok, _m) in ap.load_states(ap.PD / "states", run, ids).items():
            assert s not in held and s not in T
            r = pr[s]; g = (gem_m if dom == "M" else gem_v).get(s)
            rows.append(dict(dom=dom, H=H, y=wr(pr, s), subj=r.get("subject"), final=letter(r.get("parsed_answer")), gt=letter(r.get("ground_truth")),
                             tok=float(r.get("completion_tokens") or 0), gem=(float(not data.as_bool(g["is_correct"])) if g else np.nan), pt=float(r.get("prompt_tokens") or 0)))
    return rows


def oof_prob(X, y, C=0.001, seed=0):
    p = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y.astype(int)):
        p[va] = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return p


def part2():
    rows = load_dev()
    dom = np.array([r["dom"] for r in rows]); y = np.array([r["y"] for r in rows])
    H = np.stack([r["H"] for r in rows])  # [n, 5, 8, d]
    out(f"## 2. Bản đồ thông tin trên dữ liệu phát triển ({len(rows)} câu; chỉ có 8/36 lớp đã lưu)")
    out()
    out("### AUROC đoán 'Qwen sai' theo vị trí và lớp (ngoài phần gấp; MMMU-Pro / VMMU)")
    out()

    def cell(pi, li):
        p = oof_prob(H[:, pi, li], y)
        return pi, li, roc_auc_score(y[dom == "M"], p[dom == "M"]), roc_auc_score(y[dom == "V"], p[dom == "V"])

    res = Parallel(n_jobs=-2)(delayed(cell)(pi, li) for pi in range(5) for li in range(8))
    tab = {(a, b): (c, d) for a, b, c, d in res}
    out("| Vị trí | " + " | ".join(f"Lớp {x}" for x in LAYERS) + " |")
    out("|---" * 9 + "|")
    for pi, pos in enumerate(POS):
        out(f"| {pos} | " + " | ".join(f"{f3(tab[pi, li][0])} / {f3(tab[pi, li][1])}" for li in range(8)) + " |")
    out()

    out("### Đối chứng dương: trạng thái có chứa những thứ chắc chắn phải có không? (lớp 28 và 16, ngoài phần gấp)")
    out()
    subj = np.array([f"{r['dom']}_{r['subj']}" for r in rows])
    keep = np.array([(subj == s).sum() >= 10 for s in subj])
    fin = np.array([r["final"] or "" for r in rows]); gt = np.array([r["gt"] or "" for r in rows])
    tok = np.log1p([r["tok"] for r in rows])

    def mc(X, lab, mask):
        X, lab = X[mask], lab[mask]
        pred = np.empty(len(lab), dtype=object)
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(X, lab):
            pred[va] = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1500)).fit(X[tr], lab[tr]).predict(X[va])
        return accuracy_score(lab, pred.astype(str))

    def reg(X, t):
        p = np.zeros(len(t))
        for tr, va in KFold(5, shuffle=True, random_state=0).split(X):
            p[va] = make_pipeline(StandardScaler(), Ridge(alpha=3000.0)).fit(X[tr], t[tr]).predict(X[va])
        return spearmanr(p, t)[0]

    def enough(lab):
        return np.array([x != "" and (lab == x).sum() >= 10 for x in lab])

    mf, mg = enough(fin), enough(gt)
    base = lambda lab, m: float(max(np.mean(lab[m] == v) for v in set(lab[m])))
    out(f"Mức đoán theo lớp đông nhất: môn {f3(base(subj, keep))}; đáp án cuối của mô hình {f3(base(fin, mf))}; đáp án đúng {f3(base(gt, mg))}.")
    out()
    out("| Lớp, vị trí | Môn học | Đáp án cuối mô hình sẽ chọn | Đáp án đúng | Độ dài suy nghĩ (Spearman) |")
    out("|---|---|---|---|---|")

    def ctl(li, pi):
        X = H[:, pi, li]
        return li, pi, mc(X, subj, keep), mc(X, fin, mf), mc(X, gt, mg), reg(X, tok)

    for li, pi, a, b, c, d in Parallel(n_jobs=-2)(delayed(ctl)(li, pi) for li in (5, 2) for pi in range(5)):
        out(f"| Lớp {LAYERS[li]}, {POS[pi]} | {f3(a)} | {f3(b)} | {f3(c)} | {f3(d)} |")
    out()

    out("### Nhãn xáo trộn (phải quanh 0,5 nếu quy trình không rò)")
    out()
    X = H[:, 0, 5]
    sh = [roc_auc_score(ys, oof_prob(X, ys)) for ys in (RNG.permutation(y) for _ in range(3))]
    out("Dò-trước, 3 lần xáo: " + ", ".join(f3(v) for v in sh) + ".")
    out()

    out("### Có cấu trúc phi tuyến mà hồi quy logistic bỏ sót không? (giảm còn 64 chiều, học PCA trong từng gấp)")
    out()

    def nl(Xr, name):
        sc = {k: np.zeros(len(y)) for k in ("Logistic", "Gradient boosting", "SVM RBF")}
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(Xr, y.astype(int)):
            pre = make_pipeline(StandardScaler(), PCA(64, random_state=0)).fit(Xr[tr])
            a, b = pre.transform(Xr[tr]), pre.transform(Xr[va])
            sc["Logistic"][va] = LogisticRegression(C=0.01, max_iter=2000).fit(a, y[tr]).predict_proba(b)[:, 1]
            sc["Gradient boosting"][va] = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=0).fit(a, y[tr]).predict_proba(b)[:, 1]
            sc["SVM RBF"][va] = SVC(C=1.0, gamma="scale", random_state=0).fit(a / a.std(0), y[tr]).decision_function(b / a.std(0))
        return name, {k: (roc_auc_score(y[dom == "M"], v[dom == "M"]), roc_auc_score(y[dom == "V"], v[dom == "V"])) for k, v in sc.items()}

    out("| Trạng thái | Logistic | Gradient boosting | SVM RBF |")
    out("|---|---|---|---|")
    for name, r in Parallel(n_jobs=2)(delayed(nl)(Xr, n) for Xr, n in ((H[:, 0, 5], "Trước khi nghĩ, lớp 28"), (H[:, 4, 2], "Sau khi nghĩ, lớp 16"))):
        out(f"| {name} | " + " | ".join(f"{f3(r[k][0])} / {f3(r[k][1])}" for k in ("Logistic", "Gradient boosting", "SVM RBF")) + " |")
    out()

    out("### Dò-trước đọc gì trong cùng môn, và có phân biệt được lỗi của Qwen với lỗi của Gemini không?")
    out()
    pre = oof_prob(H[:, 0, 5], y); end = oof_prob(H[:, 4, 2], y)

    def within(p, d):
        v, w = [], []
        for s in set(subj[dom == d]):
            m = subj == s
            if m.sum() >= 15 and 0 < y[m].sum() < m.sum():
                v.append(roc_auc_score(y[m], p[m])); w.append(m.sum())
        return float(np.average(v, weights=w)), len(v)

    for name, p in (("Dò-trước", pre), ("Dò-sau", end)):
        for d, dn in (("M", "MMMU-Pro"), ("V", "VMMU")):
            a, n = within(p, d)
            out(f"- {name}, {dn}: AUROC gộp {f3(roc_auc_score(y[dom == d], p[dom == d]))}, trung bình trong từng môn ({n} môn) {f3(a)}.")
    gemv = np.array([r["gem"] for r in rows]); m = ~np.isnan(gemv)
    for pi, li, nm in ((0, 5, "trước khi nghĩ"), (4, 2, "sau khi nghĩ")):
        g = oof_prob(H[m, pi, li], gemv[m]); q = oof_prob(H[m, pi, li], y[m])
        dm = dom[m]
        out(f"- Cùng trạng thái {nm}: đoán Qwen sai {f3(roc_auc_score(y[m][dm == 'M'], q[dm == 'M']))} / {f3(roc_auc_score(y[m][dm == 'V'], q[dm == 'V']))}; "
            f"đoán **Gemini** sai {f3(roc_auc_score(gemv[m][dm == 'M'], g[dm == 'M']))} / {f3(roc_auc_score(gemv[m][dm == 'V'], g[dm == 'V']))}; "
            f"điểm bộ dò Qwen đoán Gemini sai {f3(roc_auc_score(gemv[m][dm == 'M'], q[dm == 'M']))} / {f3(roc_auc_score(gemv[m][dm == 'V'], q[dm == 'V']))} (MMMU-Pro / VMMU).")
    out()


if __name__ == "__main__":
    part1()
    part2()
    (paths.TABLES_DIR / "viega" / "probe_information_31_10.md").write_text("\n".join(L) + "\n", encoding="utf-8")
