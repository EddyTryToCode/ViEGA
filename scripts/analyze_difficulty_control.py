"""Part A of docs/plan_30_10.md (frozen 29/10/2026 17:35 before this script was run). CPU only, saved states.

A1 (hypothesis): does the probe read something about ITS OWN model, beyond generic item difficulty? On the 800 MMMU-Pro items that
    have pre-generation states for both Qwen3-VL-8B and Qwen3-VL-4B (train = the 400 pilot items, test = the other 400):
      label "8B wrong": AUROC(probe on 8B states) > AUROC(probe on 4B states)
      label "4B wrong": AUROC(probe on 4B states) > AUROC(probe on 8B states)
    PASS if both paired differences have bootstrap 95% CI lower bound > 0 (2,000 resamples over items).
A2 (descriptive): AUROC of Dò-trước / Dò-sau on the 1,330 held-out MMMU-Pro items within strata of generic difficulty
    (Gemini right/wrong; on the 400 items with 4B results also 4B right/wrong). Uses information unavailable at run time.
A3 (descriptive): multi-layer probes at `pre` vs the single-layer probe; adopted only if 5-fold CV on the TRAINING set gains >= 0.02.
Probe recipe everywhere as in analyze_probe.fit_probe: StandardScaler + LogisticRegression, layer and C by 5-fold CV on training data.
python scripts/analyze_difficulty_control.py -> results/thesis/tables/viega/difficulty_control.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_probe as ap  # noqa: E402
from src.thesis import data, paths  # noqa: E402
from src.thesis.probe_api import RiskProbe  # noqa: E402

OUT = paths.TABLES_DIR / "viega" / "difficulty_control.md"
LAYERS = [6, 12, 16, 20, 24, 28, 32, 36]
RNG = np.random.default_rng(3407)
B = 2000


def wrong(preds, ids):
    return np.array([not data.as_bool(preds[s]["is_correct"]) for s in ids], float)


def states(sub, run, ids, pos):
    out = {}
    d = ap.PD / sub / run.replace("/", "__")
    for s in ids:
        f = d / f"{s}.npz"
        if f.exists():
            out[s] = np.load(f)["H"][pos].astype(np.float32)  # [layers, dim]
    return out


def fit(Xl, y):
    li, C, m, cv = ap.fit_probe(Xl, y)
    return li, C, m, cv


def boot_diff(y, a, b):
    d = []
    n = len(y)
    for _ in range(B):
        i = RNG.integers(0, n, n)
        if 0 < y[i].sum() < n:
            d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    d = np.array(d)
    return roc_auc_score(y, a) - roc_auc_score(y, b), np.percentile(d, [2.5, 97.5]), float((d <= 0).mean())


def auc_ci(y, s):
    v = []
    n = len(y)
    for _ in range(B):
        i = RNG.integers(0, n, n)
        if 0 < y[i].sum() < n:
            v.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), np.percentile(v, [2.5, 97.5])


def f3(x):
    return f"{x:.3f}".replace(".", ",")


def a1(L):
    pilot, held = ap.ids_file("mmmu_pilot_ids.txt"), ap.ids_file("mmmu_heldout_ids.txt")
    p8, p4 = ap.preds("E4/thinking/C0"), ap.preds("E8/thinking4b/C0")
    s8 = states("states", "E4/thinking/C0", pilot + held, 0)
    s4 = states("states_4b", "E8/thinking4b/C0", pilot + held, 0)
    common = [s for s in s8 if s in s4 and s in p8 and s in p4]
    tr = [s for s in common if s in set(pilot)]
    te = [s for s in common if s not in set(pilot)]
    L += ["## A1. Bộ dò biết về chính mô hình, hay chỉ biết độ khó chung? (giả thuyết, đăng ký trong kế hoạch)", "",
          f"Câu có trạng thái của cả 8B và 4B: {len(common)} (học {len(tr)} câu phần thử, chấm {len(te)} câu giữ riêng).", "",
          "| Nhãn | Bộ dò trên trạng thái của mô hình đó | Bộ dò trên trạng thái mô hình kia | Hiệu [KTC 95%] | p một phía |",
          "|---|---|---|---|---|"]
    res = {}
    for lab, own, other, preds in (("8B sai", s8, s4, p8), ("4B sai", s4, s8, p4)):
        ytr, yte = wrong(preds, tr), wrong(preds, te)
        sc = {}
        for name, st in (("own", own), ("other", other)):
            Xl = [np.stack([st[s][l] for s in tr]) for l in range(len(LAYERS))]
            li, C, m, cv = fit(Xl, ytr)
            sc[name] = (m.predict_proba(np.stack([st[s][li] for s in te]))[:, 1], LAYERS[li], C, cv)
        d, ci, p = boot_diff(yte, sc["own"][0], sc["other"][0])
        res[lab] = ci[0] > 0
        L.append(f"| {lab} ({int(yte.sum())}/{len(yte)} sai) | {f3(roc_auc_score(yte, sc['own'][0]))} (lớp {sc['own'][1]}) | "
                 f"{f3(roc_auc_score(yte, sc['other'][0]))} (lớp {sc['other'][1]}) | {d:+.3f} [{ci[0]:+.3f}; {ci[1]:+.3f}] | {p:.4f} |")
    ok = all(res.values())
    L += ["", f"**A1: {'ĐẠT' if ok else 'KHÔNG ĐẠT'}** (cần cả hai hiệu có cận dưới KTC 95% > 0).", ""]
    # agreement of the two models' failures, for context
    y8, y4 = wrong(p8, te), wrong(p4, te)
    L += [f"Bối cảnh: trên {len(te)} câu chấm, 8B sai {int(y8.sum())}, 4B sai {int(y4.sum())}, cả hai sai {int((y8 * y4).sum())}; "
          f"dùng 'mô hình kia sai' làm điểm rủi ro: AUROC {f3(roc_auc_score(y8, y4))} (cho 8B) và {f3(roc_auc_score(y4, y8))} (cho 4B).", ""]
    return ok


def a2(L):
    held = ap.ids_file("mmmu_heldout_ids.txt")
    p8 = ap.preds("E4/thinking/C0")
    gem = ap.preds("E4/gemini_flash/C0")
    p4 = ap.preds("E8/thinking4b/C0")
    st0 = states("states", "E4/thinking/C0", held, 0)
    st4 = states("states", "E4/thinking/C0", held, 4)
    dt, ds = RiskProbe.load("do_truoc"), RiskProbe.load("do_sau")
    ids = [s for s in held if s in st0 and s in st4 and s in gem]
    y = wrong(p8, ids)
    r_pre = np.array([float(dt.risk(st0[s][LAYERS.index(dt.layer)])) for s in ids])
    r_end = np.array([float(ds.risk(st4[s][LAYERS.index(ds.layer)])) for s in ids])
    g = np.array([data.as_bool(gem[s]["is_correct"]) for s in ids])
    L += ["## A2. AUROC trong cùng mức độ khó chung (mô tả)", "",
          f"{len(ids)} câu MMMU-Pro giữ riêng. 'Độ khó chung' ước bằng việc mô hình khác làm đúng hay sai (thông tin không có lúc chạy thật).", "",
          "| Nhóm | Số câu | 8B sai | Dò-trước | Dò-sau |", "|---|---|---|---|---|"]
    a0, c0 = auc_ci(y, r_pre); a1_, c1 = auc_ci(y, r_end)
    L.append(f"| Tất cả | {len(ids)} | {int(y.sum())} | {f3(a0)} [{f3(c0[0])}; {f3(c0[1])}] | {f3(a1_)} [{f3(c1[0])}; {f3(c1[1])}] |")
    strata = [("Gemini đúng", g), ("Gemini sai", ~g)]
    w_pre = w_end = w_n = 0.0
    for name, m in strata:
        if 0 < y[m].sum() < m.sum():
            ap_, cp = auc_ci(y[m], r_pre[m]); ae_, ce = auc_ci(y[m], r_end[m])
            w_pre += ap_ * m.sum(); w_end += ae_ * m.sum(); w_n += m.sum()
            L.append(f"| {name} | {int(m.sum())} | {int(y[m].sum())} | {f3(ap_)} [{f3(cp[0])}; {f3(cp[1])}] | {f3(ae_)} [{f3(ce[0])}; {f3(ce[1])}] |")
    L.append(f"| Trung bình có trọng số trong nhóm (Gemini) | {int(w_n)} | | {f3(w_pre / w_n)} | {f3(w_end / w_n)} |")
    ids4 = [i for i, s in enumerate(ids) if s in p4]
    if ids4:
        ii = np.array(ids4)
        f4 = np.array([data.as_bool(p4[ids[i]]["is_correct"]) for i in ii])
        w_pre = w_end = w_n = 0.0
        for gname, gm in (("Gemini đúng", g[ii]), ("Gemini sai", ~g[ii])):
            for fname, fm in (("4B đúng", f4), ("4B sai", ~f4)):
                m = gm & fm
                yy = y[ii][m]
                if m.sum() >= 20 and 0 < yy.sum() < m.sum():
                    ap_ = roc_auc_score(yy, r_pre[ii][m]); ae_ = roc_auc_score(yy, r_end[ii][m])
                    w_pre += ap_ * m.sum(); w_end += ae_ * m.sum(); w_n += m.sum()
                    L.append(f"| {gname}, {fname} | {int(m.sum())} | {int(yy.sum())} | {f3(ap_)} | {f3(ae_)} |")
        if w_n:
            L.append(f"| Trung bình có trọng số trong nhóm (Gemini × 4B, nhóm ≥ 20 câu) | {int(w_n)} | | {f3(w_pre / w_n)} | {f3(w_end / w_n)} |")
    L += ["", f"Để so: dùng 'Gemini sai' làm điểm rủi ro cho 8B: AUROC {f3(roc_auc_score(y, (~g).astype(float)))}.", ""]


def a3(L):
    pilot, held = ap.ids_file("mmmu_pilot_ids.txt"), ap.ids_file("mmmu_heldout_ids.txt")
    mm = ap.preds("E4/thinking/C0")
    runs = [("E4/thinking/C0", pilot, mm), ("E1/thinking/C0", [r["sample_id"] for r in data.read_set("H")], ap.preds("E1/thinking/C0")),
            ("E5/thinking/C0", [r["sample_id"] for r in data.read_set("X")], ap.preds("E5/thinking/C0"))]
    Xtr, ytr = [], []
    for run, ids, pr in runs:
        st = states("states", run, ids, 0)
        for s in ids:
            if s in st and s in pr:
                Xtr.append(st[s]); ytr.append(not data.as_bool(pr[s]["is_correct"]))
    Xtr, ytr = np.stack(Xtr), np.array(ytr, float)
    ste = states("states", "E4/thinking/C0", held, 0)
    te = [s for s in held if s in ste]
    Xte, yte = np.stack([ste[s] for s in te]), wrong(mm, te)
    skf = StratifiedKFold(5, shuffle=True, random_state=0)

    def cv_scores(make, X):
        out = np.zeros(len(ytr))
        for a, b in skf.split(X if X.ndim == 2 else X[:, 0], ytr):
            out[b] = make(X[a], ytr[a])(X[b])
        return roc_auc_score(ytr, out)

    def lr(C):
        def make(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X, y)
            return lambda Z: m.predict_proba(Z)[:, 1]
        return make

    li, C, m1, cv1 = ap.fit_probe([Xtr[:, l] for l in range(len(LAYERS))], ytr)
    single_te = m1.predict_proba(Xte[:, li])[:, 1]
    # per-layer CV scores to rank layers (training data only)
    per = []
    for l in range(len(LAYERS)):
        per.append(cv_scores(lr(C), Xtr[:, l]))
    top3 = list(np.argsort(per)[::-1][:3])

    def avg_make(X, y):
        ms = [make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[:, l], y) for l in range(X.shape[1])]
        return lambda Z: np.mean([m.predict_proba(Z[:, l])[:, 1] for l, m in enumerate(ms)], axis=0)

    cv_avg = cv_scores(avg_make, Xtr)
    cat_tr = Xtr[:, top3].reshape(len(Xtr), -1); cat_te = Xte[:, top3].reshape(len(Xte), -1)
    cv_cat = cv_scores(lr(C / 3), cat_tr)
    avg_te = avg_make(Xtr, ytr)(Xte)
    cat_te_s = lr(C / 3)(cat_tr, ytr)(cat_te)
    L += ["## A3. Ghép nhiều lớp ở vị trí trước khi nghĩ (mô tả)", "",
          f"Học {len(ytr)} câu (MMMU-Pro phần thử + VMMU H + X), chấm {len(te)} câu MMMU-Pro giữ riêng. Quy tắc chọn: chỉ dùng nếu "
          "kiểm định chéo trên tập học hơn bộ dò một lớp ≥ 0,02.", "",
          "| Bộ dò | Kiểm định chéo (tập học) | AUROC giữ riêng [KTC 95%] |", "|---|---|---|"]
    for name, cv, s in ((f"Một lớp (lớp {LAYERS[li]}, C = {C})", cv1, single_te), ("Trung bình 8 bộ dò một lớp", cv_avg, avg_te),
                        (f"Nối 3 lớp tốt nhất trên tập học ({', '.join(str(LAYERS[t]) for t in top3)})", cv_cat, cat_te_s)):
        a, c = auc_ci(yte, s)
        L.append(f"| {name} | {f3(cv)} | {f3(a)} [{f3(c[0])}; {f3(c[1])}] |")
    best = max(cv_avg, cv_cat) - cv1
    L += ["", f"Mức hơn tốt nhất trên kiểm định chéo tập học: {best:+.3f} ⇒ "
          f"{'dùng bản nhiều lớp' if best >= 0.02 else 'giữ bộ dò một lớp'} (theo quy tắc viết trước).", ""]


def main():
    L = ["# Phần A của kế hoạch 30/10: độ khó chung và nhiều lớp (CPU, trạng thái đã lưu)", "",
         "Kế hoạch: docs/plan_30_10.md (khóa 29/10/2026 17:35). A1 là giả thuyết; A2, A3 là mô tả.", ""]
    a1(L); a2(L); a3(L)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
