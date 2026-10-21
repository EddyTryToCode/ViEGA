"""Exploratory probe upgrades (docs/probe_upgrade_plan.md, written before running).

All hyper-parameters are chosen by 5-fold CV on the training data; every variant is reported on the 1,329 held-out
MMMU-Pro items. Run: python scripts/probe_upgrade.py -> results/thesis/tables/viega/probe_upgrade.md
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_probe as ap  # noqa: E402
from src.thesis import data, paths  # noqa: E402

OUT = paths.TABLES_DIR / "viega" / "probe_upgrade.md"
SKF = StratifiedKFold(5, shuffle=True, random_state=0)
CS = ap.CS


def cv_auc(make, X, y):
    return float(np.mean([ap.auroc(y[va], make().fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]) for tr, va in SKF.split(X, y)]))


def oof(make, X, y):
    s = np.zeros(len(y))
    for tr, va in SKF.split(X, y):
        s[va] = make().fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return s


def logit(C):
    return lambda: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def pca_logit(C, k=256):
    return lambda: make_pipeline(StandardScaler(), PCA(k, random_state=0), LogisticRegression(C=C, max_iter=3000))


def pca_mlp(alpha, k=256):
    return lambda: make_pipeline(StandardScaler(), PCA(k, random_state=0),
                                 MLPClassifier((128,), alpha=alpha, early_stopping=True, max_iter=500, random_state=0))


def best(makers, X, y):
    scored = [(cv_auc(m, X, y), name, m) for name, m in makers]
    return max(scored, key=lambda t: t[0])


def main() -> None:
    heldout, pilot = ap.ids_file("mmmu_heldout_ids.txt"), ap.ids_file("mmmu_pilot_ids.txt")
    sd = str(ap.PD / "states")
    runs = {"mm": "E4/thinking/C0", "H": "E1/thinking/C0", "X": "E5/thinking/C0", "T": "E3/thinking/C0", "F": "E1F/thinking/C0"}
    pr = {k: ap.preds(r) for k, r in runs.items()}
    gem = ap.preds("E4/gemini_flash/C0")
    st = {"mm": ap.load_states(sd, runs["mm"], pilot + heldout),
          "H": ap.load_states(sd, runs["H"], [r["sample_id"] for r in data.read_set("H")]),
          "X": ap.load_states(sd, runs["X"], [r["sample_id"] for r in data.read_set("X")]),
          "T": ap.load_states(sd, runs["T"], [r["sample_id"] for r in data.read_set("T")]),
          "F": ap.load_states(sd, runs["F"], [r["sample_id"] for r in data.read_set("F")])}
    train = [("mm", s) for s in pilot if s in st["mm"]] + [("H", s) for s in st["H"]] + [("X", s) for s in st["X"]]
    extra = [("T", s) for s in st["T"]] + [("F", s) for s in st["F"]]
    test = [("mm", s) for s in heldout if s in st["mm"] and s in gem]

    def H(items, pos, li):
        return np.stack([st[k][s][0][ap.POS.index(pos), li] for k, s in items])

    def lab(items):
        return np.array([not pr[k][s]["is_correct"] for k, s in items])

    def side(items):
        rows = []
        for k, s in items:
            Hh, tok, meta = st[k][s]
            r = pr[k][s]
            letters = {}
            p_after = 0.5
            try:
                z = np.load(Path(sd) / runs[k].replace("/", "__") / f"{s}.npz")
                letters = json.loads(str(z["letters"]))
                tot = sum(letters.values()) or 1.0
                p_after = letters.get(str(r.get("parsed_answer") or ""), 0.0) / tot
            except Exception:
                pass
            rows.append([1 - p_after, ap.deepconf(tok)["conf_lowest"], math.log1p(r.get("completion_tokens") or 0)])
        return np.array(rows, float)

    ytr, yte = lab(train), lab(test)
    L = ["# Nâng cấp bộ dò — thăm dò (docs/probe_upgrade_plan.md)", "",
         f"Tập học {len(train)} câu; thêm {len(extra)} câu VMMU cho B5; kiểm tra {len(test)} câu MMMU-Pro giữ riêng.", ""]

    # B0: single layer at end
    n_layers = st["mm"][test[0][1]][0].shape[1]
    b0 = max(((cv_auc(logit(C), H(train, "end", li), ytr), li, C) for li in range(n_layers) for C in CS))
    cv0, li0, C0 = b0
    m0 = logit(C0)().fit(H(train, "end", li0), ytr)
    S, CV = {}, {}
    S["B0 logistic, 1 lớp, end"] = m0.predict_proba(H(test, "end", li0))[:, 1]; CV["B0 logistic, 1 lớp, end"] = cv0
    # pre probe (for stacking)
    bp = max(((cv_auc(logit(C), H(train, "pre", li), ytr), li, C) for li in range(n_layers) for C in CS))
    _, lip, Cp = bp

    # B1: concat 8 layers at end
    Xtr1 = np.concatenate([H(train, "end", li) for li in range(n_layers)], 1)
    Xte1 = np.concatenate([H(test, "end", li) for li in range(n_layers)], 1)
    cv1, _, mk1 = best([(C, pca_logit(C)) for C in CS], Xtr1, ytr)
    S["B1 ghép 8 lớp (PCA 256)"] = mk1().fit(Xtr1, ytr).predict_proba(Xte1)[:, 1]; CV["B1 ghép 8 lớp (PCA 256)"] = cv1

    # B2: concat 5 positions at layer li0
    Xtr2 = np.concatenate([H(train, p, li0) for p in ap.POS], 1)
    Xte2 = np.concatenate([H(test, p, li0) for p in ap.POS], 1)
    cv2, _, mk2 = best([(C, pca_logit(C)) for C in CS], Xtr2, ytr)
    S["B2 ghép 5 vị trí (PCA 256)"] = mk2().fit(Xtr2, ytr).predict_proba(Xte2)[:, 1]; CV["B2 ghép 5 vị trí (PCA 256)"] = cv2

    # B3: MLP on layer li0 at end
    Xtr3, Xte3 = H(train, "end", li0), H(test, "end", li0)
    cv3, _, mk3 = best([(a, pca_mlp(a)) for a in (1e-3, 1e-2, 1e-1, 1.0)], Xtr3, ytr)
    S["B3 MLP (PCA 256)"] = mk3().fit(Xtr3, ytr).predict_proba(Xte3)[:, 1]; CV["B3 MLP (PCA 256)"] = cv3

    # B4 / B6: stacking with out-of-fold probe scores
    def stack_feats(items_tr, items_te, y_for_probe):
        ftr = np.column_stack([oof(logit(C0), H(items_tr, "end", li0), y_for_probe), oof(logit(Cp), H(items_tr, "pre", lip), y_for_probe), side(items_tr)])
        mend = logit(C0)().fit(H(items_tr, "end", li0), y_for_probe); mpre = logit(Cp)().fit(H(items_tr, "pre", lip), y_for_probe)
        fte = np.column_stack([mend.predict_proba(H(items_te, "end", li0))[:, 1], mpre.predict_proba(H(items_te, "pre", lip))[:, 1], side(items_te)])
        return ftr, fte
    ftr, fte = stack_feats(train, test, ytr)
    cv4, _, mk4 = best([(C, logit(C)) for C in CS], ftr, ytr)
    S["B4 xếp chồng (bộ dò + p_after + DeepConf + độ dài)"] = mk4().fit(ftr, ytr).predict_proba(fte)[:, 1]
    CV["B4 xếp chồng (bộ dò + p_after + DeepConf + độ dài)"] = cv4

    # B5: more training data
    tr5 = train + extra; y5 = lab(tr5)
    b5 = max(((cv_auc(logit(C), H(tr5, "end", li), y5), li, C) for li in range(n_layers) for C in CS))
    cv5, li5, C5 = b5
    S["B5 B0 + 400 câu VMMU"] = logit(C5)().fit(H(tr5, "end", li5), y5).predict_proba(H(test, "end", li5))[:, 1]
    CV["B5 B0 + 400 câu VMMU (CV trên tập học lớn hơn)"] = cv5

    # B6: routing label (train items need a Gemini answer: only MMMU-Pro pilot has one)
    tr6 = [(k, s) for k, s in train if k == "mm" and s in gem]
    y6 = np.array([(not pr[k][s]["is_correct"]) and bool(gem[s]["is_correct"]) for k, s in tr6])
    f6tr, f6te = stack_feats(tr6, test, lab(tr6))
    cv6, _, mk6 = best([(C, logit(C)) for C in CS], f6tr, y6)
    route6 = mk6().fit(f6tr, y6).predict_proba(f6te)[:, 1]

    # ---- report
    idx = ap.boot_idx(len(test))
    L += ["## AUROC dự đoán câu sai", "", "| Biến thể | CV trên tập học | AUROC kiểm tra [KTC 95%] | Chênh với B0 [KTC 95%] |", "|---|---|---|---|"]
    base = S["B0 logistic, 1 lớp, end"]
    for name, s in S.items():
        lo, hi = ap.ci(yte, s, idx)
        cvk = CV.get(name, CV.get(name + " (CV trên tập học lớn hơn)"))
        if name.startswith("B5"):
            cvk = CV["B5 B0 + 400 câu VMMU (CV trên tập học lớn hơn)"]
        d = "–" if name.startswith("B0") else "{:+.3f} [{:+.3f}; {:+.3f}]".format(*(lambda r: (r[0], r[1][0], r[1][1]))(ap.paired(yte, s, base, idx)))
        L.append(f"| {name} | {cvk:.3f} | {ap.auroc(yte, s):.3f} [{lo:.3f}; {hi:.3f}] | {d} |")
    L += ["", f"B0: lớp chỉ số {li0} (C = {C0}); bộ dò pre: lớp chỉ số {lip} (C = {Cp}). B6 học trên {len(tr6)} câu pilot (CV {cv6:.3f}).", ""]

    qok = np.array([bool(pr[k][s]["is_correct"]) for k, s in test]); gok = np.array([bool(gem[s]["is_correct"]) for k, s in test])
    L += ["## Độ chính xác khi chuyển k% câu rủi ro nhất sang Gemini", "",
          f"Qwen một mình {qok.mean():.3f}; Gemini một mình {gok.mean():.3f}.", "",
          "| Điểm rủi ro | k = 10% | k = 20% | k = 30% |", "|---|---|---|---|"]
    rng = np.random.default_rng(0)
    routes = dict(S); routes["B6 nhãn định tuyến (Qwen sai và Gemini đúng)"] = route6
    routes["Ngẫu nhiên (trung bình 200 lần)"] = None
    routes["Lý tưởng (biết trước)"] = ((~qok) & gok).astype(float) + 0.5 * (~qok)
    for name, s in routes.items():
        cells = []
        for k in (0.1, 0.2, 0.3):
            n = int(round(k * len(test)))
            if s is None:
                accs = []
                for _ in range(200):
                    sel = np.zeros(len(test), bool); sel[rng.choice(len(test), n, replace=False)] = True
                    accs.append(np.where(sel, gok, qok).mean())
                cells.append(f"{np.mean(accs):.3f}")
            else:
                sel = np.zeros(len(test), bool); sel[np.argsort(-s)[:n]] = True
                cells.append(f"{np.where(sel, gok, qok).mean():.3f}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
