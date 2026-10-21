"""Whole-benchmark evaluation of Dò-trước and Dò-sau with 5-fold cross-fitting (EXPLORATORY, not pre-registered).

Answers "how good is it on the whole benchmark, not on a subset?": every item of VMMU (2.548) and MMMU-Pro vision (1.730)
is scored by a probe trained on the other four folds of the same benchmark, so no item is scored by a probe that saw it.
Same recipe as the exported probes (standardize + logistic, C = 0.001; Dò-trước layer 28 at `pre`, Dò-sau layer 16 at
`end`). Dò-sau needs the full reasoning trace, which exists for all of MMMU-Pro but only for the 1.051 VMMU items of
the sets Phát triển / Cạn ngân sách / Kiểm tra / Câu sai.
Baselines: random routing, a cross-fitted control on subject + log prompt length (known before thinking), thinking
length (known after thinking, Dò-sau only), and the ideal router. Metrics as in final_eval.py. Bootstrap 1.000.

Run: python scripts/full_benchmark_eval.py -> results/thesis/tables/viega/full_benchmark.md
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_probe as ap  # noqa: E402
import final_eval as fe  # noqa: E402
from src.thesis import data, paths  # noqa: E402

OUT = paths.TABLES_DIR / "viega" / "full_benchmark.md"
SD = paths.RESULTS_DIR / "viega" / "probe"
SET_RUNS = {"H": "E1/thinking/C0", "X": "E5/thinking/C0", "T": "E3/thinking/C0", "F": "E1F/thinking/C0"}
PROBES = {"Dò-trước": ("pre", 28), "Dò-sau": ("end", 16)}


def jl(p):
    return {json.loads(l)["sample_id"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


def state(f, pos, layer):
    z = np.load(f)
    meta = json.loads(str(z["meta"]))
    H = z["H"]
    row = 0 if H.shape[0] == 1 else ap.POS.index(pos)
    return H[row, meta["layers"].index(layer)].astype(np.float32)


def vmmu(probe):
    """Dò-trước: all VMMU items, labels of the original baseline run (one consistent run).
    Dò-sau: items with a reasoning trace; label from the run that produced that trace."""
    pos, layer = PROBES[probe]
    base = jl(paths.BASELINE_THINKING_PREDICTIONS)
    gem = jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")
    src, lab = {}, {}
    for k, run in SET_RUNS.items():
        pr = ap.preds(run)
        for r in data.read_set(k):
            s = r["sample_id"]
            f = SD / "states" / run.replace("/", "__") / f"{s}.npz"
            if s in pr and f.exists() and s not in src:
                src[s], lab[s] = f, pr[s]
    if probe == "Dò-trước":
        for s in base:
            f = SD / "states_vmmu_pre" / "BASE__thinking__C0" / f"{s}.npz"
            if s not in src and f.exists():
                src[s] = f
        lab = base
    ids = [s for s in base if s in src]
    return ids, src, lab, {s: data.as_bool(gem[s]["is_correct"]) for s in ids}, pos, layer


def mmmu(probe):
    pos, layer = PROBES[probe]
    pr, gem = ap.preds("E4/thinking/C0"), ap.preds("E4/gemini_flash/C0")
    ids = [s for s in pr if (SD / "states" / "E4__thinking__C0" / f"{s}.npz").exists()]
    src = {s: SD / "states" / "E4__thinking__C0" / f"{s}.npz" for s in ids}
    return ids, src, pr, {s: data.as_bool(gem[s]["is_correct"]) for s in ids}, pos, layer


def crossfit(X, y, make, seed=0):
    out = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        out[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


def evaluate(bench, probe):
    ids, src, lab, gem, pos, layer = (vmmu if bench == "VMMU" else mmmu)(probe)
    X = np.stack([state(src[s], pos, layer) for s in ids])
    y = np.array([not data.as_bool(lab[s]["is_correct"]) for s in ids], float)
    qok, gok = 1 - y, np.array([gem[s] for s in ids], float)
    toks = np.array([float(lab[s].get("completion_tokens") or 0) for s in ids])
    ctrl_x = np.array([[lab[s]["subject"], math.log1p(float(lab[s]["prompt_tokens"]))] for s in ids], object)
    S = {probe: crossfit(X, y, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=5000)))}
    enc = OneHotEncoder(handle_unknown="ignore").fit(ctrl_x[:, :1])
    C = np.hstack([enc.transform(ctrl_x[:, :1]).toarray(), ctrl_x[:, 1:].astype(float)])
    S["Đối chứng môn + độ dài"] = crossfit(C, y, lambda: LogisticRegression(max_iter=5000))
    if probe == "Dò-sau":
        S["Độ dài suy nghĩ"] = toks
    return ids, y, qok, gok, toks, S


def main() -> None:
    L = ["# Dò-trước và Dò-sau trên trọn benchmark (kiểm định chéo 5 phần; THĂM DÒ, không đăng ký trước)", "",
         "Mỗi câu được chấm bởi bộ dò học trên 4/5 còn lại của cùng benchmark. Ngoặc vuông: KTC 95% bootstrap (1.000 lần).",
         "AUROC, APGR càng lớn càng tốt; AURC, ECE, CPT(80%) càng nhỏ càng tốt. Ngẫu nhiên: AUROC 0,5, APGR ≈ 0,55, CPT(80%) = 80%.", ""]
    for bench, probe in (("VMMU", "Dò-trước"), ("MMMU-Pro", "Dò-trước"), ("VMMU", "Dò-sau"), ("MMMU-Pro", "Dò-sau")):
        ids, y, qok, gok, toks, S = evaluate(bench, probe)
        k = int(round(0.2 * len(ids)))
        ideal = np.zeros(len(ids), bool); ideal[np.argsort(-(gok - qok), kind="stable")[:k]] = True
        L += [f"## {probe} — {bench}: {len(ids)} câu; Qwen {qok.mean():.1%}, Gemini {gok.mean():.1%}", "",
              "| Tín hiệu | AUROC | AURC (lý tưởng " + fe.fmt(fe.aurc_opt(y)) + ") | ECE | APGR | CPT(80%) | Chuyển 20%: độ chính xác |",
              "|---|---|---|---|---|---|---|"]
        for name, s in S.items():
            is_p = name == probe or name.startswith("Đối chứng")
            L.append(f"| {name} | {fe.fmt(roc_auc_score(y, s), fe.boot(roc_auc_score, y, s))} | {fe.fmt(fe.aurc(y, s))} | "
                     f"{fe.fmt(fe.ece(y, s)) if is_p else '–'} | {fe.fmt(fe.pgr_curve(s, qok, gok).mean(), d=2)} | "
                     f"{fe.cpt(s, qok, gok, 0.8):.0%} | {fe.route_acc(s, qok, gok, 0.2):.1%} |")
        L.append(f"| Ngẫu nhiên | 0,500 | {fe.fmt(y.mean())} | – | ≈0,55 | 80% | {0.8 * qok.mean() + 0.2 * gok.mean():.1%} |")
        L.append(f"| Lý tưởng | 1,000 | {fe.fmt(fe.aurc_opt(y))} | – | – | – | {np.where(ideal, gok, qok).mean():.1%} |")
        if probe == "Dò-trước":
            sel = np.zeros(len(ids), bool); sel[np.argsort(-S[probe], kind="stable")[:k]] = True
            L.append(f"\nChuyển 20% ngay khi đọc đề: Qwen bớt {toks[sel].sum() / toks.sum():.1%} token suy nghĩ.")
        L.append("")
        print("\n".join(L[-12:]), flush=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
