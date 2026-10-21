"""Calibrated, exportable risk probes for an agent harness (exploratory; docs/probe_upgrade_plan.md applies).

- Fits the Dò-trước (pre) and Dò-sau (end) probes on the usual training set (MMMU-Pro pilot + VMMU H + X), with
  Platt calibration fitted by 5-fold cross-validation on the training set only (reported; it does not help, so routing
  and the reliability table use the raw probe, which is already well calibrated).
- Reports on the 1,329 held-out MMMU-Pro items: AUROC, Brier, ECE (15 bins), reliability table, and for early
  routing with Dò-trước the share of Qwen thinking tokens that would never be generated.
- Exports each probe to results/thesis/viega/probe_export/<name>.npz for src/thesis/probe_api.py.

Run: python scripts/probe_harness.py -> results/thesis/tables/viega/probe_harness.md
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_probe as ap  # noqa: E402
from src.thesis import data, paths  # noqa: E402

OUT = paths.TABLES_DIR / "viega" / "probe_harness.md"
EXPORT = paths.RESULTS_DIR / "viega" / "probe_export"


def ece(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def main() -> None:
    heldout, pilot = ap.ids_file("mmmu_heldout_ids.txt"), ap.ids_file("mmmu_pilot_ids.txt")
    sd = str(ap.PD / "states")
    runs = {"mm": "E4/thinking/C0", "H": "E1/thinking/C0", "X": "E5/thinking/C0"}
    pr = {k: ap.preds(r) for k, r in runs.items()}
    gem = ap.preds("E4/gemini_flash/C0")
    st = {"mm": ap.load_states(sd, runs["mm"], pilot + heldout),
          "H": ap.load_states(sd, runs["H"], [r["sample_id"] for r in data.read_set("H")]),
          "X": ap.load_states(sd, runs["X"], [r["sample_id"] for r in data.read_set("X")])}
    train = [("mm", s) for s in pilot if s in st["mm"]] + [("H", s) for s in st["H"]] + [("X", s) for s in st["X"]]
    test = [("mm", s) for s in heldout if s in st["mm"] and s in gem]
    layers = st["mm"][test[0][1]][2]["layers"]

    def H(items, pos, li):
        return np.stack([st[k][s][0][ap.POS.index(pos), li] for k, s in items])

    ytr = np.array([not pr[k][s]["is_correct"] for k, s in train])
    yte = np.array([not pr[k][s]["is_correct"] for k, s in test]).astype(float)
    L = ["# Bộ dò cho harness: hiệu chỉnh, tốc độ, định tuyến sớm (thăm dò)", "",
         f"Tập học {len(train)} câu (hiệu chỉnh Platt bằng CV 5 phần trên tập học); kiểm tra {len(test)} câu MMMU-Pro giữ riêng.", "",
         "| Bộ dò | Lớp | AUROC | Brier thô | Brier hiệu chỉnh | ECE thô | ECE hiệu chỉnh | Thời gian chấm / câu |", "|---|---|---|---|---|---|---|---|"]
    EXPORT.mkdir(parents=True, exist_ok=True)
    cal_scores = {}
    for name, pos in (("do_truoc", "pre"), ("do_sau", "end")):
        li, C, raw, _ = ap.fit_probe([H(train, pos, l) for l in range(len(layers))], ytr)
        Xtr, Xte = H(train, pos, li), H(test, pos, li)
        p_raw = raw.predict_proba(Xte)[:, 1]
        cal = CalibratedClassifierCV(make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)), method="sigmoid", cv=5).fit(Xtr, ytr)
        p_cal = cal.predict_proba(Xte)[:, 1]
        cal_scores[name] = p_raw  # the raw probe is already well calibrated; CV-Platt made things worse (see table)
        # export: one linear model (refit on all training data) + averaged Platt parameters from the CV folds
        sc, lr = raw.named_steps["standardscaler"], raw.named_steps["logisticregression"]
        z_tr = raw.decision_function(Xtr)
        platt = LogisticRegression(C=1e6, max_iter=2000).fit(z_tr.reshape(-1, 1), ytr)  # in-sample Platt for the exported model
        np.savez(EXPORT / f"{name}.npz", mean=sc.mean_.astype(np.float32), scale=sc.scale_.astype(np.float32),
                 coef=lr.coef_[0].astype(np.float32), intercept=np.float32(lr.intercept_[0]),
                 platt_a=np.float32(platt.coef_[0, 0]), platt_b=np.float32(platt.intercept_[0]),
                 meta=json.dumps({"model": "Qwen3-VL-8B-Thinking (bf16 read of the llama.cpp Q4_K_M trace)", "layer": int(layers[li]),
                                  "position": pos, "C": C, "label": "Qwen answer wrong", "n_train": len(train),
                                  "train": "MMMU-Pro pilot 399 + VMMU H 210 + X 550", "states": "scripts/extract_states.py"}))
        w, b = (lr.coef_[0] / sc.scale_).astype(np.float32), np.float32(lr.intercept_[0] - (lr.coef_[0] * sc.mean_ / sc.scale_).sum())
        t0 = time.perf_counter()
        for _ in range(20):
            _ = 1 / (1 + np.exp(-(Xte @ w + b)))
        per_item_us = (time.perf_counter() - t0) / (20 * len(Xte)) * 1e6
        L.append(f"| {name} ({pos}) | {layers[li]} | {ap.auroc(yte, p_raw):.3f} | {np.mean((p_raw - yte) ** 2):.3f} | {np.mean((p_cal - yte) ** 2):.3f} | "
                 f"{ece(yte, p_raw):.3f} | {ece(yte, p_cal):.3f} | {per_item_us:.1f} µs |")

    L += ["", "## Biểu đồ độ tin cậy (Dò-sau, bản thô)", "", "| Rủi ro dự báo | Số câu | Tỉ lệ sai thực tế |", "|---|---|---|"]
    p = cal_scores["do_sau"]
    for lo in np.arange(0, 1, 0.1):
        m = (p >= lo) & (p < lo + 0.1 if lo < 0.9 else p <= 1)
        if m.any():
            L.append(f"| {lo:.1f}–{lo + 0.1:.1f} | {int(m.sum())} | {yte[m].mean():.3f} |")

    qok = np.array([bool(pr[k][s]["is_correct"]) for k, s in test]); gok = np.array([bool(gem[s]["is_correct"]) for k, s in test])
    toks = np.array([float(pr[k][s].get("completion_tokens") or 0) for k, s in test])
    L += ["", "## Định tuyến sớm bằng Dò-trước (trước khi Qwen suy nghĩ)", "",
          f"Qwen một mình {qok.mean():.3f}; Gemini một mình {gok.mean():.3f}. Câu được chuyển thì Qwen không phải sinh token suy nghĩ nào.", "",
          "| Chuyển | Độ chính xác | Ngẫu nhiên | Token suy nghĩ của Qwen tiết kiệm được |", "|---|---|---|---|"]
    pre = cal_scores["do_truoc"]
    for k in (0.1, 0.2, 0.3):
        n = int(round(k * len(test))); sel = np.zeros(len(test), bool); sel[np.argsort(-pre)[:n]] = True
        acc = np.where(sel, gok, qok).mean()
        rnd = qok.mean() * (1 - k) + gok.mean() * k
        L.append(f"| {int(k * 100)}% | {acc:.3f} | {rnd:.3f} | {toks[sel].sum() / toks.sum():.1%} |")
    # ---- Vietnamese held-out set T (200 VMMU items, never in training), Gemini answers from the full VMMU run
    st["T"] = ap.load_states(sd, "E3/thinking/C0", [r["sample_id"] for r in data.read_set("T")])
    pT = ap.preds("E3/thinking/C0")
    gv = {}
    for line in open(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl", encoding="utf-8"):
        r = json.loads(line); gv[r["sample_id"]] = r
    tT = [("T", s) for s in st["T"] if s in gv]
    qT = np.array([bool(pT[s]["is_correct"]) for _, s in tT]); gT = np.array([bool(gv[s].get("is_correct", gv[s].get("correct"))) for _, s in tT])
    tokT = np.array([float(pT[s].get("completion_tokens") or 0) for _, s in tT])
    L += ["", "## Đề tiếng Việt: tập Kiểm tra VMMU (không có trong tập học)", "",
          f"{len(tT)} câu; Qwen một mình {qT.mean():.3f}; Gemini một mình {gT.mean():.3f}.", "",
          "| Bộ dò | AUROC | ECE | Chuyển 20%: đúng | Ngẫu nhiên | Bớt token |", "|---|---|---|---|---|---|"]
    for name in ("do_truoc", "do_sau"):
        z = np.load(EXPORT / f"{name}.npz"); meta = json.loads(str(z["meta"]))
        li = layers.index(meta["layer"]); pos = meta["position"]
        w = z["coef"] / z["scale"]; b = float(z["intercept"] - (z["coef"] * z["mean"] / z["scale"]).sum())
        r = 1 / (1 + np.exp(-(H(tT, pos, li) @ w + b)))
        n = int(round(0.2 * len(tT))); sel = np.zeros(len(tT), bool); sel[np.argsort(-r)[:n]] = True
        L.append(f"| {name} ({pos}) | {ap.auroc(~qT, r):.3f} | {ece((~qT).astype(float), r):.3f} | {np.where(sel, gT, qT).mean():.3f} | "
                 f"{qT.mean() * 0.8 + gT.mean() * 0.2:.3f} | {tokT[sel].sum() / tokT.sum():.1%} |")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
