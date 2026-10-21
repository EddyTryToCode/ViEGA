"""Pre-registered scoring of Dò-trước on the unused part of VMMU (docs/vmmu_pre_routing_prereg.md).
Written BEFORE the states exist. Run once: python scripts/analyze_vmmu_pre.py [states_dir]
-> results/thesis/tables/viega/vmmu_pre_routing.md
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import final_eval as fe  # noqa: E402
from src.thesis import data, paths, stats  # noqa: E402
from src.thesis.probe_api import RiskProbe  # noqa: E402

STATES = Path(sys.argv[1]) if len(sys.argv) > 1 else paths.RESULTS_DIR / "viega" / "probe" / "states_vmmu_pre"
OUT = paths.TABLES_DIR / "viega" / "vmmu_pre_routing.md"
AUDIT = paths.TABLES_DIR / "benchmark_audit"
RNG = np.random.default_rng(3407)
NB = 2000
SUBJECTS = ["Biology", "Chemistry", "DrivingTest", "Geography", "IQTest", "Math", "Physics"]


def jl(p):
    return {json.loads(l)["sample_id"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


def gt_excluded():
    with open(AUDIT / "human_verify_high_confidence.csv", encoding="utf-8-sig") as f:
        bad = {r["sample_id"] for r in csv.DictReader(f) if r["human_agrees"] == "Y"}
    with open(AUDIT / "gt_audit_both_wrong_claude.csv", encoding="utf-8-sig") as f:
        bad |= {r["sample_id"] for r in csv.DictReader(f) if r["verdict"] in ("AMBIGUOUS", "ITEM_INVALID")}
    return bad


def feats(recs, ids):
    return np.array([[math.log1p(recs[s]["prompt_tokens"])] + [recs[s]["subject"] == k for k in SUBJECTS] for s in ids], float)


def main() -> None:
    base = jl(paths.BASELINE_THINKING_PREDICTIONS)
    gem = jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")
    used = set()
    for s in "HXTF":
        used |= {r["sample_id"] for r in data.read_set(s)}
    pool = [s for s in base if s not in used]
    probe = RiskProbe.load("do_truoc")
    risk, missing = {}, []
    for s in pool:
        f = STATES / "BASE__thinking__C0" / f"{s}.npz"
        if not f.exists():
            missing.append(s); continue
        z = np.load(f); meta = json.loads(str(z["meta"]))
        risk[s] = float(probe.risk(z["H"][0, meta["layers"].index(probe.layer)].astype(np.float32)))
    other = {s for s in pool if base[s].get("backend") != "llama.cpp"}
    excl = gt_excluded()

    # pre-generation control: subject + log prompt length, trained on the sets used for development
    tr_runs = {"H": "E1/thinking/C0", "X": "E5/thinking/C0", "T": "E3/thinking/C0", "F": "E1F/thinking/C0"}
    tr_ids, tr_y, tr_rec = [], [], {}
    for k, run in tr_runs.items():
        pr = jl(paths.RUNS_DIR / run / "predictions.jsonl")
        for r in data.read_set(k):
            s = r["sample_id"]
            if s in pr:
                tr_rec[s] = dict(pr[s], subject=r.get("subject") or pr[s].get("subject")); tr_ids.append(s); tr_y.append(not pr[s]["is_correct"])
    ctrl = LogisticRegression(max_iter=2000).fit(feats(tr_rec, tr_ids), np.array(tr_y))

    L = ["# Dò-trước trên phần VMMU chưa dùng — kết quả đăng ký trước (docs/vmmu_pre_routing_prereg.md)", "",
         f"Câu trong phần chưa dùng: {len(pool)}; có trạng thái: {len(risk)}; thiếu: {len(missing)}; "
         f"chạy bằng hệ thống khác: {len(other)}; đáp án chuẩn sai/mơ hồ/không hợp lệ: {len(set(pool) & excl)}.", ""]
    results = {}
    for label, keep in (("chính", lambda s: s not in other and s not in excl), ("độ nhạy: giữ tất cả", lambda s: True)):
        ids = [s for s in pool if s in risk and keep(s)]
        y = np.array([not base[s]["is_correct"] for s in ids]).astype(float)
        qok, gok = 1 - y, np.array([bool(gem[s]["is_correct"]) for s in ids]).astype(float)
        toks = np.array([float(base[s].get("completion_tokens") or 0) for s in ids])
        r = np.array([risk[s] for s in ids]); c = ctrl.predict_proba(feats(base, ids))[:, 1]
        idx = [RNG.integers(0, len(ids), len(ids)) for _ in range(NB)]
        d_auc = np.array([roc_auc_score(y[i], r[i]) - roc_auc_score(y[i], c[i]) for i in idx if 0 < y[i].sum() < len(i)])
        p1 = float((d_auc <= 0).mean())
        n20 = int(round(0.2 * len(ids)))

        def gain(i):
            sel = np.zeros(len(i), bool); sel[np.argsort(-r[i], kind="stable")[: int(round(0.2 * len(i)))]] = True
            return np.where(sel, gok[i], qok[i]).mean() - (0.8 * qok[i].mean() + 0.2 * gok[i].mean())
        g = np.array([gain(i) for i in idx]); p2 = float((g <= 0).mean())
        results[label] = {"p": {"V1": p1, "V2": p2}}
        holm = stats.holm({"V1": p1, "V2": p2})
        L += [f"## Phân tích {label}: {len(ids)} câu; Qwen {qok.mean():.3f}; Gemini {gok.mean():.3f}", "",
              "| Giả thuyết | Ước lượng [KTC 95%] | p một phía | p Holm | Kết luận |", "|---|---|---|---|---|",
              f"| V1: AUROC Dò-trước ({roc_auc_score(y, r):.3f}) > đối chứng môn + độ dài ({roc_auc_score(y, c):.3f}) | "
              f"{roc_auc_score(y, r) - roc_auc_score(y, c):+.3f} [{np.percentile(d_auc, 2.5):+.3f}; {np.percentile(d_auc, 97.5):+.3f}] | {p1:.4f} | "
              f"{holm['V1']['p_holm']:.4f} | {'ĐẠT' if holm['V1']['p_holm'] < 0.05 else 'KHÔNG ĐẠT'} |",
              f"| V2: chuyển sớm 20% hơn ngẫu nhiên | {gain(np.arange(len(ids))):+.3f} [{np.percentile(g, 2.5):+.3f}; {np.percentile(g, 97.5):+.3f}] | {p2:.4f} | "
              f"{holm['V2']['p_holm']:.4f} | {'ĐẠT' if holm['V2']['p_holm'] < 0.05 and np.percentile(g, 2.5) > 0 else 'KHÔNG ĐẠT'} |", "",
              "| Thước đo | Dò-trước | Đối chứng môn + độ dài |", "|---|---|---|",
              f"| AUROC | {roc_auc_score(y, r):.3f} | {roc_auc_score(y, c):.3f} |",
              f"| AURC (lý tưởng {fe.aurc_opt(y):.3f}) | {fe.aurc(y, r):.3f} | {fe.aurc(y, c):.3f} |",
              f"| ECE | {fe.ece(y, r):.3f} | {fe.ece(y, c):.3f} |",
              f"| APGR | {fe.pgr_curve(r, qok, gok).mean():.3f} | {fe.pgr_curve(c, qok, gok).mean():.3f} |",
              f"| CPT(80%) | {fe.cpt(r, qok, gok, 0.8):.2f} | {fe.cpt(c, qok, gok, 0.8):.2f} |", "",
              "| Chuyển sớm | Độ chính xác | Ngẫu nhiên | Token suy nghĩ của Qwen tránh được |", "|---|---|---|---|"]
        for k in (0.1, 0.2, 0.3):
            n = int(round(k * len(ids))); sel = np.zeros(len(ids), bool); sel[np.argsort(-r, kind="stable")[:n]] = True
            L.append(f"| {int(k * 100)}% | {np.where(sel, gok, qok).mean():.3f} | {(1 - k) * qok.mean() + k * gok.mean():.3f} | {toks[sel].sum() / toks.sum():.1%} |")
        L += ["", "| Môn | Số câu | Tỉ lệ Qwen sai | AUROC Dò-trước |", "|---|---|---|---|"]
        for subj, n in Counter(base[s]["subject"] for s in ids).most_common():
            m = np.array([base[s]["subject"] == subj for s in ids])
            a = roc_auc_score(y[m], r[m]) if 0 < y[m].sum() < m.sum() else float("nan")
            L.append(f"| {subj} | {n} | {y[m].mean():.3f} | {a:.3f} |")
        L.append("")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
