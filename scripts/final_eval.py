"""Final evaluation of the risk signals with standard metrics (exploratory re-analysis of already-scored test sets).

Test sets: VMMU Kiểm tra (T, 200 Vietnamese items, never in any training set) and the 1,329 held-out MMMU-Pro items.
Signals: thinking length, frozen p_after (llama.cpp, lp_*.json), DeepConf lowest group, Dò-trước, Dò-sau
(exported probes, results/thesis/viega/probe_export). Label: Qwen answer wrong.

Metrics
- error detection: AUROC, AUPRC (positive = wrong), FPR at 95% TPR;
- selective prediction (Geifman & El-Yaniv 2017): AURC (risk-coverage area, lower is better), E-AURC = AURC - optimal
  AURC, selective accuracy at 80% coverage;
- probability quality (probability-valued signals only): Brier, NLL, ECE (15 equal-width bins), adaptive ECE (15 equal-mass bins);
- routing Qwen -> Gemini (RouteLLM, Ong et al., ICLR 2025): PGR = (acc - acc_weak) / (acc_strong - acc_weak);
  APGR = mean PGR over call rates 10%, 20%, ..., 100%; CPT(x%) = smallest call rate reaching PGR >= x%.
95% CIs: bootstrap over items (1.000 resamples).
Improvements tested: (a) two-stage cascade (Dò-trước before thinking, Dò-sau after) at the same Gemini budget;
(b) recalibrating the probe on the Vietnamese set with 2-fold cross-fitted Platt scaling.

Run: python scripts/final_eval.py -> results/thesis/tables/viega/final_eval.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_probe as ap  # noqa: E402
from src.thesis import data, paths  # noqa: E402
from src.thesis.probe_api import RiskProbe  # noqa: E402

OUT = paths.TABLES_DIR / "viega" / "final_eval.md"
RNG = np.random.default_rng(3407)
NB = 1000
RATES = np.round(np.arange(0.1, 1.01, 0.1), 2)


# ---------------- metrics ----------------
def fpr95(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    return float(fpr[np.searchsorted(tpr, 0.95)])


def aurc(y, s):
    """y = 1 if wrong; keep items with lowest risk first; mean selective risk over all coverages."""
    order = np.argsort(s, kind="stable")
    err = np.cumsum(y[order]) / np.arange(1, len(y) + 1)
    return float(err.mean())


def aurc_opt(y):
    return aurc(y, y.astype(float))


def sel_acc(y, s, cov=0.8):
    n = int(round(cov * len(y)))
    return float(1 - y[np.argsort(s, kind="stable")[:n]].mean())


def ece(y, p, bins=15, adaptive=False):
    if adaptive:
        edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    else:
        edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(bins) if (idx == b).any()))


def nll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def route_acc(s, qok, gok, rate):
    n = int(round(rate * len(s)))
    sel = np.zeros(len(s), bool)
    sel[np.argsort(-s, kind="stable")[:n]] = True
    return float(np.where(sel, gok, qok).mean())


def pgr_curve(s, qok, gok):
    w, st = qok.mean(), gok.mean()
    return np.array([(route_acc(s, qok, gok, r) - w) / (st - w) for r in RATES])


def cpt(s, qok, gok, x):
    fine = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    w, st = qok.mean(), gok.mean()
    for r in fine:
        if (route_acc(s, qok, gok, r) - w) / (st - w) >= x:
            return float(r)
    return 1.0


def boot(fn, *arrays):
    n = len(arrays[0])
    vals = []
    for _ in range(NB):
        i = RNG.integers(0, n, n)
        try:
            vals.append(fn(*(a[i] for a in arrays)))
        except ValueError:
            continue
    return np.percentile(vals, [2.5, 97.5])


def fmt(v, ci=None, d=3):
    s = f"{v:.{d}f}".replace(".", ",")
    if ci is not None:
        s += f" [{ci[0]:.{d}f}; {ci[1]:.{d}f}]".replace(".", ",")
    return s


# ---------------- data ----------------
def load_set(name):
    sd = str(ap.PD / "states")
    if name == "VMMU":
        run, ids = "E3/thinking/C0", [r["sample_id"] for r in data.read_set("T")]
        lp = json.load(open(ap.V / "logprob_pilot" / "lp_T.json"))
        gem = {}
        for line in open(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl", encoding="utf-8"):
            r = json.loads(line)
            gem[r["sample_id"]] = bool(r["is_correct"])
    else:
        run, ids = "E4/thinking/C0", ap.ids_file("mmmu_heldout_ids.txt")
        lp = json.load(open(ap.V / "logprob_pilot" / "lp_heldout.json"))
        gem = {s: bool(r["is_correct"]) for s, r in ap.preds("E4/gemini_flash/C0").items()}
    pr = ap.preds(run)
    st = ap.load_states(sd, run, ids)
    items = [s for s in ids if s in st and s in lp and s in gem]
    layers = st[items[0]][2]["layers"]
    y = np.array([not pr[s]["is_correct"] for s in items]).astype(float)
    qok, gok = 1 - y, np.array([gem[s] for s in items]).astype(float)
    toks = np.array([float(pr[s].get("completion_tokens") or 0) for s in items])
    S, P = {}, set()
    S["Độ dài suy nghĩ"] = toks
    S["p_after (1 − xác suất đáp án)"] = np.array([1 - lp[s]["p_after"] for s in items]); P.add("p_after (1 − xác suất đáp án)")
    S["DeepConf nhóm thấp nhất"] = np.array([ap.deepconf(st[s][1])["conf_lowest"] for s in items])
    for name, label in (("do_truoc", "Dò-trước (trước khi nghĩ)"), ("do_sau", "Dò-sau")):
        pb = RiskProbe.load(name)
        X = np.stack([st[s][0][ap.POS.index(pb.position), layers.index(pb.layer)] for s in items])
        S[label] = pb.risk(X); P.add(label)
    return items, y, qok, gok, toks, S, P


def main() -> None:
    L = ["# Đánh giá cuối với các thước đo chuẩn (phân tích lại, thăm dò)", "",
         "Nhãn: Qwen trả lời sai. KTC 95% bootstrap 1.000 lần trên câu. Thước đo: AUROC, AUPRC (dương = sai), FPR@95%TPR; "
         "AURC, E-AURC, độ chính xác có chọn lọc ở độ phủ 80% (Geifman & El-Yaniv 2017); Brier, NLL, ECE, ECE thích nghi; "
         "PGR, APGR, CPT (RouteLLM, Ong và cs., ICLR 2025).", ""]
    for setname in ("VMMU", "MMMU-Pro"):
        items, y, qok, gok, toks, S, P = load_set(setname)
        L += [f"## {setname}: {len(items)} câu; Qwen {qok.mean():.3f}; Gemini {gok.mean():.3f}; tỉ lệ sai {y.mean():.3f}", "",
              "### Phát hiện câu sai và dự đoán có chọn lọc", "",
              "| Tín hiệu | AUROC ↑ | AUPRC ↑ | FPR@95%TPR ↓ | AURC ↓ | E-AURC ↓ | Đúng ở độ phủ 80% ↑ |", "|---|---|---|---|---|---|---|"]
        opt = aurc_opt(y)
        L.append(f"| *Ngẫu nhiên* | 0,500 | {fmt(y.mean())} | 0,950 | {fmt(y.mean())} | {fmt(y.mean() - opt)} | {fmt(1 - y.mean())} |")
        for k, s in S.items():
            L.append(f"| {k} | {fmt(roc_auc_score(y, s), boot(roc_auc_score, y, s))} | {fmt(average_precision_score(y, s))} | {fmt(fpr95(y, s))} | "
                     f"{fmt(aurc(y, s), boot(aurc, y, s))} | {fmt(aurc(y, s) - opt)} | {fmt(sel_acc(y, s))} |")
        L.append(f"| *Lý tưởng* | 1,000 | 1,000 | 0,000 | {fmt(opt)} | 0,000 | {fmt(min(1.0, (1 - y.mean()) / 0.8))} |")
        L += ["", "### Chất lượng xác suất (chỉ các tín hiệu là xác suất)", "",
              "| Tín hiệu | Brier ↓ | NLL ↓ | ECE ↓ | ECE thích nghi ↓ |", "|---|---|---|---|---|",
              f"| *Hằng số = tỉ lệ sai* | {fmt(np.mean((y.mean() - y) ** 2))} | {fmt(nll(y, np.full(len(y), y.mean())))} | 0,000 | 0,000 |"]
        for k in S:
            if k in P:
                p = S[k]
                L.append(f"| {k} | {fmt(np.mean((p - y) ** 2))} | {fmt(nll(y, p))} | {fmt(ece(y, p))} | {fmt(ece(y, p, adaptive=True))} |")
        L += ["", "### Định tuyến Qwen → Gemini (RouteLLM)", "",
              "| Tín hiệu | APGR ↑ [KTC 95%] | CPT(50%) ↓ | CPT(80%) ↓ | Đúng khi gọi Gemini 20% |", "|---|---|---|---|---|"]
        rnd_pgr = np.array([r for r in RATES])  # expected PGR of random routing equals the call rate
        L.append(f"| *Ngẫu nhiên (kỳ vọng)* | {fmt(rnd_pgr.mean())} | 0,50 | 0,80 | {fmt(qok.mean() * 0.8 + gok.mean() * 0.2)} |")
        orc = (1 - qok) * gok + 0.5 * (1 - qok)
        for k, s in list(S.items()) + [("*Lý tưởng (biết trước)*", orc)]:
            ap_ci = boot(lambda s_, q_, g_: pgr_curve(s_, q_, g_).mean(), s, qok, gok) if not k.startswith("*") else None
            L.append(f"| {k} | {fmt(pgr_curve(s, qok, gok).mean(), ap_ci)} | {fmt(cpt(s, qok, gok, 0.5), d=2)} | {fmt(cpt(s, qok, gok, 0.8), d=2)} | "
                     f"{fmt(route_acc(s, qok, gok, 0.2))} |")

        # (a) two-stage cascade at a fixed Gemini budget
        pre, end = S["Dò-trước (trước khi nghĩ)"], S["Dò-sau"]
        L += ["", "### Cải tiến (a): định tuyến hai tầng ở cùng ngân sách gọi Gemini", "",
              "| Ngân sách | Tầng 1 (Dò-trước) | Tầng 2 (Dò-sau) | Độ chính xác | Token suy nghĩ bớt được |", "|---|---|---|---|---|"]
        for B in (0.2, 0.3):
            for a in (0.0, B / 2, B):
                n1 = int(round(a * len(y))); n2 = int(round(B * len(y))) - n1
                sel1 = np.zeros(len(y), bool); sel1[np.argsort(-pre, kind="stable")[:n1]] = True
                rest = np.where(~sel1)[0]
                sel2 = np.zeros(len(y), bool); sel2[rest[np.argsort(-end[rest], kind="stable")[:n2]]] = True
                acc = np.where(sel1 | sel2, gok, qok).mean()
                L.append(f"| {int(B * 100)}% | {a:.0%} | {B - a:.0%} | {fmt(acc)} | {toks[sel1].sum() / toks.sum():.1%} |")

        # (b) in-domain recalibration (2-fold cross-fitted Platt) of Dò-sau
        if setname == "VMMU":
            perm = RNG.permutation(len(y)); halves = [perm[: len(y) // 2], perm[len(y) // 2:]]
            pc = np.zeros(len(y))
            for i in (0, 1):
                fit, ev = halves[i], halves[1 - i]
                z = np.log(np.clip(end, 1e-6, 1 - 1e-6) / np.clip(1 - end, 1e-6, 1))
                m = LogisticRegression(C=1e6).fit(z[fit].reshape(-1, 1), y[fit])
                pc[ev] = m.predict_proba(z[ev].reshape(-1, 1))[:, 1]
            L += ["", "### Cải tiến (b): hiệu chỉnh lại Dò-sau bằng 100 câu tiếng Việt có nhãn (Platt, chéo 2 nửa)", "",
                  "| | ECE ↓ | ECE thích nghi ↓ | Brier ↓ | AUROC |", "|---|---|---|---|---|",
                  f"| Trước | {fmt(ece(y, end))} | {fmt(ece(y, end, adaptive=True))} | {fmt(np.mean((end - y) ** 2))} | {fmt(roc_auc_score(y, end))} |",
                  f"| Sau | {fmt(ece(y, pc))} | {fmt(ece(y, pc, adaptive=True))} | {fmt(np.mean((pc - y) ** 2))} | {fmt(roc_auc_score(y, pc))} |"]
        L.append("")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
