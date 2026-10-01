"""How much do VMMU ground-truth errors bias the reported numbers? (offline, no model calls)

Evidence: the v1 gold sheet (168 audited baseline failures). Questionable-GT cases concentrate where
Qwen AND Gemini are both wrong. We estimate the number of questionable items per stratum
(both-wrong vs Gemini-correct) with exact CIs, propagate to accuracy, and export an audit queue of
all unaudited both-wrong items for human GT verification.

Outputs: results/thesis/tables/benchmark_audit/{estimates.json, by_domain.csv, audit_queue.csv}
Run: python scripts/benchmark_error_sensitivity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths, stats  # noqa: E402

OUT = paths.TABLES_DIR / "benchmark_audit"


def norm(s) -> str:
    return "" if s is None else "".join(sorted(c for c in str(s).upper() if c.isalnum()))


def load(p: Path) -> pd.DataFrame:
    d = pd.DataFrame(data.load_jsonl(p)).set_index("sample_id")
    d["ok"] = d.apply(data.is_correct, axis=1).astype(bool)
    d["ans"] = d.parsed_answer.map(norm)
    return d


def main() -> None:
    th = load(paths.BASELINE_THINKING_PREDICTIONS)
    gm = load(paths.GEMINI_FLASH_PREDICTIONS).loc[th.index]
    ins = load(paths.BASELINE_INSTRUCT_PREDICTIONS).loc[th.index]
    n_total = len(th)

    stratum = pd.Series("qwen_correct", index=th.index)
    stratum[(~th.ok) & gm.ok] = "qwen_wrong_gemini_correct"
    stratum[(~th.ok) & (~gm.ok)] = "both_wrong"
    same_wrong = (stratum == "both_wrong") & (th.ans == gm.ans) & (th.ans != "")

    gold = pd.read_csv(paths.GOLD_ANNOTATIONS, encoding="utf-8-sig")
    gold = gold[gold.case_type == "FAILURE"].set_index("sample_id")
    gold["questionable"] = gold.item_issue.eq("questionable_ground_truth") | gold.H2_primary_failure.eq("CORRECT_CONTROL")
    gold["model_right"] = gold.H2_primary_failure.eq("CORRECT_CONTROL")  # annotator judged Qwen's answer correct
    gold["stratum"] = stratum.loc[gold.index]

    # Per-stratum rates from the audited sample (exact CIs); Qwen-correct items were not GT-audited -> assumed 0 (lower bound).
    est, total_mid, total_lo, total_hi, right_mid = {}, 0.0, 0.0, 0.0, 0.0
    for s in ("both_wrong", "qwen_wrong_gemini_correct"):
        sub = gold[gold.stratum == s]
        k, n, N = int(sub.questionable.sum()), len(sub), int((stratum == s).sum())
        lo, hi = stats.clopper_pearson(k, n)
        p_right = sub.model_right.sum() / max(1, k)
        est[s] = {"audited": n, "questionable": k, "rate": round(k / n, 4), "ci": [round(lo, 4), round(hi, 4)], "population": N,
                  "est_items": round(N * k / n, 1), "est_items_ci": [round(N * lo, 1), round(N * hi, 1)]}
        total_mid += N * k / n
        total_lo += N * lo
        total_hi += N * hi
        right_mid += N * k / n * p_right
    q_correct, g_correct = int(th.ok.sum()), int(gm.ok.sum())

    def excl(correct: int, q: float) -> float:
        return correct / (n_total - q)

    summary = {
        "strata": est,
        "screen_both_wrong_recall_on_gold": round(float(gold[gold.questionable].stratum.eq("both_wrong").mean()), 3),
        "screen_same_wrong_answer_items": int(same_wrong.sum()),
        "estimated_questionable_items": {"point": round(total_mid, 1), "ci": [round(total_lo, 1), round(total_hi, 1)],
                                         "share_of_benchmark": round(total_mid / n_total, 4)},
        "qwen_thinking_accuracy": {
            "reported": round(q_correct / n_total, 4),
            "excluding_questionable": round(excl(q_correct, total_mid), 4),
            "excluding_questionable_ci": [round(excl(q_correct, total_lo), 4), round(excl(q_correct, total_hi), 4)],
            "if_questionable_rescored": round((q_correct + right_mid) / n_total, 4),
        },
        "gemini_flash_accuracy": {"reported": round(g_correct / n_total, 4), "excluding_questionable": round(excl(g_correct, total_mid), 4)},
        "assumptions": [
            "Rates come from the v1 gold audit (single annotator, stratified by domain, 24 failures/domain).",
            "Qwen-correct items were not GT-audited; their error rate is set to 0, so totals are lower bounds.",
            "'if_questionable_rescored' counts Qwen as correct where the annotator judged its answer right (CORRECT_CONTROL).",
        ],
    }

    by_dom = []
    for d, sub in th.groupby("subject"):
        bw = int((stratum.loc[sub.index] == "both_wrong").sum())
        by_dom.append({"domain": d, "n": len(sub), "qwen_acc": round(sub.ok.mean(), 4), "both_wrong": bw,
                       "same_wrong_answer": int(same_wrong.loc[sub.index].sum()),
                       "audited_failures": int((gold.domain == d).sum()), "audited_questionable": int(gold[gold.domain == d].questionable.sum())})

    queue = th[(stratum == "both_wrong") & ~th.index.isin(gold.index)]
    audit = pd.DataFrame({
        "sample_id": queue.index, "domain": queue.subject, "ground_truth": queue.ground_truth,
        "qwen_answer": queue.parsed_answer, "gemini_answer": gm.loc[queue.index, "parsed_answer"],
        "instruct_answer": ins.loc[queue.index, "parsed_answer"], "qwen_eq_gemini": same_wrong.loc[queue.index].values,
        "gt_verdict": "", "correct_answer_if_gt_wrong": "", "notes": "",
    }).sort_values(["qwen_eq_gemini", "domain"], ascending=[False, True])

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "estimates.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(by_dom).to_csv(OUT / "by_domain.csv", index=False)
    audit.to_csv(OUT / "audit_queue.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(pd.DataFrame(by_dom).to_string(index=False))
    print(f"\naudit queue: {len(audit)} unaudited both-wrong items ({int(audit.qwen_eq_gemini.sum())} with identical Qwen/Gemini answers)")


if __name__ == "__main__":
    main()
