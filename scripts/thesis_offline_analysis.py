"""Day-0 analyses from existing artifacts only (no model calls).

Writes CSV/JSON tables to results/thesis/tables/offline/ and prints a short report.
Run: python scripts/thesis_offline_analysis.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths, stats  # noqa: E402

OUT = paths.TABLES_DIR / "offline"


def frame(path: Path) -> pd.DataFrame:
    df = pd.DataFrame(data.load_jsonl(path))
    df["sample_id"] = df["sample_id"].fillna(df.get("id"))
    df["correct"] = df.apply(data.is_correct, axis=1)
    for c in ("prompt_tokens", "completion_tokens", "latency_ms"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.set_index("sample_id")


def rate_row(name: str, flags) -> dict:
    s = stats.summarize_rate(list(flags))
    return {"group": name, "k": s["k"], "n": s["n"], "rate": round(s["rate"], 4), "ci_low": round(s["ci_low"], 4), "ci_high": round(s["ci_high"], 4)}


def save(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8")


def main() -> None:
    report = {}
    th = frame(paths.BASELINE_THINKING_PREDICTIONS)
    ins = frame(paths.BASELINE_INSTRUCT_PREDICTIONS).loc[th.index]
    gem = frame(paths.GEMINI_FLASH_PREDICTIONS).loc[th.index]

    # 1. Accuracy + failure rate per domain with exact CIs (population denominators)
    rows = [rate_row("ALL", th.correct)] + [rate_row(s, g.correct) for s, g in th.groupby("subject")]
    acc = pd.DataFrame(rows)
    acc["failure_rate"] = (1 - acc["rate"]).round(4)
    save(acc, "01_thinking_accuracy_by_domain")
    report["thinking_accuracy"] = rows[0]

    # 2. Thinking vs Instruct (paired, same items) and vs Gemini
    pair_rows = []
    for name, other in (("instruct_rescored", ins), ("gemini_3.8_flash", gem)):
        for subj, g in [("ALL", th)] + list(th.groupby("subject")):
            m = stats.mcnemar_exact(other.loc[g.index, "correct"], g.correct)
            pair_rows.append({"comparison": f"thinking_vs_{name}", "subject": subj, "n": len(g), "acc_other": round(other.loc[g.index, "correct"].mean(), 4),
                              "acc_thinking": round(g.correct.mean(), 4), "thinking_only_correct": m["b01"], "other_only_correct": m["b10"], "p_mcnemar": m["p_value"]})
    save(pd.DataFrame(pair_rows), "02_paired_model_comparisons")

    # 3. Backend sensitivity: the 62 recovered items were answered via OpenRouter
    rec = pd.DataFrame(data.load_jsonl(paths.BASE_DIR / "results" / "recovery_qwen_intermediate.jsonl")).set_index("sample_id")
    rec_ids = rec.index.intersection(th.index)
    local = th.drop(index=rec_ids)
    backend = pd.DataFrame([
        {"subset": "local llama.cpp (2486)", "n": len(local), "accuracy": round(local.correct.mean(), 4), "median_prompt_tokens": float(local.prompt_tokens.median()),
         "median_completion_tokens": float(local.completion_tokens.median())},
        {"subset": "OpenRouter recovery (62)", "n": len(rec_ids), "accuracy": round(th.loc[rec_ids].correct.mean(), 4),
         "median_prompt_tokens": float(pd.to_numeric(rec.prompt_tokens).median()), "median_completion_tokens": float(pd.to_numeric(rec.completion_tokens).median())},
    ])
    save(backend, "03_backend_sensitivity")
    report["backend"] = backend.to_dict("records")

    # 4. Reasoning length vs correctness (candidate test-time trigger for ViEGA)
    th["log_completion"] = np.log1p(th.completion_tokens)
    th["near_budget"] = th.completion_tokens >= 12000
    length_rows = []
    for subj, g in [("ALL", th)] + list(th.groupby("subject")):
        length_rows.append({"subject": subj, "median_tokens_correct": float(g[g.correct].completion_tokens.median()),
                            "median_tokens_wrong": float(g[~g.correct].completion_tokens.median()),
                            "acc_near_budget": round(g[g.near_budget].correct.mean(), 4) if g.near_budget.any() else None, "n_near_budget": int(g.near_budget.sum())})
    save(pd.DataFrame(length_rows), "04_reasoning_length_vs_correctness")

    # 5. Failure detector from test-time features only (feasibility of 'when to intervene')
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    X = pd.get_dummies(th[["subject"]]).astype(float)
    X["log_completion"] = th.log_completion
    X["log_prompt"] = np.log1p(th.prompt_tokens)
    X["near_budget"] = th.near_budget.astype(float)
    y = (~th.correct).astype(int)
    cv = StratifiedKFold(5, shuffle=True, random_state=3407)
    detector = {}
    for name, cols in (("subject_only", [c for c in X if c.startswith("subject_")]), ("subject+length", list(X.columns))):
        p = cross_val_predict(LogisticRegression(max_iter=2000), X[cols], y, cv=cv, method="predict_proba")[:, 1]
        auc = roc_auc_score(y, p)
        boot = stats.cluster_bootstrap(np.arange(len(y)), lambda idx: roc_auc_score(y.iloc[idx], p[idx]), n_boot=1000)
        # fraction of failures caught if we escalate the top-k% riskiest items
        order = np.argsort(-p)
        caught = {f"recall_at_{q}pct": round(float(y.iloc[order[: int(len(y) * q / 100)]].sum() / y.sum()), 4) for q in (20, 33, 50)}
        detector[name] = {"auroc": round(auc, 4), "ci_low": round(boot["ci_low"], 4), "ci_high": round(boot["ci_high"], 4), **caught}
    report["failure_detector"] = detector
    save(pd.DataFrame([{"features": k, **v} for k, v in detector.items()]), "05_failure_detector_cv")

    # 6. Answer-position bias (predicted vs ground-truth label distribution)
    pos = pd.DataFrame({"ground_truth": Counter(th.ground_truth.astype(str)), "thinking_pred": Counter(th.parsed_answer.astype(str))}).fillna(0).astype(int)
    pos.index.name = "label"
    save(pos.reset_index(), "06_label_distribution")

    # 7. P2 pilot: CI, domain table, consistency with strict parser
    p2 = pd.DataFrame(data.load_jsonl(paths.P2_PILOT_RESULTS))
    p2_rows = [rate_row("ALL", p2.p2_recovered)] + [rate_row(d, g.p2_recovered) for d, g in p2.groupby("domain")]
    save(pd.DataFrame(p2_rows), "07_p2_pilot_recovery")
    report["p2_pilot"] = p2_rows[0]

    # 8. Gold annotation summary with denominators
    gold = pd.read_csv(paths.GOLD_ANNOTATIONS, encoding="utf-8-sig")
    fail = gold[gold.case_type == "FAILURE"]
    real = fail[fail.H2_primary_failure != "CORRECT_CONTROL"]
    gold_rows = [
        rate_row("questionable_GT / all 224", gold.item_issue == "questionable_ground_truth"),
        rate_row("benchmark-questionable / 168 failures", fail.H2_primary_failure == "CORRECT_CONTROL"),
        rate_row("UNCERTAIN / 148 real failures", real.H2_primary_failure == "UNCERTAIN"),
        rate_row("E5 / 148 real failures", real.H2_primary_failure == "E5"),
    ] + [rate_row(f"benchmark-questionable / {d} failures", g.H2_primary_failure == "CORRECT_CONTROL") for d, g in fail.groupby("domain")]
    save(pd.DataFrame(gold_rows), "08_gold_annotation_summary")

    # 9. Failure composition vs failure rate by visual type (failures only are tagged -> composition only)
    fu = pd.DataFrame(data.load_jsonl(paths.FAILURE_UNIVERSE))
    comp = fu.groupby(["domain", "visual_type"]).size().rename("failures").reset_index()
    save(comp, "09_failure_composition_domain_visual")

    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, default=float))
    for f in sorted(OUT.glob("*.csv")):
        print(f"\n== {f.name}\n{pd.read_csv(f).to_string(index=False, max_rows=20)}")


if __name__ == "__main__":
    main()
