"""ViEGA self-assessment for ANY reasoning model (here: Gemini 3.8 Flash). Pre-registered 08/10 before MMMU-Pro results.

fit  : risk model on Gemini's own test-time signals (hidden thinking tokens = total - prompt - completion, output tokens,
       answer length, subject) over all VMMU items -> results/thesis/viega/router_gemini.json
test : apply FROZEN to the RANDOM MMMU-Pro items that have Gemini answers (pilot M ∪ calibration MC; not the risk-selected
       ones) -> AUROC + selective-answering accuracy at 60/70/80/90% coverage vs answering all.
       Subject one-hots are VMMU subjects, i.e. all zero on MMMU-Pro: only behavioural signals transfer.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths  # noqa: E402

OUT = paths.RESULTS_DIR / "viega/router_gemini.json"
SUBJ = ["Biology", "Chemistry", "DrivingTest", "Geography", "IQTest", "Math", "Physics"]


def feats(r, sid):
    f = lambda k: float(r.get(k) or 0)
    think = max(0.0, f("total_tokens") - f("prompt_tokens") - f("completion_tokens"))
    subj = sid.split("_")[0]
    return [np.log1p(think), np.log1p(f("completion_tokens")), np.log1p(len(r.get("raw_output") or ""))] + [float(subj == s) for s in SUBJ]


def fit():
    g = data.load_predictions(paths.GEMINI_FLASH_PREDICTIONS)
    bad = {r["sample_id"] for r in csv.DictReader(open(paths.RESULTS_DIR / "tables/benchmark_audit/human_verify_high_confidence.csv",
                                                       encoding="utf-8-sig")) if r["human_agrees"].strip().upper() == "Y"}
    ids = [i for i in g if i not in bad]
    m = LogisticRegression(max_iter=3000).fit(np.array([feats(g[i], i) for i in ids]), np.array([not data.is_correct(g[i]) for i in ids]))
    OUT.write_text(json.dumps({"coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]), "n_train": len(ids)}), encoding="utf-8")
    print("frozen ->", OUT)


def test():
    R = json.loads(OUT.read_text(encoding="utf-8"))
    g = data.load_predictions(paths.RUNS_DIR / "E4/gemini_flash/C0/predictions.jsonl")
    rand = {r["sample_id"] for r in data.read_set("M")} | {r["sample_id"] for r in data.read_set("MC")}
    ids = sorted(i for i in rand if i in g)
    X = np.array([feats(g[i], i) for i in ids]); wrong = np.array([not data.is_correct(g[i]) for i in ids])
    risk = 1 / (1 + np.exp(-(X @ np.array(R["coef"]) + R["intercept"])))
    o = np.argsort(risk, kind="stable")
    lines = [f"# ViEGA self-assessment on Gemini — frozen on VMMU, tested on random MMMU-Pro items (n={len(ids)})", "",
             f"- Gemini answering all: {1 - wrong.mean():.3f} · AUROC for 'Gemini wrong': **{roc_auc_score(wrong, risk):.3f}**", ""]
    for keep in (0.6, 0.7, 0.8, 0.9):
        k = int(keep * len(ids))
        lines.append(f"- keep {keep:.0%} lowest-risk → accuracy {1 - wrong[o[:k]].mean():.3f}")
    out = paths.RESULTS_DIR / "tables/viega/gemini_selfassess_mmmu.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    {"fit": fit, "test": test}[sys.argv[1]]()
