"""ViEGA V1: budget-aware escalation router for Qwen3-VL-8B-Thinking (KEEP vs ESCALATE).

Design (docs/viega_policy_v1.md):
- A0 = the Thinking model's own answer, always computed.
- risk(x) = P(A0 wrong | test-time signals) from a logistic regression on signals that exist at inference time
  without GT: reasoning length (log tokens), thinking-budget exhaustion, prompt length (image size proxy),
  length of the final answer text, answer format (number vs letter, read from the instruction), subject.
  (Literature: cascade deferral on the small model's uncertainty — FrugalGPT, Gupta et al. 2024, Bouchard et al. 2026.)
- Given a budget b (fraction of items allowed to reach the strong model), escalate when risk >= tau_b, where tau_b is the
  (1-b) quantile of risk on the training items. b = share of exhausted items (~0.26) reproduces V0's operating point.
Self-interventions (I5/I7/I2) are not actions in V1: they were null at scale (results/thesis/tables/viega/summary.md).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.thesis.data import BUDGET_EXHAUSTED_TOKENS

SUBJECTS = ["Biology", "Chemistry", "DrivingTest", "Geography", "IQTest", "Math", "Physics"]
FEATURES = ["log_tokens", "exhausted", "log_prompt_tokens", "log_answer_chars", "numeric_options"] + [f"subj_{s}" for s in SUBJECTS]
BUDGETS = [0.10, 0.20, 0.30, 0.40, 0.50]


def signals(record: Dict, instruction: str, subject: str) -> List[float]:
    """Test-time signals of one A0 run (prediction record) — no ground truth involved."""
    tok = float(record.get("completion_tokens") or 0)
    return [math.log1p(tok), float(tok >= BUDGET_EXHAUSTED_TOKENS), math.log1p(float(record.get("prompt_tokens") or 0)),
            math.log1p(len(record.get("raw_output") or "")), float("số tương ứng" in instruction)] + \
           [float(subject == s) for s in SUBJECTS]


def fit(X: np.ndarray, wrong: np.ndarray) -> Dict:
    model = LogisticRegression(max_iter=3000).fit(X, wrong)
    risk = model.predict_proba(X)[:, 1]
    return {"features": FEATURES, "coef": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
            "thresholds": {f"{b:.2f}": float(np.quantile(risk, 1 - b)) for b in BUDGETS},
            "n_train": int(len(wrong)), "train_error_rate": float(wrong.mean())}


def risk(router: Dict, X: np.ndarray) -> np.ndarray:
    z = X @ np.asarray(router["coef"]) + router["intercept"]
    return 1.0 / (1.0 + np.exp(-z))


def escalate(router: Dict, X: np.ndarray, budget: float) -> np.ndarray:
    return risk(router, X) >= router["thresholds"][f"{budget:.2f}"]


def save(router: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(router, indent=2), encoding="utf-8")


def load(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))
