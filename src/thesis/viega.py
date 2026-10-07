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


# ---------------------------------------------------------------------------
# V2: experience memory + online router, no ground truth (docs/viega_policy_v2.md)
# ---------------------------------------------------------------------------
def _norm(ans) -> str:
    return "" if ans in (None, "") else str(ans).replace(" ", "").replace(",", "").upper()


class ExperienceMemory:
    """Append-only JSONL of everything the agent learned: one line per item on which the strong model was consulted
    (escalation or exploration). The label is GT-free: did A0 disagree with the strong model?"""

    def __init__(self, path: Path | None = None):
        self.path, self.X, self.y = path, [], []
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")

    def add(self, sample_id: str, x: np.ndarray, decision: str, a0_answer, strong_answer, router_version: int) -> None:
        disagree = _norm(a0_answer) != _norm(strong_answer)
        self.X.append(np.asarray(x, dtype=float))
        self.y.append(disagree)
        if self.path is not None:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"sample_id": sample_id, "signals": dict(zip(FEATURES, map(float, x))), "decision": decision,
                                    "a0_answer": a0_answer, "strong_answer": strong_answer, "a0_disagrees": bool(disagree),
                                    "router_version": router_version}, ensure_ascii=False) + "\n")


class OnlineRouter:
    """Prequential agent: decide on item t with the router learned from items < t, then store its experience.

    Cold start = V0 rule (escalate iff thinking budget exhausted). Every `refit_every` items, a logistic model is refit on
    memory; the escalation threshold is the (1-budget) quantile of the last `window` risk scores. With probability
    `explore`, a non-escalated item is still sent to the strong model (only to learn — its answer is NOT used)."""

    def __init__(self, budget: float = 0.25, explore: float = 0.05, refit_every: int = 100, window: int = 500,
                 seed: int = 0, memory: ExperienceMemory | None = None):
        self.budget, self.explore, self.refit_every, self.window = budget, explore, refit_every, window
        self.rng = np.random.default_rng(seed)
        self.memory = memory or ExperienceMemory()
        self.model, self.version, self.t, self.recent, self.history = None, 0, 0, [], []

    def risk(self, x: np.ndarray) -> float:
        if self.model is None:
            return float(x[FEATURES.index("exhausted")]) + 0.01 * float(x[0])
        return float(self.model.predict_proba(x[None])[0, 1])

    def step(self, sample_id: str, x: np.ndarray, a0_answer, strong_answer_fn) -> Dict:
        r = self.risk(x)
        self.recent = (self.recent + [r])[-self.window:]
        if self.model is None:
            escalate = bool(x[FEATURES.index("exhausted")])
        else:
            escalate = r >= float(np.quantile(self.recent, 1 - self.budget))
        explore = (not escalate) and self.rng.random() < self.explore
        strong = strong_answer_fn() if (escalate or explore) else None
        if strong is not None:
            self.memory.add(sample_id, x, "escalate" if escalate else "explore", a0_answer, strong, self.version)
        self.t += 1
        if self.t % self.refit_every == 0 and len(set(self.memory.y)) == 2:
            self.model = LogisticRegression(max_iter=3000).fit(np.array(self.memory.X), np.array(self.memory.y))
            self.version += 1
            self.history.append({"version": self.version, "after_items": self.t, "memory_size": len(self.memory.y),
                                 "coef": self.model.coef_[0].tolist(), "intercept": float(self.model.intercept_[0])})
        return {"risk": r, "escalate": escalate, "explore": explore, "consulted": strong is not None}

    def frozen(self) -> Dict:
        """Current router as a V1-style dict (for applying it, frozen, to another set)."""
        return {"features": FEATURES, "coef": self.model.coef_[0].tolist(), "intercept": float(self.model.intercept_[0])}


# ---------------------------------------------------------------------------
# Guarantee mode: risk-controlled selective answering (Geifman & El-Yaniv 2017, SGR; cf. Conformal Cascade 2026)
# ---------------------------------------------------------------------------
def calibrate_guarantee(risk_cal: np.ndarray, wrong_cal: np.ndarray, max_error: float, delta: float = 0.05) -> Dict:
    """Largest set of KEPT items (lowest risk first) whose error rate is <= max_error with probability >= 1 - delta.

    Selection with Guaranteed Risk: binary search over thresholds, each tested with a one-sided Clopper-Pearson upper
    bound at level delta / ceil(log2 n) (union bound over the search steps). Items above the threshold are escalated.
    Valid when calibration and test items are exchangeable (e.g. VMMU minus T vs T)."""
    from scipy.stats import beta
    order = np.argsort(risk_cal, kind="stable")
    r, w = risk_cal[order], wrong_cal[order].astype(int)
    n = len(r)
    steps = int(np.ceil(np.log2(n)))
    d = delta / steps
    lo, hi, best = 1, n, 0
    for _ in range(steps):
        mid = (lo + hi) // 2
        k = int(w[:mid].sum())
        ub = 1.0 if k == mid else float(beta.ppf(1 - d, k + 1, mid - k))
        if ub <= max_error:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
        if lo > hi:
            break
    tau = float(r[best - 1]) if best > 0 else -np.inf
    return {"max_error": max_error, "delta": delta, "tau_keep": tau, "cal_coverage": best / n, "n_cal": n}


def keep_mask(guarantee: Dict, risk_scores: np.ndarray) -> np.ndarray:
    """True = ViEGA keeps its own answer; False = escalate."""
    return risk_scores <= guarantee["tau_keep"]
