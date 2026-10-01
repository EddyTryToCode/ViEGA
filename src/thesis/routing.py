"""Offline simulation of ViEGA routing policies over logged outcomes (no model calls).

Setting: the base model answers first (C0, always paid). A policy observes only test-time
features of that first attempt and chooses ``keep`` (accept C0) or one intervention ``a``.
Accuracy uses the logged correctness of the chosen answer; cost = cost(C0) + cost(a).

Inputs are long-format rows: sample_id, action, correct (bool), cost (float), plus a per-item
feature table. ``action == 'keep'`` must be present for every item (the C0 outcome, cost 0 extra).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def pivot_outcomes(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    correct = rows.pivot(index="sample_id", columns="action", values="correct").astype(float)
    cost = rows.pivot(index="sample_id", columns="action", values="cost").astype(float)
    if "keep" not in correct.columns:
        raise ValueError("Outcome table needs a 'keep' action")
    return correct, cost


def evaluate(choice: pd.Series, correct: pd.DataFrame, cost: pd.DataFrame, weights: Optional[pd.Series] = None) -> Dict[str, float]:
    """Accuracy/cost of a per-item action choice. Missing outcomes count as 'keep'."""
    idx = choice.index
    acc = np.array([correct.at[i, a] if not np.isnan(correct.at[i, a]) else correct.at[i, "keep"] for i, a in choice.items()])
    cst = np.array([cost.at[i, a] if not np.isnan(cost.at[i, a]) else 0.0 for i, a in choice.items()])
    keep_acc = correct.loc[idx, "keep"].to_numpy()
    w = np.ones(len(idx)) if weights is None else weights.loc[idx].to_numpy(float)
    return {
        "accuracy": float(np.average(acc, weights=w)),
        "mean_extra_cost": float(np.average(cst, weights=w)),
        "recovered": float(np.sum((acc == 1) & (keep_acc == 0))),
        "harmed": float(np.sum((acc == 0) & (keep_acc == 1))),
        "escalation_rate": float(np.average((choice != "keep").to_numpy(float), weights=w)),
    }


def uniform_policy(correct: pd.DataFrame, action: str) -> pd.Series:
    return pd.Series(action, index=correct.index)


def oracle_policy(correct: pd.DataFrame, cost: pd.DataFrame) -> pd.Series:
    """Cheapest action that is correct; 'keep' if none is (upper bound)."""
    out = {}
    for i in correct.index:
        ok = [a for a in correct.columns if correct.at[i, a] == 1]
        out[i] = "keep" if "keep" in ok or not ok else min(ok, key=lambda a: cost.at[i, a])
    return pd.Series(out)


def rule_policy(features: pd.DataFrame, rule: Callable[[pd.Series], str]) -> pd.Series:
    """ViEGA-V0: hand-written rule over test-time features (fit on training folds only)."""
    return features.apply(rule, axis=1)


@dataclass
class LearnedRouter:
    """ViEGA-V1: one shallow classifier per action estimating P(correct | features).

    Choice = argmax_a  P(correct_a) - lam * extra_cost_a, with 'keep' scored by P(correct_keep).
    Varying ``lam`` traces a cost-accuracy Pareto curve.
    """

    max_depth: int = 3
    min_samples_leaf: int = 10

    def fit(self, X: pd.DataFrame, correct: pd.DataFrame, cost: pd.DataFrame) -> "LearnedRouter":
        from sklearn.tree import DecisionTreeClassifier

        self.actions_ = list(correct.columns)
        self.models_, self.mean_cost_ = {}, {}
        for a in self.actions_:
            mask = ~correct[a].isna()
            y = correct.loc[mask, a].astype(int)
            if y.nunique() < 2:
                self.models_[a] = float(y.mean()) if len(y) else 0.0
            else:
                clf = DecisionTreeClassifier(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf, random_state=3407)
                self.models_[a] = clf.fit(X.loc[mask], y)
            self.mean_cost_[a] = 0.0 if a == "keep" else float(cost.loc[mask, a].mean())
        return self

    def proba(self, X: pd.DataFrame) -> pd.DataFrame:
        cols = {}
        for a, m in self.models_.items():
            cols[a] = np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, list(m.classes_).index(1)]
        return pd.DataFrame(cols, index=X.index)

    def choose(self, X: pd.DataFrame, lam: float) -> pd.Series:
        scores = self.proba(X) - lam * pd.Series(self.mean_cost_)
        return scores.idxmax(axis=1)


def cross_validated_curve(
    X: pd.DataFrame, correct: pd.DataFrame, cost: pd.DataFrame, lams: Sequence[float], n_splits: int = 5, seed: int = 3407,
    weights: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Out-of-fold choices for each lambda (items are the CV groups), then evaluate on all items."""
    from sklearn.model_selection import KFold

    idx = X.index.to_numpy()
    choices = {lam: pd.Series(index=X.index, dtype=object) for lam in lams}
    for tr, te in KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(idx):
        router = LearnedRouter().fit(X.iloc[tr], correct.loc[idx[tr]], cost.loc[idx[tr]])
        for lam in lams:
            choices[lam].loc[idx[te]] = router.choose(X.iloc[te], lam)
    rows = [{"lambda": lam, **evaluate(choices[lam], correct, cost, weights)} for lam in lams]
    return pd.DataFrame(rows)


def pareto_front(points: pd.DataFrame, x: str = "mean_extra_cost", y: str = "accuracy") -> pd.DataFrame:
    pts = points.sort_values([x, y], ascending=[True, False])
    front, best = [], -np.inf
    for _, r in pts.iterrows():
        if r[y] > best:
            front.append(r)
            best = r[y]
    return pd.DataFrame(front)
