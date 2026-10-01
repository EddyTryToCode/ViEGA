"""Statistics used in the pre-registered analysis plan."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sps


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact binomial CI."""
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else sps.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else sps.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return (float(lo), float(hi))


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> Dict[str, float]:
    """Paired exact McNemar test for two correctness vectors over the same items.

    b01 = a wrong & b right, b10 = a right & b wrong; p from two-sided binomial on discordant pairs.
    """
    a_arr, b_arr = np.asarray(a, bool), np.asarray(b, bool)
    if a_arr.shape != b_arr.shape:
        raise ValueError("Paired vectors must have equal length")
    b01 = int(np.sum(~a_arr & b_arr))
    b10 = int(np.sum(a_arr & ~b_arr))
    n = b01 + b10
    p = 1.0 if n == 0 else float(sps.binomtest(b01, n, 0.5).pvalue)
    return {"b01": b01, "b10": b10, "diff": (b01 - b10) / len(a_arr) if len(a_arr) else float("nan"), "p_value": p}


def cluster_bootstrap(
    groups: Sequence, statistic: Callable[[np.ndarray], float], n_boot: int = 10000, seed: int = 3407, alpha: float = 0.05
) -> Dict[str, float]:
    """Bootstrap CI resampling whole clusters (items). ``statistic`` gets an index array into rows."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rows_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    point = statistic(np.arange(len(groups)))
    draws = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([rows_by_group[g] for g in pick])
        draws[i] = statistic(idx)
    lo, hi = np.nanpercentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimate": float(point), "ci_low": float(lo), "ci_high": float(hi)}


def cohen_kappa(r1: Sequence, r2: Sequence, weights: Optional[str] = None) -> float:
    from sklearn.metrics import cohen_kappa_score

    return float(cohen_kappa_score(list(r1), list(r2), weights=weights))


def kappa_bootstrap(r1: Sequence, r2: Sequence, n_boot: int = 5000, seed: int = 3407) -> Dict[str, float]:
    r1, r2 = np.asarray(r1, dtype=object), np.asarray(r2, dtype=object)

    def stat(idx: np.ndarray) -> float:
        if len(set(r1[idx]) | set(r2[idx])) < 2:
            return float("nan")
        return cohen_kappa(r1[idx], r2[idx])

    return cluster_bootstrap(np.arange(len(r1)), stat, n_boot=n_boot, seed=seed)


def holm(p_values: Dict[str, float], alpha: float = 0.05) -> Dict[str, Dict[str, float]]:
    from statsmodels.stats.multitest import multipletests

    keys = list(p_values)
    reject, p_adj, _, _ = multipletests([p_values[k] for k in keys], alpha=alpha, method="holm")
    return {k: {"p": p_values[k], "p_holm": float(pa), "reject": bool(r)} for k, pa, r in zip(keys, p_adj, reject)}


def cramers_v(table: np.ndarray) -> Dict[str, float]:
    table = np.asarray(table, float)
    table = table[table.sum(1) > 0][:, table.sum(0) > 0]
    chi2, p, dof, _ = sps.chi2_contingency(table)
    n = table.sum()
    k = min(table.shape) - 1
    return {"chi2": float(chi2), "p_value": float(p), "dof": int(dof), "cramers_v": float(np.sqrt(chi2 / (n * k))) if k > 0 else float("nan")}


def gee_logit(df, formula: str, group_col: str):
    """Logistic GEE with exchangeable within-item correlation (robustness check for the GLMM)."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    model = smf.gee(formula, groups=df[group_col], data=df, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable())
    return model.fit()


def glmm_logit(df, formula: str, group_col: str):
    """Bayesian binomial mixed model with a random intercept per item (variational fit)."""
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    model = BinomialBayesMixedGLM.from_formula(formula, {"item": f"0 + C({group_col})"}, df)
    return model.fit_vb()


def summarize_rate(flags: Sequence[bool]) -> Dict[str, float]:
    k, n = int(np.sum(flags)), len(flags)
    lo, hi = clopper_pearson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else float("nan"), "ci_low": lo, "ci_high": hi}
