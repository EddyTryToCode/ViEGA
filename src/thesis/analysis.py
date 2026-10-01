"""Turn run logs into the pre-registered analyses (H1, H2, H2b, fidelity gate G1)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from src.thesis import attribution, data, paths, stats
from src.thesis.runner import run_dir

CONDITIONS = ["C1", "C2", "C3", "C4", "C5"]
INTERVENTIONS = ["I1", "I2", "I3", "I4", "I5", "I7"]


def _correct_map(path: Path) -> Dict[str, bool]:
    return {r["sample_id"]: bool(r["is_correct"]) for r in data.load_jsonl(path)} if path.exists() else {}


def condition_outcomes(ids: Iterable[str], model: str = "thinking", source: str = "human", exp: str = "E1",
                       c5_model: str = "text_reasoner_free") -> pd.DataFrame:
    """Wide table: sample_id x {C0 (baseline), C0p (re-run), C1..C5}; NaN where not run."""
    ids = list(ids)
    base = data.load_predictions(paths.BASELINE_THINKING_PREDICTIONS)
    cols = {
        "C0": {i: data.is_correct(base[i]) for i in ids},
        "C0p": _correct_map(run_dir(exp, model, "C0") / "predictions.jsonl"),
    }
    for c in ("C1", "C2", "C3", "C4"):
        cols[c] = _correct_map(run_dir(exp, model, c, source) / "predictions.jsonl")
    cols["C5"] = _correct_map(run_dir(exp, c5_model, "C5", source) / "predictions.jsonl")
    df = pd.DataFrame({k: pd.Series(v, dtype="object") for k, v in cols.items()}).reindex(ids)
    return df


def attribute_frame(outcomes: pd.DataFrame, exhausted: Optional[set] = None) -> pd.DataFrame:
    rows = []
    for sid, o in outcomes.iterrows():
        if o["C0"] is True:
            continue
        clean = {k: (None if pd.isna(v) else bool(v)) for k, v in o.items()}
        fam, flags = attribution.attribute(clean)
        if exhausted is not None and sid in exhausted:
            flags = flags + ["BUDGET_EXHAUSTED"]
        rows.append({"sample_id": sid, "family": fam, "flags": ";".join(flags)})
    return pd.DataFrame(rows).set_index("sample_id")


def h1_summary(families: pd.DataFrame, visual_type: Optional[pd.Series] = None) -> Dict[str, object]:
    stable = families[~families.family.isin(["UNSTABLE", "INCOMPLETE"])]
    shares = {f: stats.summarize_rate((stable.family == f).tolist()) for f in sorted(stable.family.unique())}
    out: Dict[str, object] = {"n_failures": len(families), "n_stable": len(stable), "shares": shares,
                              "unstable": stats.summarize_rate((families.family == "UNSTABLE").tolist())}
    if len(stable):
        top = max(shares, key=lambda f: shares[f]["rate"])
        out["largest_family"] = top
        out["h1_heterogeneity_supported_part1"] = shares[top]["ci_high"] < 0.70
    if visual_type is not None and len(stable):
        tab = pd.crosstab(stable.family, visual_type.reindex(stable.index).fillna("untagged"))
        out["family_x_visual"] = tab
        out["chi2"] = stats.cramers_v(tab.to_numpy())
    return out


def intervention_outcomes(ids: Iterable[str], model: str = "thinking", exp: str = "E2", i5_model: str = "text_reasoner_free") -> pd.DataFrame:
    """Long table: sample_id, intervention, correct (only interventions that were run)."""
    ids = set(ids)
    rows = []
    for name in INTERVENTIONS:
        m = i5_model if name == "I5" else model
        for sid, ok in _correct_map(run_dir(exp, m, name) / "predictions.jsonl").items():
            if sid in ids:
                rows.append({"sample_id": sid, "intervention": name, "correct": ok})
    return pd.DataFrame(rows)


def h2_contrast(families: pd.DataFrame, interv: pd.DataFrame, candidates: List[str] = ("I2", "I3", "I4", "I5"),
                secondary: bool = False, n_boot: int = 10000) -> Dict[str, object]:
    """Matched vs mismatched recovery on the same failures (cluster bootstrap over items)."""
    df = interv[interv.intervention.isin(candidates)].merge(families[["family"]], left_on="sample_id", right_index=True)
    df["matched"] = [attribution.is_matched(f, i, secondary) for f, i in zip(df.family, df.intervention)]
    df = df[df.matched.notna()].copy()
    df["matched"] = df.matched.astype(bool)
    df["recovered"] = df.correct.astype(int)
    if df.empty or df.matched.nunique() < 2:
        return {"n_rows": len(df), "note": "insufficient data"}
    groups = df.sample_id.to_numpy()
    rec, mat = df.recovered.to_numpy(), df.matched.to_numpy()

    def delta(idx: np.ndarray) -> float:
        r, m = rec[idx], mat[idx]
        if m.all() or (~m).all():
            return float("nan")
        return float(r[m].mean() - r[~m].mean())

    boot = stats.cluster_bootstrap(groups, delta, n_boot=n_boot)
    return {
        "n_items": int(df.sample_id.nunique()),
        "n_rows": len(df),
        "recovery_matched": stats.summarize_rate(df[df.matched].recovered.astype(bool).tolist()),
        "recovery_mismatched": stats.summarize_rate(df[~df.matched].recovered.astype(bool).tolist()),
        "delta": boot,
        "h2_supported": boot["ci_low"] > 0,
        "table": df,
    }


def h2b_p2_ablation(interv: pd.DataFrame, retry: pd.Series) -> Dict[str, object]:
    """I2 vs I0 (retry = C0p) and I2 vs I1 on the same baseline failures (McNemar + Holm)."""
    wide = interv.pivot(index="sample_id", columns="intervention", values="correct")
    wide["I0"] = retry.reindex(wide.index)
    res, pvals = {}, {}
    for other in ("I0", "I1"):
        sub = wide[["I2", other]].dropna()
        if len(sub):
            m = stats.mcnemar_exact(sub[other].astype(bool), sub["I2"].astype(bool))
            res[f"I2_vs_{other}"] = {"n": len(sub), "acc_I2": float(sub.I2.mean()), f"acc_{other}": float(sub[other].mean()), **m}
            pvals[f"I2_vs_{other}"] = m["p_value"]
    if pvals:
        res["holm"] = stats.holm(pvals)
    return res


def fidelity(ids: Iterable[str], model: str = "thinking", exp: str = "E1") -> pd.DataFrame:
    """Gate G1: per-condition agreement between human and auto variants on the same items."""
    rows = []
    ids = list(ids)
    for c in ("C1", "C2", "C3", "C4"):
        h = _correct_map(run_dir(exp, model, c, "human") / "predictions.jsonl")
        a = _correct_map(run_dir(exp, model, c, "auto") / "predictions.jsonl")
        common = [i for i in ids if i in h and i in a]
        if not common:
            continue
        hv, av = [h[i] for i in common], [a[i] for i in common]
        kappa = stats.cohen_kappa(hv, av) if len(set(hv) | set(av)) > 1 else float("nan")
        diff = float(np.mean(av) - np.mean(hv))
        rows.append({"condition": c, "n": len(common), "acc_human": float(np.mean(hv)), "acc_auto": float(np.mean(av)),
                     "acc_diff": diff, "kappa": kappa, "passes_G1": (kappa >= 0.6) and abs(diff) <= 0.05})
    return pd.DataFrame(rows)
