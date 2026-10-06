"""Score the FROZEN ViEGA V0 policy (docs/viega_policy_v0_FROZEN.md) on every run that exists; safe to re-run any time.

Writes results/thesis/tables/viega/summary.md (overwritten). Sections appear as their runs complete:
  T / M      : held-out VMMU and MMMU-Pro (A0 = same-run C0)
  X          : remaining budget-exhausted VMMU items: A0 (original baseline) vs C0 rerun (control) vs I5
  FULL VMMU  : V0 on all items (A0 = original baseline; I5 from E2/E3/E5 where the baseline exhausted its budget)
GT-confirmed errors (34) are excluded from every number.

Run: python scripts/analyze_viega.py
"""
from __future__ import annotations

import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths  # noqa: E402

OUT = paths.RESULTS_DIR / "tables" / "viega" / "summary.md"
BUDGET = data.BUDGET_EXHAUSTED_TOKENS


def runs(rel: str) -> dict:
    p = paths.RUNS_DIR / rel / "predictions.jsonl"
    return data.load_predictions(p) if p.exists() else {}


def fmt(c: np.ndarray) -> str:
    lo, hi = proportion_confint(int(c.sum()), len(c), method="beta")
    return f"{c.mean():.3f} [{lo:.3f}, {hi:.3f}]"


def paired(new: np.ndarray, old: np.ndarray) -> str:
    g, l = int((new & ~old).sum()), int((old & ~new).sum())
    p = binomtest(g, g + l).pvalue if g + l else 1.0
    return f"+{g}/−{l}, McNemar p={p:.3g}"


def main() -> None:
    conf = {r["sample_id"] for r in csv.DictReader(open(paths.RESULTS_DIR / "tables" / "benchmark_audit" / "human_verify_high_confidence.csv",
                                                        encoding="utf-8-sig")) if r["human_agrees"].strip().upper() == "Y"}
    gem = data.load_predictions(paths.GEMINI_FLASH_PREDICTIONS)
    base = data.load_predictions(paths.BASELINE_THINKING_PREDICTIONS)
    lines = [f"# ViEGA V0 — automatic summary ({datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC)", "",
             "Policy frozen in commit 46db548 (docs/viega_policy_v0_FROZEN.md). 34 GT-confirmed errors excluded.", ""]

    for name, exp, has_gem in (("T — held-out VMMU", "E3", True), ("M — MMMU-Pro", "E4", False)):
        a0, i5 = runs(f"{exp}/thinking/C0"), runs(f"{exp}/thinking/I5")
        ids = [i for i in a0 if i not in conf and i in i5]
        if not ids:
            continue
        s = np.array([a0[i]["completion_tokens"] >= BUDGET for i in ids])
        c0 = np.array([bool(a0[i]["is_correct"]) for i in ids])
        v = np.where(s, [bool(i5[i]["is_correct"]) for i in ids], c0)
        lines += [f"## {name} (n={len(ids)}, budget-exhausted {s.sum()})",
                  f"- A0: {fmt(c0)}", f"- V0-self: {fmt(v)} ({paired(v, c0)})"]
        if has_gem:
            ge = np.array([data.is_correct(gem[i]) for i in ids])
            lines.append(f"- V0-escalate (Gemini on {s.mean():.0%}): {fmt(np.where(s, ge, c0))}; Gemini alone {fmt(ge)}")
        lines.append("")

    i5x, c0x = runs("E5/thinking/I5"), runs("E5/thinking/C0")
    ids = [i for i in i5x if i in c0x and i not in conf]
    if ids:
        a = np.array([data.is_correct(base[i]) for i in ids])
        r = np.array([bool(c0x[i]["is_correct"]) for i in ids])
        f = np.array([bool(i5x[i]["is_correct"]) for i in ids])
        lines += [f"## X — remaining budget-exhausted VMMU items (n={len(ids)}; all three runs present)",
                  f"- A0 (original baseline): {fmt(a)}", f"- C0 rerun (control): {fmt(r)}  vs A0 {paired(r, a)}",
                  f"- I5: {fmt(f)}  vs A0 {paired(f, a)};  **vs C0 rerun {paired(f, r)}** (the I5 effect net of retrying)", ""]

    i5_all = {**runs("E2/thinking/I5"), **runs("E3/thinking/I5"), **i5x}
    ids = [i for i in base if i not in conf]
    ex = [i for i in ids if float(base[i].get("completion_tokens") or 0) >= BUDGET]
    covered = [i for i in ex if i in i5_all]
    if len(covered) == len(ex):
        c0 = np.array([data.is_correct(base[i]) for i in ids])
        s = np.array([i in set(ex) for i in ids])
        v = np.array([bool(i5_all[i]["is_correct"]) if s[k] else c0[k] for k, i in enumerate(ids)])
        ge = np.array([data.is_correct(gem[i]) for i in ids])
        lines += [f"## FULL VMMU (n={len(ids)}, budget-exhausted {s.sum()})",
                  f"- A0 (baseline): {fmt(c0)}", f"- V0-self: {fmt(v)} ({paired(v, c0)})",
                  f"- V0-escalate (Gemini on {s.mean():.0%}): {fmt(np.where(s, ge, c0))}; Gemini alone {fmt(ge)}", ""]
    else:
        lines += [f"## FULL VMMU — waiting: I5 available for {len(covered)}/{len(ex)} budget-exhausted items", ""]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
