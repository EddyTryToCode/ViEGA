"""Confirmatory test of ViEGA V3 on MMMU-Pro (pre-registered: docs/mmmu_pro_prereg.md addendum; rule:
docs/viega_policy_v3_FROZEN.md). Scored on the 1,580 MF items NOT in the inspected 150-item pilot M.
Writes results/thesis/tables/viega/v3_mmmu_pro.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths  # noqa: E402


def main():
    L = lambda p: data.load_predictions(paths.RUNS_DIR / p / "predictions.jsonl")
    a0, i5 = L("E4/thinking/C0"), L("E4/thinking/I5")
    pilot = {r["sample_id"] for r in data.read_set("M")}
    ids = [r["sample_id"] for r in data.read_set("MF") if r["sample_id"] not in pilot]
    missing_a0 = [i for i in ids if i not in a0]
    ex = np.array([i in a0 and a0[i]["completion_tokens"] >= 12000 for i in ids])
    missing_i5 = [ids[k] for k in np.where(ex)[0] if ids[k] not in i5]
    if missing_a0 or missing_i5:
        raise SystemExit(f"incomplete: A0 missing {len(missing_a0)}, I5 missing on exhausted {len(missing_i5)}")
    q = np.array([bool(a0[i]["is_correct"]) for i in ids])
    conv = np.array([ex[k] and i5[ids[k]]["completion_tokens"] < 12000 for k in range(len(ids))])
    u = np.array([bool(i5[i]["is_correct"]) if i in i5 else False for i in ids])
    v3 = np.where(conv, u, q)
    g, l = int((v3 & ~q).sum()), int((q & ~v3).sum())
    p = binomtest(g, g + l).pvalue if g + l else 1.0
    lines = ["# ViEGA V3 on MMMU-Pro — confirmatory (1,580 items not in the pilot)", "",
             f"- items {len(ids)} · A0 exhausted {ex.sum()} ({ex.mean():.0%}) · switched to I5 (I5 converged) {conv.sum()}",
             f"- **overall: A0 {q.mean():.3f} → V3 {v3.mean():.3f}  (+{g}/−{l}, McNemar p={p:.3g})**",
             f"- on exhausted items: A0 {q[ex].mean():.3f} → V3 {v3[ex].mean():.3f}; I5 when converged {u[conv].mean():.3f} vs A0 {q[conv].mean():.3f}",
             f"- always-I5 on exhausted (the failed V0 rule) for reference: {np.where(ex, u, q).mean():.3f}",
             f"- pre-registered success (fixed > broken, p < 0.05): {'YES' if (g > l and p < 0.05) else 'NO'}"]
    out = paths.RESULTS_DIR / "tables/viega/v3_mmmu_pro.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
