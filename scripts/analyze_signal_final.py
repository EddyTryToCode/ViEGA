"""Score the FROZEN final ViEGA signal (docs/viega_signal_final_FROZEN.md) once on the 1,330 held-out MMMU-Pro items."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import paths  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from viega_universal import run as aci_run  # noqa: E402


def main(path):
    v = list(json.load(open(path)).values())
    y = np.array([not x["correct"] for x in v])
    pa = np.array([x["p_after"] for x in v]); tok = np.array([x["tok"] for x in v], float)
    scores = {"primary: p_after": 1 - pa, "secondary: p_after + length": rankdata(-pa) + rankdata(tok), "thinking length": tok}
    rng = np.random.default_rng(3407)
    lines = [f"# Final ViEGA signal on held-out MMMU-Pro (n={len(v)}; Qwen accuracy {1 - y.mean():.3f})", "",
             "| signal | AUROC [95% bootstrap CI] | acc. of most-confident 50% | 70% | 90% |", "|---|---|---|---|---|"]
    auc = {}
    for name, s in scores.items():
        boots = []
        for _ in range(2000):
            ix = rng.integers(0, len(y), len(y))
            if y[ix].any() and (~y[ix]).any():
                boots.append(roc_auc_score(y[ix], s[ix]))
        auc[name] = roc_auc_score(y, s)
        o = np.argsort(s, kind="stable")
        accs = [1 - y[o[: int(k * len(y))]].mean() for k in (0.5, 0.7, 0.9)]
        lines.append(f"| {name} | {auc[name]:.3f} [{np.percentile(boots, 2.5):.3f}, {np.percentile(boots, 97.5):.3f}] | "
                     + " | ".join(f"{a:.3f}" for a in accs) + " |")
        if name.startswith("primary"):
            lo = np.percentile(boots, 2.5)
    lines += ["", f"Pre-registered success (primary CI lower bound {lo:.3f} > length AUROC {auc['thinking length']:.3f}): "
              f"{'YES' if lo > auc['thinking length'] else 'NO'}", "",
              "## Dynamic threshold (ACI on the stream rank of 1 − p_after; 5 random orders)", "",
              "| target error on kept | kept | actual error on kept |", "|---|---|---|"]
    for eps in (0.20, 0.30):
        cov, err = [], []
        for s in range(5):
            k, w = aci_run(1 - pa, y, eps, seed=s)
            cov.append(k.mean()); err.append(w[k].mean() if k.any() else 0.0)
        lines.append(f"| ≤ {eps:.0%} | {np.mean(cov):.0%} | {np.mean(err):.3f} ± {np.std(err):.3f} |")
    out = paths.RESULTS_DIR / "tables/viega/signal_final_mmmu_heldout.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
