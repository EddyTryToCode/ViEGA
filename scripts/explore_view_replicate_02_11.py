"""Why did the human-text result not carry over? Same 97 VMMU rows of Train + Val: base, human text + crop, OCR text + page. Exploratory; no fit beyond AUROC of the flip."""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_benchmark_02_11 as B  # noqa: E402
from src.thesis import bench  # noqa: E402

P = B.P; ans = lambda r: (r.get("parsed_answer") or "").strip().upper(); jl = lambda p: {json.loads(l)["sample_id"]: json.loads(l) for l in open(R / "results/thesis/runs" / p / "predictions.jsonl")}; A = bench._rank_auc; ids = (R / "results/thesis/viega/view_ids_97.txt").read_text().split(); base = jl("E1/thinking/C0"); h = jl("E1/thinking/C1__human"); v = jl("E14/thinking/VW"); rr = jl("E1R/thinking/C0"); q = [s for s in ids if s in base and s in h and s in v and s in rr and ans(base[s])]; y = np.array([P.wr(base[s]) for s in q]); g = np.unique([bench.exam(s) for s in q], return_inverse=True)[1]
fl = lambda d: np.array([float(ans(d[s]) != ans(base[s]) or (d is v and (d[s].get("completion_tokens") or 0) > 8192)) for s in q]); Fh, Fv, Fr = fl(h), fl(v), fl(rr); acc = lambda d: 1 - np.mean([P.wr(d[s]) for s in q])
print(f"{len(q)} rows, Qwen acc {1 - y.mean():.3f}; human view acc {acc(h):.3f}; OCR view acc {acc(v):.3f}; rerun acc {acc(rr):.3f}")
for nm, F in (("human text + crop", Fh), ("OCR text + page", Fv), ("plain rerun", Fr)):
    print(f"{nm:20s} flip {F.mean():.3f} AUROC {A(y, F):.3f} wrong|same {y[F == 0].mean():.3f} wrong|flip {y[F == 1].mean():.3f}")
c, _ = bench.boot_diff(lambda i: A(y[i], Fh[i]) - A(y[i], Fv[i]), g, 2000); print("human - OCR flip AUROC", round(A(y, Fh) - A(y, Fv), 3), np.round(c, 3)); print("both flip", int(((Fh == 1) & (Fv == 1)).sum()), "human only", int(((Fh == 1) & (Fv == 0)).sum()), "OCR only", int(((Fh == 0) & (Fv == 1)).sum()))
print("base temperature greedy; OCR view sampled. OCR view agrees with human view answer:", round(float(np.mean([ans(h[s]) == ans(v[s]) for s in q])), 3))
