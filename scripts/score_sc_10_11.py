"""Self-consistency vs agent 1.0 (docs/plan_sc_10_11.md, hash in docs/plan_sc_10_11.sha256). Descriptive, no hypothesis test.
Risk of self-consistency = share of the other sampled answers that differ from the scored answer (unparsed = differs). Agent = saved P1 of benchmark 1.0.
  VMMU (verified labels): scored answer = 02/11 test trace; others = new SC2 (E22, same prompt) [SC-2], + the old September 8B run (older prompt) [SC-3].
  MMMU-Pro (official labels, not audited; added after the plan was written, marked as such): scored answer = E4/thinking/C0; others = E9 SC1-4, E10 SC1, E11 SC1.
python scripts/score_sc_10_11.py -> results/thesis/tables/viega/sc_10_11.md (+ .json)
"""
import glob
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R), str(R / "scripts")]
from src.thesis import bench  # noqa: E402
from diag_action_10_11 import boot  # noqa: E402

warnings.filterwarnings("ignore")
nz = lambda a: re.sub(r"[^A-Za-z0-9.,\-]", "", str(a or "")).upper()  # noqa: E731
load = lambda p: {json.loads(l)["sample_id"]: json.loads(l) for l in open(p)}  # noqa: E731


def sc_risk(ref, others):
    a = nz(ref.get("parsed_answer"))
    return np.mean([1.0 if (not a or nz(o.get("parsed_answer")) != a) else 0.0 for o in others])


def compare(name, sid, y, P, refs, others, groups, rng, min_k):
    keep = [i for i, s in enumerate(sid) if s in refs and len(others.get(s, [])) >= min_k and np.isfinite(P[i])]
    if len(keep) < 30:
        return None, f"| {name} | {len(keep)} | – | – | – | – | – |"
    k = np.array(keep); yy, pp = y[k], P[k]; sc = np.array([sc_risk(refs[sid[i]], others[sid[i]][:min_k] if min_k else others[sid[i]]) for i in k]); g = groups[k]
    comb = rankdata(pp) / len(pp) + rankdata(sc) / len(sc)
    a_ag, a_sc, a_cb = A(yy, pp), A(yy, sc), A(yy, comb); d = boot(lambda i: A(yy[i], pp[i]) - A(yy[i], sc[i]), g, rng)
    r = dict(n=len(k), err=float(yy.mean()), agent=a_ag, sc=a_sc, comb=a_cb, diff=a_ag - a_sc, ci=d.tolist(), k=min_k + 1)
    return r, f"| {name} | {len(k)} ({yy.mean():.0%} sai) | {a_sc:.3f} | {a_ag:.3f} | {a_ag - a_sc:+.3f} [{d[0]:+.3f}; {d[1]:+.3f}] | {a_cb:.3f} | {min_k + 1} lời giải / 1 lời giải + 1 lượt đọc |"


def main():
    z = np.load(R / "results/thesis/viega/final_bench_v1_0_scores.npz", allow_pickle=True); rng = np.random.default_rng(2026); res = {}
    out = ["# Tác tử 1.0 so với self-consistency (docs/plan_sc_10_11.md; mô tả, không kiểm định)", "",
           "Rủi ro self-consistency = tỉ lệ lời giải khác có đáp án khác đáp án được chấm. Gộp = trung bình hạng của hai điểm.", "",
           "| Bộ, cách | Câu | AUROC self-consistency | AUROC tác tử 1.0 | Tác tử − SC [KTC 95%] | Gộp | Chi phí sinh |", "|---|---|---|---|---|---|---|"]
    # VMMU
    m = z["set"] == "VMMU"; sid = z["sid"][m]; y = z["y"][m]; P = z["P1"][m]; grp = np.array([bench.exam(s) for s in sid])
    first = {}
    for p in ("results/thesis/viega/test_02_11/p0.jsonl", "results/thesis/viega/test_02_11/p1.jsonl"):
        first.update(load(R / p))
    sc2 = {}
    for p in sorted(glob.glob(str(R / "results/thesis/runs/E22/thinking/SC2/predictions*.jsonl"))):
        sc2.update(load(p))
    old = load(R / "results/w3_qwen3vl_baseline_thinking/predictions.jsonl")
    o2 = {s: [sc2[s]] for s in sc2}; o3 = {s: [sc2[s], old[s]] for s in sc2 if s in old}; oold = {s: [old[s]] for s in old}
    for nm, oth, k in (("VMMU, SC-2 (cùng câu lệnh)", o2, 1), ("VMMU, SC-3 (+ lượt cũ khác câu lệnh)", o3, 2), ("VMMU, cả 417 câu: lượt cũ khác câu lệnh (k=2)", oold, 1)):
        r, line = compare(nm, sid, y, P, first, oth, grp, rng, k); res[nm] = r; out.append(line)
    # MMMU-Pro (added after the plan)
    m = z["set"] == "MMMU-Pro"; sid = z["sid"][m]; y = z["y"][m]; P = z["P1"][m]; grp = sid.copy()
    ref = load(R / "results/thesis/runs/E4/thinking/C0/predictions.jsonl"); oth = {}
    for p in [f"results/thesis/runs/E9/thinking/SC{k}/predictions.jsonl" for k in range(1, 5)] + ["results/thesis/runs/E10/thinking/SC1/predictions.jsonl", "results/thesis/runs/E11/thinking/SC1/predictions.jsonl"]:
        for s, r in load(R / p).items():
            oth.setdefault(s, []).append(r)
    for nm, k in (("MMMU-Pro, SC-2 (thêm sau kế hoạch)", 1), ("MMMU-Pro, SC-5 (theo kế hoạch: 4 lời giải của E9)", 4)):
        r, line = compare(nm, sid, y, P, ref, oth, grp, rng, k); res[nm] = r; out.append(line)
    out += ["", f"Lời giải SC2 mới trên VMMU: {len(sc2)} câu."]
    t = "\n".join(out) + "\n"; (R / "results/thesis/tables/viega/sc_10_11.md").write_text(t, encoding="utf-8")
    json.dump(res, open(R / "results/thesis/tables/viega/sc_10_11.json", "w"), default=float, indent=1); print(t)


if __name__ == "__main__":
    main()
