"""Self-consistency vs agent 1.0 on all 417 VMMU Chấm items (docs/plan_sc_14_11.md, hash in docs/plan_sc_14_11.sha256; extends plan_sc_10_11).
Same risk, same saved agent scores, same bootstrap as score_sc_10_11.py; rows: the 152 items of 10/11, the 265 new items, and all 417.
python scripts/score_sc_14_11.py -> results/thesis/tables/viega/sc_14_11.md (+ .json)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R), str(R / "scripts")]
import score_sc_10_11 as O  # noqa: E402


def main():
    z = np.load(R / "results/thesis/viega/final_bench_v1_0_scores.npz", allow_pickle=True); rng = np.random.default_rng(2026); res = {}
    m = z["set"] == "VMMU"; sid = z["sid"][m]; y = z["y"][m]; P = z["P1"][m]; grp = np.array([O.bench.exam(s) for s in sid])
    first = {}
    for p in ("results/thesis/viega/test_02_11/p0.jsonl", "results/thesis/viega/test_02_11/p1.jsonl"):
        first.update(O.load(R / p))
    old152, new = {}, {}
    for p in sorted(glob.glob(str(R / "results/thesis/runs/E22/thinking/SC2/predictions_shard*.jsonl"))):
        old152.update(O.load(p))
    f = R / "results/thesis/runs/E22/thinking/SC2/predictions.jsonl"
    new = {s: r for s, r in O.load(f).items() if s not in old152} if f.exists() else {}
    allsc = dict(old152, **new); old = O.load(R / "results/w3_qwen3vl_baseline_thinking/predictions.jsonl")
    out = ["# Tác tử 1.0 so với self-consistency trên VMMU (docs/plan_sc_14_11.md; mô tả, không kiểm định)", "",
           "Rủi ro self-consistency = tỉ lệ lời giải khác có đáp án khác đáp án được chấm. Gộp = trung bình hạng của hai điểm.", "",
           "| Bộ, cách | Câu | AUROC self-consistency | AUROC tác tử 1.0 | Tác tử − SC [KTC 95%] | Gộp | Chi phí sinh |", "|---|---|---|---|---|---|---|"]
    for part, d in (("152 câu ngày 10/11", old152), ("265 câu mới 14/11", new), ("đủ 417 câu", allsc)):
        o2 = {s: [d[s]] for s in d}; o3 = {s: [d[s], old[s]] for s in d if s in old}
        for nm, oth, k in ((f"VMMU {part}, SC-2 (cùng câu lệnh)", o2, 1), (f"VMMU {part}, SC-3 (+ lượt cũ khác câu lệnh)", o3, 2)):
            r, line = O.compare(nm, sid, y, P, first, oth, grp, rng, k); res[nm] = r; out.append(line)
    out += ["", f"Lời giải SC2: {len(old152)} câu cũ + {len(new)} câu mới."]
    t = "\n".join(out) + "\n"; (R / "results/thesis/tables/viega/sc_14_11.md").write_text(t, encoding="utf-8")
    json.dump(res, open(R / "results/thesis/tables/viega/sc_14_11.json", "w"), default=float, indent=1); print(t)


if __name__ == "__main__":
    main()
