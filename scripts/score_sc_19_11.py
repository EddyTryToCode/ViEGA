"""Self-consistency vs agent 1.0 on all 917 Chấm items (docs/plan_sc_19_11.md, hash docs/plan_sc_19_11.sha256; deviations docs/plan_sc_19_11_lech.md:
k = 5 on 200 items dropped before scoring). Descriptive, no hypothesis test. Same risk, saved agent scores, labels v1.0 as score_sc_14_11.py.
Bootstrap 4.000 times, by exam (VMMU) or by item (EXAMS-V). Output of the duplicate kernel vmmu-mm-sc19a round 2 is not used.
python scripts/score_sc_19_11.py -> results/thesis/tables/viega/sc_19_11.md (+ .json)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R), str(R / "scripts")]
import diag_action_10_11 as D  # noqa: E402
import score_sc_10_11 as O  # noqa: E402
from src.thesis import bench  # noqa: E402

D.NB = 4000


def main():
    z = np.load(R / "results/thesis/viega/final_bench_v1_0_scores.npz", allow_pickle=True); rng = np.random.default_rng(2026); res = {}
    order = json.load(open(R / "results/thesis/viega/mm_order_08_11.json")); idx = {s: i for i, s in enumerate(z["sid"])}
    ii = np.array([idx[s] for s in order]); sid = z["sid"][ii]; y = z["y"][ii]; P = z["P1"][ii]; st = z["set"][ii]
    grp = np.array([bench.exam(s) if t == "VMMU" else s for s, t in zip(sid, st)])
    first = {}
    for p in ("results/thesis/viega/test_02_11/p0.jsonl", "results/thesis/viega/test_02_11/p1.jsonl"):
        first.update(O.load(R / p))
    sc = {}
    for k in (2, 3):
        d = {}
        for p in sorted(glob.glob(str(R / f"results/thesis/runs/E22/thinking/SC{k}/predictions*.jsonl"))):
            d.update(O.load(p))
        sc[k] = d
    oth = {s: [sc[2][s], sc[3][s]] for s in order}; assert all(s in sc[2] and s in sc[3] for s in order)
    out = ["# Tác tử 1.0 so với self-consistency trên 917 câu Chấm (docs/plan_sc_19_11.md; mô tả, không kiểm định)", "",
           "Rủi ro self-consistency = tỉ lệ lời giải thêm có đáp án khác đáp án được chấm. Gộp = trung bình hạng của hai điểm. Nhãn bản 1.0.", "",
           "| Bộ, số lời giải | Câu | AUROC self-consistency | AUROC tác tử 1.0 | Tác tử − SC [KTC 95%] | Gộp | Chi phí sinh |", "|---|---|---|---|---|---|---|"]
    for part, m in (("VMMU", st == "VMMU"), ("EXAMS-V", st == "EXAMS-V"), ("Cả 917 câu", np.ones(len(sid), bool))):
        for k in (1, 2):
            nm = f"{part}, k = {k + 1}"
            r, line = O.compare(nm, sid[m], y[m], P[m], first, oth, grp[m], rng, k); res[nm] = r; out.append(line)
    lat = [r.get("latency_ms") for k in (2, 3) for r in sc[k].values() if r.get("latency_ms")]
    out += ["", f"Thời gian một lời giải thêm: trung vị {np.median(lat) / 1000:.0f} giây, trung bình {np.mean(lat) / 1000:.0f} giây ({len(lat)} lời giải, 2 GPU T4, 2 luồng mỗi máy chủ).",
            "Kết quả VMMU k = 2 đã xem ngày 14/11 (sc_14_11.md); EXAMS-V và mọi k = 3 chấm lần đầu ở đây."]
    t = "\n".join(out) + "\n"; (R / "results/thesis/tables/viega/sc_19_11.md").write_text(t, encoding="utf-8")
    json.dump(res, open(R / "results/thesis/tables/viega/sc_19_11.json", "w"), default=float, indent=1); print(t)


if __name__ == "__main__":
    main()
