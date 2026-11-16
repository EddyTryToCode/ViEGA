"""Post-hoc checks after the single scoring of prereg_01_11_fresh.md; they do not change its verdict. Recomputes the same scores (must match), bootstraps by exam, repeats the shuffled-label control 30 times.
python scripts/explore_fresh_controls_01_11.py -> results/thesis/tables/viega/prereg_01_11_fresh_controls.md
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from sklearn.model_selection import GroupKFold
from transformers import AutoTokenizer

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_fresh_01_11 as F  # noqa: E402
P = F.P
from src.thesis import data, paths  # noqa: E402

OUT = paths.TABLES_DIR / "viega" / "prereg_01_11_fresh_controls.md"
tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking", local_files_only=True)
gm, gv = P.ap.preds("E4/gemini_flash/C0"), P.vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")
pilot = P.ap.ids_file("mmmu_pilot_ids.txt"); H = [r["sample_id"] for r in data.read_set("H")]; X = [r["sample_id"] for r in data.read_set("X")]
pool = P.load_rows("E4/thinking/C0", pilot, gm, tk, "M") + P.load_rows("E1/thinking/C0", H, gv, tk, "H") + P.load_rows("E5/thinking/C0", X, gv, tk, "X")
te = P.arrays(F.load_fresh(gv, tk)); ex = np.array([P.exam(s) for s in te["sid"]]); y = te["y"]
gid = np.unique(ex, return_inverse=True)[1]
folds = [va for _, va in GroupKFold(5).split(ex, groups=np.random.default_rng(3407).permutation(gid.max() + 1)[gid])]


def fold_job(arg):
    rep, fi = arg
    va = folds[fi]; hide = set(ex[va]); t = P.arrays([r for r in pool if P.exam(r["sid"]) not in hide])
    sub = {k: (v[va] if isinstance(v, np.ndarray) else v) for k, v in te.items()}
    if rep >= 0:
        t["y"] = np.random.default_rng(10_000 + 100 * rep + fi).permutation(t["y"])
        return rep, fi, {"c1": P.frozen(t, sub)["c1"]}
    return rep, fi, P.frozen(t, sub)


def main():
    with mp.get_context("fork").Pool(min(os.cpu_count(), 10)) as pool_:
        res = pool_.map(fold_job, [(r, f) for r in range(-1, 30) for f in range(5)], chunksize=1)
    S = {k: np.zeros(len(y)) for k in ("c1", "end", "pre")}; sh = np.zeros((30, len(y)))
    for rep, fi, d in res:
        if rep < 0:
            for k in S:
                S[k][folds[fi]] = d[k]
        else:
            sh[rep, folds[fi]] = d["c1"]
    a, b = P.auc(y, S["c1"]), P.auc(y, S["end"])
    L = ["# Kiểm tra sau chấm điểm câu mới (không đổi kết luận đã chấm)", "", f"Tính lại giống bản đã chấm: Dò-trước + entropy {a:.3f}, Dò-sau {b:.3f}, hiệu {a - b:+.3f}.", ""]
    rng = np.random.default_rng(3407); idx = [np.where(gid == g)[0] for g in range(gid.max() + 1)]; v = []
    for _ in range(5000):
        i = np.concatenate([idx[g] for g in rng.integers(0, len(idx), len(idx))])
        if 0 < y[i].sum() < len(i):
            v.append(P.auc(y, S["c1"], i) - P.auc(y, S["end"], i))
    v = np.array(v)
    L += [f"Khoảng tin cậy khi lấy mẫu lại theo đề ({len(idx)} đề): {np.percentile(v, 2.5):+.3f}; {np.percentile(v, 97.5):+.3f}; tỉ lệ hiệu ≤ −0,03: {(v <= -P.DELTA).mean():.4f}.", ""]
    s = np.array([P.auc(y, x) for x in sh])
    L += [f"Xáo nhãn phần học 30 lần: trung bình {s.mean():.3f}, độ lệch chuẩn {s.std(ddof=1):.3f}, khoảng 95% {np.percentile(s, 2.5):.3f}–{np.percentile(s, 97.5):.3f}, cao nhất {s.max():.3f}."]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
