"""Mô tả, khám phá: xác suất đáp án p_sau mà Qwen tự gán so với xác suất sai p̂ của bộ gộp năm công cụ.

Chỉ đọc điểm đã lưu, không học lại và không chấm lại:
- p̂ của bộ gộp năm công cụ trên 917 câu Chấm, đáp án gốc: results/thesis/viega/cache_02_11/scores_Test.npz (bản niêm phong,
  khớp AUROC 0,748, ECE 0,061, NLL 0,512 của results/thesis/tables/viega/benchmark_test_02_11.md);
- p_sau: results/thesis/viega/p_sau_01_12.json (scripts/p_sau_01_12.py);
- bộ chuẩn tổng hợp 1.612 câu, nhãn đã kiểm: results/thesis/viega/final_bench_v1_0_scores.npz.
Cần trả lời câu hỏi: mô hình gán trên 99% mà vẫn sai, vậy xác suất sai của tác tử khác gì.
python scripts/hieu_chuan_p_sau_18_12.py -> results/thesis/tables/viega/hieu_chuan_p_sau_18_12.md
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "src")]
from thesis import bench  # noqa: E402

BINS = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 1.01)]


def sealed_rows():
    """917 câu Chấm theo đúng thứ tự của bản niêm phong, ghép sid qua điểm Dò-sau (khóa duy nhất)."""
    P = json.load(open(R / "results/thesis/viega/p_sau_01_12.json"))
    t = np.load(R / "results/thesis/viega/cache_02_11/scores_Test.npz"); v = np.load(R / "results/thesis/viega/final_v1_scores.npz", allow_pickle=True)
    key = {round(float(x), 6): i for i, x in enumerate(v["end"])}; idx = [key[round(float(x), 6)] for x in t["end"][:917]]
    assert len(set(idx)) == 917 and (v["y"][idx] == t["y"][:917]).all(), "không ghép được bản niêm phong"
    sid = v["sid"][idx]; y = t["y"][:917]; a = t["P1"][:917]; q = 1 - np.array([P[s]["p_sau"] for s in sid])
    return y, q, a, v["set"][idx]


def line(nm, y, q, a):
    w = y == 1; hi = q < 0.01
    return (f"| {nm} | {len(y)} | {int(w.sum())} | {int((w & hi).sum())} | {int(hi.sum())} | {y[hi].mean():.3f} | {q[hi].mean():.4f} | {a[hi].mean():.3f} "
            f"| {bench.ece(y, q):.3f} / {bench.ece(y, a):.3f} | {bench.nll(y, q):.3f} / {bench.nll(y, a):.3f} |")


def main():
    y, q, a, st = sealed_rows()
    assert round(bench._rank_auc(y, a), 3) == 0.748 and round(bench.ece(y, a), 3) == 0.061, "p̂ không khớp bản niêm phong"
    o = ["# Xác suất đáp án của Qwen so với xác suất sai của bộ gộp (mô tả, khám phá, bổ sung 18/12/2026)", "",
         "p_sau là xác suất Qwen gán cho đáp án đã chốt; xác suất sai mà nó ngầm báo là 1 − p_sau. p̂ là xác suất sai của bộ gộp năm công cụ.",
         "ECE 15 nhóm và NLL theo src/thesis/bench.py. Không có kiểm định; chỉ đọc điểm đã lưu.", "",
         "## Tổng quan", "",
         "| Tập, nhãn | Câu | Câu sai | Câu sai có p_sau > 0,99 | Câu có p_sau > 0,99 | Tỉ lệ sai thật trong nhóm đó | 1 − p_sau TB trong nhóm | p̂ TB trong nhóm | ECE p_sau / p̂ | NLL p_sau / p̂ |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for nm, m in [("Chấm VMMU, gốc", st == "VMMU"), ("Chấm EXAMS-V, gốc", st == "EXAMS-V"), ("Chấm hai bộ, gốc", np.ones(len(y), bool))]:
        o.append(line(nm, y[m], q[m], a[m]))
    P = json.load(open(R / "results/thesis/viega/p_sau_01_12.json")); z = np.load(R / "results/thesis/viega/final_bench_v1_0_scores.npz", allow_pickle=True)
    ids = [i for i, s in enumerate(z["sid"]) if z["set"][i] in ("VMMU", "EXAMS-V") and s in P]
    yb = z["y"][ids].astype(float); ab = z["P1"][ids].astype(float); qb = 1 - np.array([P[z["sid"][i]]["p_sau"] for i in ids]); ok = np.isfinite(ab)
    assert ok.sum() == 1612 and round(bench.ece(yb[ok], ab[ok]), 3) == 0.043, "bộ chuẩn tổng hợp không khớp khóa luận"
    o.append(line("Tổng hợp VMMU + EXAMS-V, nhãn đã kiểm", yb[ok], qb[ok], ab[ok]))
    o += ["", "## Các câu Qwen gán trên 99%, chia theo p̂ của bộ gộp (Chấm hai bộ, đáp án gốc)", "",
          "| p̂ của bộ gộp | Câu | p̂ trung bình | Tỉ lệ sai thực tế | 1 − p_sau trung bình |", "|---|---|---|---|---|"]
    hi = q < 0.01
    for lo, up in BINS:
        k = hi & (a >= lo) & (a < up)
        o.append(f"| [{lo:.1f}; {min(up, 1):.1f}{']' if up > 1 else ')'} | {int(k.sum())} | {a[k].mean():.3f} | {y[k].mean():.3f} | {q[k].mean():.4f} |")
    o += ["", f"Trong {int(hi.sum())} câu này: AUROC của p_sau {bench._rank_auc(y[hi], q[hi]):.3f}, của p̂ {bench._rank_auc(y[hi], a[hi]):.3f}."]
    t = "\n".join(o) + "\n"; (R / "results/thesis/tables/viega/hieu_chuan_p_sau_18_12.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
