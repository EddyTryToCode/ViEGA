"""EXPLORATORY (not pre-registered): are in-model interventions usable when the agent does NOT know which answers are wrong?
Fix vs break of each intervention on mixed sets; intervention gated by the pre-thinking probe P(wrong) vs black box;
regression to the mean on the all-wrong set F. Output: results/thesis/tables/viega/gate_interventions.md
python scripts/analyze_gate_interventions.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_early_stop as ae  # noqa: E402
from src.thesis import paths  # noqa: E402

# (intervention run, its no-intervention baseline run, label)
PAIRS = [("E2/thinking/I5", "E1/thinking/C0", "Tự mô tả ảnh, tập Phát triển"),
         ("E3/thinking/I5", "E3/thinking/C0", "Tự mô tả ảnh, VMMU Kiểm tra"),
         ("E4/thinking/I5", "E4/thinking/C0", "Tự mô tả ảnh, MMMU-Pro"),
         ("E5/thinking/I5", "E5/thinking/C0", "Tự mô tả ảnh, tập Cạn ngân sách"),
         ("E1/thinking/C3__auto", "E1/thinking/C0", "Mô tả thay ảnh (máy viết), tập Phát triển"),
         ("E3/thinking/C3__auto", "E3/thinking/C0", "Mô tả thay ảnh (máy viết), VMMU Kiểm tra")]
GATED = [p for p in PAIRS if p[0].startswith(("E3/", "E4/"))]  # only these baselines are outside the probe's training set


def correct(run):
    return {s: bool(r["is_correct"]) for s, r in ae.ap.preds(run).items()}


def main() -> None:
    L = ["# Can thiệp khi không biết câu nào sai — phân tích khám phá (không đăng ký trước)", "",
         "Sửa = sai → đúng; hỏng = đúng → sai, so với lần chạy không can thiệp trên cùng câu. \"Chỉ câu sai\" = mức trần khi biết trước đáp án.", "",
         "## Áp can thiệp cho mọi câu", "",
         "| Can thiệp, tập | n | Không can thiệp | Mọi câu | Chỉ câu sai (biết đáp án) | Sửa | Hỏng | Ròng |", "|---|---|---|---|---|---|---|---|"]
    for iv, b, lab in PAIRS:
        ci, cb = correct(iv), correct(b)
        ids = [s for s in ci if s in cb]
        q = np.array([cb[s] for s in ids], float); v = np.array([ci[s] for s in ids], float)
        fix, brk = int(((q == 0) & (v == 1)).sum()), int(((q == 1) & (v == 0)).sum())
        L.append(f"| {lab} | {len(ids)} | {q.mean():.3f} | {v.mean():.3f} | {np.where(q == 0, v, q).mean():.3f} | {fix} | {brk} | {fix - brk:+d} |")

    ae._PRED = {r: ae.ap.preds(r) for r in ("E4/thinking/C0", "E1/thinking/C0", "E5/thinking/C0", "E3/thinking/C0", "E1F/thinking/C0")}
    ae.STATES = paths.RESULTS_DIR / "viega" / "probe" / "states_ckpt"
    items = ae.load_items()
    pilot = set(ae.ids_file("mmmu_pilot_ids.txt"))
    train = [it for it in items if (it["run"] == "E4/thinking/C0" and it["sid"] in pilot) or it["run"] in ("E1/thinking/C0", "E5/thinking/C0", "E1F/thinking/C0")]
    subjects = sorted({it["subject"] for it in train})
    pr, li = ae.fit_probe(train, 0, "wrong"); bb = ae.fit_bb(train, 0, "wrong", subjects)
    L += ["", "## Chỉ can thiệp trên câu rủi ro cao nhất (bộ dò mốc 0 / hộp đen), ngoài tập học của bộ dò", "",
          "| Can thiệp, tập | n | Không can thiệp | Chọn 10% | Chọn 20% | Chọn 30% | Chọn 50% |", "|---|---|---|---|---|---|---|"]
    for iv, b, lab in GATED:
        ci = correct(iv)
        T = [it for it in items if it["run"] == b and it["sid"] in ci and it["sid"] not in pilot]
        q = np.array([not it["wrong"] for it in T], float); v = np.array([ci[it["sid"]] for it in T], float)
        cells = []
        for k in (0.1, 0.2, 0.3, 0.5):
            out = []
            for s in (pr(T), bb(T)):
                sel = np.zeros(len(T), bool); sel[np.argsort(-s, kind="stable")[:int(round(k * len(T)))]] = True
                fix, brk = int(((q == 0) & (v == 1) & sel).sum()), int(((q == 1) & (v == 0) & sel).sum())
                out.append(f"{np.where(sel, v, q).mean():.3f} ({fix}/{brk})")
            cells.append(" / ".join(out))
        L.append(f"| {lab} | {len(T)} | {q.mean():.3f} | " + " | ".join(cells) + " |")
    L.append("\nMỗi ô: độ chính xác bộ dò (sửa/hỏng) / hộp đen (sửa/hỏng).")

    f_ids = [r["sample_id"] for r in csv.DictReader(open(paths.SETS_DIR / "F.csv", encoding="utf-8"))]
    rerun = correct("E1F/thinking/C0")
    ok = [rerun[s] for s in f_ids if s in rerun]
    L += ["", "## Hồi quy về trung bình", "",
          f"Tập F gồm {len(f_ids)} câu mô hình đã trả lời **sai** ở lần chạy gốc. Chạy lại y nguyên (không can thiệp): {np.mean(ok):.1%} "
          f"({sum(ok)}/{len(ok)}) câu thành đúng. Mọi \"hiệu quả\" đo chỉ trên câu đã sai phải trừ đi phần này."]
    out = paths.TABLES_DIR / "viega" / "gate_interventions.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
