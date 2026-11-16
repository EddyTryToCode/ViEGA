"""EXPLORATORY (29/10/2026, after scripts/check_probe_leakage.py): the pre-registered R2 test (docs/runaway_prereg.md) scored
the English-instruction run E7 = 210 VMMU questions + 400 held-out MMMU-Pro questions. The 210 VMMU questions are set H, which is
part of the 1,251-question probe training set (new traces under a new instruction, but the same questions). This script re-scores
R2 and R4 on the 400 MMMU-Pro questions only, with the same probe, black-box baseline and bootstrap as analyze_runaway.py.
python scripts/explore_runaway_e7_clean.py -> results/thesis/tables/viega/runaway_e7_clean.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_runaway as ar  # noqa: E402
from src.thesis import paths  # noqa: E402

OUT = paths.TABLES_DIR / "viega" / "runaway_e7_clean.md"


def main() -> None:
    train, e7, _ = ar.load_8b()
    tr_ids = {it["sid"] for it in train}
    subjects = sorted({it["subject"] for it in train})
    pr_loop, _ = ar.ae.fit_probe(train, 0, "loop"); bb_loop = ar.ae.fit_bb(train, 0, "loop", subjects)
    pr_wr, _ = ar.ae.fit_probe(train, 0, "wrong"); bb_wr = ar.ae.fit_bb(train, 0, "wrong", subjects)
    L = ["# R2/R4 trên phần sạch của E7 (KHÁM PHÁ, sau kiểm tra rò rỉ 29/10)", "",
         f"E7 có {len(e7)} câu; {sum(it['sid'] in tr_ids for it in e7)} câu trùng tập học 1.251 câu (210 câu VMMU tập H).", "",
         "| Phần E7 | n | lặp vòng | Bộ dò | Hộp đen | Hiệu [KTC 95%] | p một phía |", "|---|---|---|---|---|---|---|"]
    for name, part in [("Cả 610 câu (như đã chấm)", e7), ("400 câu MMMU-Pro (không trùng tập học)", [it for it in e7 if it["sid"] not in tr_ids]),
                       ("210 câu VMMU (trùng tập học)", [it for it in e7 if it["sid"] in tr_ids])]:
        y = np.array([it["loop"] for it in part], float)
        A, B, d, p = ar.boot_auc_diff(y, pr_loop(part), bb_loop(part))
        L.append(f"| {name} | {len(part)} | {int(y.sum())} | {A:.3f} | {B:.3f} | {A - B:+.3f} [{np.percentile(d, 2.5):+.3f}; "
                 f"{np.percentile(d, 97.5):+.3f}] | {p:.4f} |")
    clean = [it for it in e7 if it["sid"] not in tr_ids]
    sp, sb = pr_wr(clean), bb_wr(clean)
    accp, usedp, _ = ar.ae.route_policy(clean, sp, 0, 0.25); accb, usedb, _ = ar.ae.route_policy(clean, sb, 0, 0.25)
    L += ["", "R4 trên 400 câu sạch (chuyển 25% trước khi nghĩ): "
          f"bộ dò đúng {accp:.3f}, token {usedp:.3f}; hộp đen đúng {accb:.3f}, token {usedb:.3f} (tỉ lệ so với nghĩ hết)."]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
