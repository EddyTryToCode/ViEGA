"""Which diagnosed error families do the reliability signals catch? Links the two halves of the thesis title. Descriptive, development data only: annotated items of VMMU H.
Every H item is scored by models fitted on MMMU-Pro pilot + VMMU H + X minus all items of its exam (5 folds by exam). A signal "catches" an item when its risk is in the top 30% of H.
Controls: catch rate among all correct and all wrong H items under the same cut-off.
python scripts/explore_diagnosis_link_31_10.py -> results/thesis/tables/viega/diagnosis_link_31_10.md
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from transformers import AutoTokenizer

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_prereg_01_11 as P  # noqa: E402
from src.thesis import data, paths  # noqa: E402

out = P.out
key = lambda s: re.match(r"^(.+?_page_\d+)", s)[1]


def main():
    tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking", local_files_only=True)
    gm, gv = P.ap.preds("E4/gemini_flash/C0"), P.vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")
    lab = {key(l["sample_id"]): l["family"] for l in csv.DictReader(open(paths.RESULTS_DIR / "labels/annotation_final_v2.csv", encoding="utf-8-sig")) if l["in_primary"] == "True"}
    pilot = P.ap.ids_file("mmmu_pilot_ids.txt"); H = [r["sample_id"] for r in data.read_set("H")]; X = [r["sample_id"] for r in data.read_set("X")]
    rm, rh, rx = P.load_rows("E4/thinking/C0", pilot, gm, tk, "M"), P.load_rows("E1/thinking/C0", H, gv, tk, "H"), P.load_rows("E5/thinking/C0", X, gv, tk, "X")
    te = P.arrays(rh); ex = np.array([P.exam(s) for s in te["sid"]]); keys = (("pre", "Dò-trước"), ("end", "Dò-sau"), ("c1", "Dò-trước + entropy"), ("len", "Chỉ số token"))
    S = {k: np.zeros(len(ex)) for k, _ in keys}; gid = np.unique(ex, return_inverse=True)[1]; hrow = {r["sid"]: r for r in rh}
    for _, va in GroupKFold(5).split(ex, groups=np.random.default_rng(3407).permutation(gid.max() + 1)[gid]):
        hide = set(ex[va]); tr = P.arrays([r for r in rm + rh + rx if P.exam(r["sid"]) not in hide]); sub = {k: (v[va] if isinstance(v, np.ndarray) else v) for k, v in te.items()}; Sf = P.frozen(tr, sub)
        for k, _n in keys:
            S[k][va] = Sf[k]
    fam = np.array([lab.get(key(s), "") for s in te["sid"]]); y = te["y"]; cut = {k: np.quantile(S[k], .7) for k, _ in keys}
    out("# Tín hiệu bắt được loại lỗi nào (thăm dò, chỉ dữ liệu phát triển)"); out()
    out(f"{len(y)} câu VMMU Phát triển, {(fam != '').sum()} câu có nhãn lỗi. Bắt được: rủi ro nằm trong 30% cao nhất. Học loại trừ câu cùng đề."); out()
    out("AUROC: " + "; ".join(f"{n} {P.auc(y, S[k]):.3f}" for k, n in keys) + "."); out()
    out("| Nhóm | Số câu | " + " | ".join(n for _, n in keys) + " |"); out("|---|---|---|---|---|---|")
    for name, m in (("Đối chứng: mọi câu đúng", y == 0), ("Đối chứng: mọi câu sai", y == 1)):
        out(f"| {name} | {m.sum()} | " + " | ".join(f"{(S[k][m] >= cut[k]).mean():.2f}" for k, _ in keys) + " |")
    for f in sorted(set(fam) - {""}, key=lambda x: -(fam == x).sum()):
        m = fam == f
        out(f"| {f} | {m.sum()} | " + " | ".join(f"{(S[k][m] >= cut[k]).mean():.2f}" for k, _ in keys) + " |")
    out()
    (paths.TABLES_DIR / "viega" / "diagnosis_link_31_10.md").write_text("\n".join(P.L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
