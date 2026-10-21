"""Pre-registered H2 / H2b on set H after the 19/10 Kaggle run of I1, I3, I4 (docs/analysis_plan_prereg.md).

H2  : matched vs mismatched recovery on the same baseline failures (cluster bootstrap over items, 10.000).
      Matched: INTEGRATION -> I3, VISUAL_EVIDENCE -> I4 (REASONING_CAPACITY -> I5 needs C5, never run).
      Candidates {I2, I3, I4, I5}; I5 as run = Thinking self-describes then answers without the image
      (tool model = thinking, not a strong text model) -> also reported without I5.
H2b : I2 vs I0 (retry = C0') and I2 vs I1, exact McNemar + Holm.
Primary analysis drops items whose ground truth is confirmed wrong (human-verified) or judged
AMBIGUOUS / ITEM_INVALID in the audit; sensitivity keeps all.
Also: recovery of each intervention vs retry, and harm on the 40 baseline-correct items (I3, I4, I5).

Run: python scripts/analyze_i134.py   -> results/thesis/tables/viega/interventions_i134.md
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import analysis, data, paths, stats  # noqa: E402
from src.thesis.runner import run_dir  # noqa: E402

AUDIT = paths.RESULTS_DIR / "tables" / "benchmark_audit"
OUT = paths.RESULTS_DIR / "tables" / "viega" / "interventions_i134.md"


def gt_excluded() -> set:
    with open(AUDIT / "human_verify_high_confidence.csv", encoding="utf-8-sig") as f:
        bad = {r["sample_id"] for r in csv.DictReader(f) if r["human_agrees"] == "Y"}
    with open(AUDIT / "gt_audit_both_wrong_claude.csv", encoding="utf-8-sig") as f:
        bad |= {r["sample_id"] for r in csv.DictReader(f) if r["verdict"] in ("AMBIGUOUS", "ITEM_INVALID")}
    return bad


def pct(x: float) -> str:
    return f"{100 * x:.1f}%".replace(".", ",")


def main() -> None:
    h = data.read_set("H")
    fail_ids = [r["sample_id"] for r in h if not r["baseline_correct"]]
    correct_ids = [r["sample_id"] for r in h if r["baseline_correct"]]
    outcomes = analysis.condition_outcomes([r["sample_id"] for r in h])
    families = analysis.attribute_frame(outcomes)
    interv = analysis.intervention_outcomes(fail_ids + correct_ids, i5_model="thinking")
    retry = outcomes["C0p"].map(lambda v: None if pd.isna(v) else bool(v))
    excl = gt_excluded()

    lines = ["# Can thiệp I1, I3, I4 trên tập Phát triển (chạy 19/10, Kaggle 2×T4, cùng cấu hình E2)", ""]
    lines.append(f"Câu sai của lần chạy gốc: {len(fail_ids)}; loại do đáp án chuẩn sai/mơ hồ/không hợp lệ: "
                 f"{len(set(fail_ids) & excl)}.")
    lines.append("")

    # recovery per intervention vs retry, on all 65 failures
    lines += ["## Hồi phục trên câu sai, so với chạy lại (McNemar chính xác)", "",
              "| Can thiệp | n | Đúng sau can thiệp | Chạy lại | +/− so với chạy lại | p |", "|---|---|---|---|---|---|"]
    wide = interv.pivot(index="sample_id", columns="intervention", values="correct")
    for name in ["I1", "I2", "I3", "I4", "I5"]:
        if name not in wide:
            continue
        s = wide[name].reindex(fail_ids).dropna()
        r0 = retry.reindex(s.index).dropna()
        s = s.reindex(r0.index)
        m = stats.mcnemar_exact(r0.astype(bool).tolist(), s.astype(bool).tolist())
        lines.append(f"| {name} | {len(s)} | {int(s.sum())} ({pct(s.mean())}) | {int(r0.sum())} ({pct(r0.mean())}) | "
                     f"+{m['b01']}/−{m['b10']} | {m['p_value']:.2f} |")
    lines.append("")

    # harm on baseline-correct items
    lines += ["## Gây hại trên câu vốn đúng (40 câu, cùng mẫu cố định)", "", "| Can thiệp | n | Còn đúng | Chạy lại còn đúng |", "|---|---|---|---|"]
    for name in ["I3", "I4", "I5"]:
        if name not in wide:
            continue
        s = wide[name].reindex(correct_ids).dropna()
        r0 = retry.reindex(s.index).dropna()
        lines.append(f"| {name} | {len(s)} | {int(s.sum())} ({pct(s.mean())}) | {int(r0.sum())}/{len(r0)} ({pct(r0.mean())}) |")
    lines.append("")

    # families on failures
    fam = families.reindex(fail_ids)
    lines += ["## Họ lỗi của 65 câu sai (quy tắc đăng ký trước)", "", "| Họ | n |", "|---|---|"]
    for f, n in fam.family.value_counts().items():
        lines.append(f"| {f} | {n} |")
    lines.append("")

    # H2
    lines += ["## H2: can thiệp khớp họ lỗi", "",
              "| Phân tích | Câu | Hồi phục khớp | Hồi phục không khớp | Δ [95% CI] | Đạt? |", "|---|---|---|---|---|---|"]
    for label, ids, cands in [("Chính (loại GT sai), {I2,I3,I4,I5}", set(fail_ids) - excl, ("I2", "I3", "I4", "I5")),
                              ("Độ nhạy: mọi câu", set(fail_ids), ("I2", "I3", "I4", "I5")),
                              ("Độ nhạy: không có I5", set(fail_ids) - excl, ("I2", "I3", "I4"))]:
        res = analysis.h2_contrast(families.loc[families.index.isin(ids)], interv[interv.sample_id.isin(ids)], candidates=cands)
        if "delta" not in res:
            lines.append(f"| {label} | – | – | – | {res.get('note')} | – |")
            continue
        d, rm, rn = res["delta"], res["recovery_matched"], res["recovery_mismatched"]
        lines.append(f"| {label} | {res['n_items']} | {rm['k']}/{rm['n']} ({pct(rm['rate'])}) | {rn['k']}/{rn['n']} ({pct(rn['rate'])}) | "
                     f"{d['estimate']:+.3f} [{d['ci_low']:+.3f}; {d['ci_high']:+.3f}] | {'có' if res['h2_supported'] else 'không'} |")
    lines.append("")

    # H2b
    lines += ["## H2b: Khung lập luận (I2) so với chạy lại (I0) và nhắc chốt đáp án (I1)", "",
              "| So sánh | n | I2 | Đối chứng | +/− | p | p Holm |", "|---|---|---|---|---|---|---|"]
    for label, ids in [("chính", set(fail_ids) - excl), ("mọi câu", set(fail_ids))]:
        sub = interv[interv.sample_id.isin(ids) & interv.intervention.isin(["I1", "I2"])]
        res = analysis.h2b_p2_ablation(sub, retry)
        for k in ("I2_vs_I0", "I2_vs_I1"):
            r = res[k]
            other = k.split("_vs_")[1]
            lines.append(f"| {k} ({label}) | {r['n']} | {pct(r['acc_I2'])} | {pct(r['acc_' + other])} | +{r['b01']}/−{r['b10']} | "
                         f"{r['p_value']:.2f} | {res['holm'][k]['p_holm']:.2f} |")
    lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
