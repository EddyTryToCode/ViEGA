"""Pre-registered scoring: does the frozen fp16-trained probe still work on states read from a 4-bit (NF4) model?
(docs/quant_prereg.md). Written BEFORE the 4-bit states exist. Run once:
python scripts/analyze_quant.py -> results/thesis/tables/viega/quant.md
Dry run (code check only): QUANT_DRYRUN=<out dir> uses the fp16 states plus Gaussian noise as stand-in 4-bit states.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_early_stop as ae  # noqa: E402
import analyze_fresh as af  # noqa: E402
import analyze_sampling as asm  # noqa: E402
from analyze_runaway import boot_auc_diff  # noqa: E402
from src.thesis import paths, stats  # noqa: E402

DRY = os.environ.get("QUANT_DRYRUN")
OUT = Path(DRY) / "quant_DRYRUN.md" if DRY else paths.TABLES_DIR / "viega" / "quant.md"
PROBE = paths.RESULTS_DIR / "viega" / "probe"
NB, MARGIN = 2000, 0.03
RNG = np.random.default_rng(2030)


def main() -> None:
    ae._PRED = {r: ae.ap.preds(r) for r in ("E4/thinking/C0", "E1/thinking/C0", "E5/thinking/C0", "E3/thinking/C0", "E1F/thinking/C0")}
    ae.STATES = PROBE / "states_ckpt"
    base = ae.load_items()
    pilot = set(ae.ids_file("mmmu_pilot_ids.txt"))
    train = [it for it in base if (it["run"] == "E4/thinking/C0" and it["sid"] in pilot) or it["run"] in ("E1/thinking/C0", "E5/thinking/C0", "E1F/thinking/C0")]
    subjects = sorted({it["subject"] for it in train})
    pr_loop, li = ae.fit_probe(train, 0, "loop"); bb_loop = ae.fit_bb(train, 0, "loop", subjects)
    fp = {(it["run"], it["sid"]): it for it in base if it["run"] in ("E4/thinking/C0", "E3/thinking/C0") and it["sid"] not in pilot}
    if DRY:
        sh = np.random.default_rng(5)
        q4 = {}
        for k, it in fp.items():
            c = dict(it); c["H"] = it["H"][:1] + sh.normal(0, 0.5 * it["H"][:1].std(), it["H"][:1].shape).astype(np.float32)
            c["ckpts"] = [0]; c["letters"] = it["letters"][:1]; q4[k] = c
    else:
        ae.STATES = PROBE / "states_q4"
        q4 = {(it["run"], it["sid"]): it for it in ae.load_items()}
    old = set(ae.ap.preds("E9/thinking/SC1")) | set(ae.ap.preds("E10/thinking/SC1"))
    sets = {}
    for name, run in (("MMMU-Pro mới", "E4/thinking/C0"), ("VMMU Kiểm tra", "E3/thinking/C0")):
        both = {s for (r, s) in q4 if r == run and (r, s) in fp}
        Tf = [it for it in asm.sampled("E11/thinking/SC1", {s: fp[(run, s)] for s in both}) if it["sid"] not in old]
        Tq = [it for it in asm.sampled("E11/thinking/SC1", {s: q4[(run, s)] for s in both}) if it["sid"] not in old]
        sets[name] = (Tf, Tq)

    Tf, Tq = sets["MMMU-Pro mới"]
    y = np.array([it["loop"] for it in Tq], float)
    sf, sq, sb = pr_loop(Tf), pr_loop(Tq), bb_loop(Tq)
    Af, Aq = roc_auc_score(y, sf), roc_auc_score(y, sq)
    d1 = []
    for _ in range(NB):
        i = RNG.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            d1.append(roc_auc_score(y[i], sq[i]) - roc_auc_score(y[i], sf[i]))
    d1 = np.array(d1); p1 = float((d1 <= -MARGIN).mean())
    _, B2, d2, p2 = boot_auc_diff(y, sq, sb)
    r3 = af.f1(Tq, sq, af.X_MAIN)
    holm = stats.holm({"L1": p1, "L2": p2, "L3": r3["p"]})
    ok1 = holm["L1"]["p_holm"] < 0.05
    ok3 = holm["L3"]["p_holm"] < 0.05 and np.percentile(r3["da"], 2.5) > -0.02
    v = lambda ok: "ĐẠT" if ok else "KHÔNG ĐẠT"

    L = ["# Bộ dò trên trạng thái 4-bit (NF4) — kết quả đăng ký trước (docs/quant_prereg.md)", "",
         f"MMMU-Pro mới: {len(Tq)} câu có cả hai trạng thái ({int(y.sum())} không hội tụ). VMMU: {len(sets['VMMU Kiểm tra'][1])} câu. "
         f"Bộ dò không hội tụ mốc 0 học trên {len(train)} câu (trạng thái fp16), lớp {[6, 12, 16, 20, 24, 28, 32, 36][li]}; không học lại.", "",
         "## Kiểm định (Holm cho 3)", "",
         "| | 4-bit | So sánh | Hiệu [KTC 95%] | p | p Holm | Kết luận |", "|---|---|---|---|---|---|---|",
         f"| L1: AUROC 4-bit so với fp16 (không kém quá {MARGIN}) | {Aq:.3f} | fp16 {Af:.3f} | {Aq - Af:+.3f} {af.ci(d1)} | {p1:.4f} | {holm['L1']['p_holm']:.4f} | {v(ok1)} |",
         f"| L2: AUROC bộ dò 4-bit so với hộp đen 4-bit | {Aq:.3f} | {B2:.3f} | {Aq - B2:+.3f} {af.ci(d2)} | {p2:.4f} | {holm['L2']['p_holm']:.4f} | {v(holm['L2']['p_holm'] < 0.05)} |",
         f"| L3: token — Kết hợp(6.000) điểm 4-bit vs Hạn token cùng lượt gọi (lượt gọi {r3['mh']:.1%}) | {r3['uh']:.1%} | {r3['uc']:.1%} | "
         f"{r3['uh'] - r3['uc']:+.1%} {af.ci(r3['dt'], True)} | {r3['p']:.4f} | {holm['L3']['p_holm']:.4f} | {v(ok3)} |",
         f"| L3: độ chính xác (không kém quá 2 điểm) | {r3['ah']:.3f} | {r3['ac']:.3f} | {r3['ah'] - r3['ac']:+.3f} {af.ci(r3['da'])} | – | – | "
         f"{'cận dưới > −0,02' if np.percentile(r3['da'], 2.5) > -0.02 else 'cận dưới ≤ −0,02'} |", ""]

    L += ["## Mô tả", "", "| Tập | AUROC fp16 | AUROC 4-bit | Hộp đen 4-bit | Trùng nhóm 10% bị chuyển | Kết hợp(6.000) 4-bit: token / độ chính xác | Hạn token cùng lượt gọi |",
          "|---|---|---|---|---|---|---|"]
    for name, (Tf, Tq) in sets.items():
        y = np.array([it["loop"] for it in Tq], float); sf, sq = pr_loop(Tf), pr_loop(Tq)
        k = int(round(0.1 * len(y))); top = lambda s: set(np.argsort(-s, kind="stable")[:k])
        tok, q, g = af.arrays(Tq); ah, uh, mh = af.hybrid(tok, q, g, sq, af.X_MAIN); am, um, mm, _ = af.cap_matched(tok, q, g, mh)
        L.append(f"| {name} | {roc_auc_score(y, sf):.3f} | {roc_auc_score(y, sq):.3f} | {roc_auc_score(y, bb_loop(Tq)):.3f} | "
                 f"{len(top(sf) & top(sq)) / max(1, k):.0%} | {uh:.1%} / {ah:.3f} | {um:.1%} / {am:.3f} |")
    Tf, Tq = sets["MMMU-Pro mới"]
    cos = [np.mean([float(a["H"][0, l] @ b["H"][0, l] / (np.linalg.norm(a["H"][0, l]) * np.linalg.norm(b["H"][0, l]) + 1e-9))
                    for a, b in zip(Tf, Tq)]) for l in range(Tf[0]["H"].shape[1])]
    L += ["", "Cosine trung bình giữa trạng thái 4-bit và fp16 (MMMU-Pro mới), theo lớp " +
          ", ".join(f"{n}: {c:.3f}" for n, c in zip([6, 12, 16, 20, 24, 28, 32, 36], cos)) + "."]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
