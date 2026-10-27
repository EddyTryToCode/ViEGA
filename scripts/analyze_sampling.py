"""Pre-registered scoring: do loops survive the recommended sampled decoding, and does the pre-thinking probe still find them?
(docs/sampling_prereg.md). Written BEFORE run E10/thinking/SC1 exists. Run once:
python scripts/analyze_sampling.py -> results/thesis/tables/viega/sampling.md
Dry run (code check only): SAMPLING_DRYRUN=<out dir> uses E9 SC1 as stand-in data with shuffled labels.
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
from analyze_runaway import boot_auc_diff  # noqa: E402
from src.thesis import data, paths, stats  # noqa: E402

DRY = os.environ.get("SAMPLING_DRYRUN")
OUT = Path(DRY) / "sampling_DRYRUN.md" if DRY else paths.TABLES_DIR / "viega" / "sampling.md"
RUN = "E9/thinking/SC1" if DRY else "E10/thinking/SC1"
NB = 2000
RNG = np.random.default_rng(2028)


def sampled(run, e4):
    """Copies of the E4 (greedy) items carrying the sampled outcome; state at c = 0 is the same (same prompt)."""
    out = []
    for s, r in ae.ap.preds(run).items():
        if s not in e4:
            continue
        it = dict(e4[s])
        it["g_wrong"], it["g_tokens"], it["g_loop"] = it["wrong"], it["tokens"], it["loop"]
        it["tokens"] = float(r.get("completion_tokens") or 0)
        it["wrong"] = not data.as_bool(r["is_correct"]); it["loop"] = it["tokens"] >= ae.LOOP
        it["n_reason"] = max(1, it["tokens"])
        out.append(it)
    if DRY:
        sh = np.random.default_rng(7)
        for k in ("loop", "wrong"):
            v = [it[k] for it in out]; sh.shuffle(v)
            for it, x in zip(out, v):
                it[k] = x
    return out


def main() -> None:
    ae._PRED = {r: ae.ap.preds(r) for r in ("E4/thinking/C0", "E1/thinking/C0", "E5/thinking/C0", "E3/thinking/C0", "E1F/thinking/C0")}
    ae.STATES = paths.RESULTS_DIR / "viega" / "probe" / "states_ckpt"
    base = ae.load_items()
    pilot = set(ae.ids_file("mmmu_pilot_ids.txt"))
    train = [it for it in base if (it["run"] == "E4/thinking/C0" and it["sid"] in pilot) or it["run"] in ("E1/thinking/C0", "E5/thinking/C0", "E1F/thinking/C0")]
    e4 = {it["sid"]: it for it in base if it["run"] == "E4/thinking/C0" and it["sid"] not in pilot}
    subjects = sorted({it["subject"] for it in train})
    new = sampled(RUN, e4)
    pr_loop, li = ae.fit_probe(train, 0, "loop"); bb_loop = ae.fit_bb(train, 0, "loop", subjects)
    pr_wr, _ = ae.fit_probe(train, 0, "wrong"); bb_wr = ae.fit_bb(train, 0, "wrong", subjects)

    # Q1
    y = np.array([it["loop"] for it in new], float); a, b = pr_loop(new), bb_loop(new)
    A, B, d1, p1 = boot_auc_diff(y, a, b)
    # Q2
    sp, sb = pr_wr(new), bb_wr(new)
    accp, usedp, _ = ae.route_policy(new, sp, 0, 0.25); accb, usedb, _ = ae.route_policy(new, sb, 0, 0.25)
    dt, da = [], []
    for _ in range(NB):
        i = RNG.integers(0, len(new), len(new)); sub = [new[j] for j in i]
        x1, u1, _ = ae.route_policy(sub, sp[i], 0, 0.25); x2, u2, _ = ae.route_policy(sub, sb[i], 0, 0.25)
        dt.append(u1 - u2); da.append(x1 - x2)
    dt, da = np.array(dt), np.array(da); p2 = float((dt >= 0).mean())
    holm = stats.holm({"Q1": p1, "Q2": p2})

    L = ["# Lặp vòng dưới giải mã lấy mẫu (nhiệt độ 0,6) — kết quả đăng ký trước (docs/sampling_prereg.md)", "",
         f"Run {RUN}: {len(new)} câu (MMMU-Pro `LM`, ngoài E9). Bộ dò mốc 0 học trên {len(train)} câu (nhãn tham lam), lớp {[6, 12, 16, 20, 24, 28, 32, 36][li]}.", "",
         "## Kiểm định (Holm cho 2)", "", "| | Bộ dò | Hộp đen | Hiệu [KTC 95%] | p | p Holm | Kết luận |", "|---|---|---|---|---|---|---|",
         f"| Q1: AUROC đoán lặp vòng dưới lấy mẫu ({int(y.sum())} câu lặp) | {A:.3f} | {B:.3f} | {A - B:+.3f} [{np.percentile(d1, 2.5):+.3f}; {np.percentile(d1, 97.5):+.3f}] | "
         f"{p1:.4f} | {holm['Q1']['p_holm']:.4f} | {'ĐẠT' if holm['Q1']['p_holm'] < 0.05 else 'KHÔNG ĐẠT'} |",
         f"| Q2: token suy nghĩ còn dùng khi chuyển 25% trước khi nghĩ | {usedp:.1%} | {usedb:.1%} | {usedp - usedb:+.1%} [{np.percentile(dt, 2.5):+.1%}; {np.percentile(dt, 97.5):+.1%}] | "
         f"{p2:.4f} | {holm['Q2']['p_holm']:.4f} | {'ĐẠT' if holm['Q2']['p_holm'] < 0.05 else 'KHÔNG ĐẠT'} |",
         f"| Q2: độ chính xác (báo kèm) | {accp:.3f} | {accb:.3f} | {accp - accb:+.3f} [{np.percentile(da, 2.5):+.3f}; {np.percentile(da, 97.5):+.3f}] | – | – | – |", ""]

    # descriptive: sampled vs greedy on the same items
    gl = np.array([it["g_loop"] for it in new], float); gt = np.array([it["g_tokens"] for it in new]); st = np.array([it["tokens"] for it in new])
    gc = np.array([not it["g_wrong"] for it in new], float); sc = np.array([not it["wrong"] for it in new], float)
    dd = np.array([(sc[i] - gc[i]).mean() for i in [RNG.integers(0, len(new), len(new)) for _ in range(NB)]])
    L += ["## Mô tả: lấy mẫu so với tham lam trên cùng câu", "", "| | Tham lam | Lấy mẫu |", "|---|---|---|",
          f"| Tỉ lệ lặp vòng | {gl.mean():.1%} | {y.mean():.1%} |",
          f"| Phần token suy nghĩ của câu lặp | {gt[gl == 1].sum() / gt.sum():.1%} | {st[y == 1].sum() / st.sum():.1%} |",
          f"| Token trung bình mỗi câu | {gt.mean():.0f} | {st.mean():.0f} |",
          f"| Độ chính xác | {gc.mean():.3f} | {sc.mean():.3f} |", "",
          f"Độ chính xác lấy mẫu − tham lam: {sc.mean() - gc.mean():+.3f} [{np.percentile(dd, 2.5):+.3f}; {np.percentile(dd, 97.5):+.3f}]. "
          f"Câu lặp khi tham lam còn lặp khi lấy mẫu: {(y[gl == 1]).mean() if gl.sum() else float('nan'):.1%}; câu không lặp khi tham lam nhưng lặp khi lấy mẫu: "
          f"{(y[gl == 0]).mean():.1%}.", ""]
    if not DRY:
        e9 = sampled("E9/thinking/SC1", e4)
        pool = new + [it for it in e9 if it["sid"] not in {x["sid"] for x in new}]
        yp = np.array([it["loop"] for it in pool], float)
        L.append(f"Gộp với E9 SC1 ({len(pool)} câu, {int(yp.sum())} câu lặp): AUROC bộ dò {roc_auc_score(yp, pr_loop(pool)):.3f} vs hộp đen {roc_auc_score(yp, bb_loop(pool)):.3f}.")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
