"""Pre-registered scoring: does the pre-thinking probe complement a simple thinking-token cap on fresh questions under sampled decoding?
(docs/fresh_prereg.md). Written BEFORE run E11/thinking/SC1 exists. Run once:
python scripts/analyze_fresh.py -> results/thesis/tables/viega/fresh.md
Dry run (code check only): FRESH_DRYRUN=<out dir> uses E10 (MMMU-Pro) and E3 greedy (VMMU) as stand-in data with shuffled labels.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_early_stop as ae  # noqa: E402
import analyze_sampling as asm  # noqa: E402
from analyze_runaway import boot_auc_diff  # noqa: E402
from src.thesis import paths, stats  # noqa: E402

DRY = os.environ.get("FRESH_DRYRUN")
OUT = Path(DRY) / "fresh_DRYRUN.md" if DRY else paths.TABLES_DIR / "viega" / "fresh.md"
RUN_M = "E10/thinking/SC1" if DRY else "E11/thinking/SC1"
RUN_V = "E3/thinking/C0" if DRY else "E11/thinking/SC1"
NB = 2000
RNG = np.random.default_rng(2029)
K_PRE, X_MAIN = 0.10, 6000


def arrays(T):
    tok = np.array([it["tokens"] for it in T]); q = np.array([not it["wrong"] for it in T], float)
    g = np.array([bool(it["gem"]) for it in T], float)
    return tok, q, g


def hybrid(tok, q, g, score, X):
    """Route top K_PRE by loop score before thinking (0 tokens); others think up to X, unfinished -> Gemini (X tokens)."""
    n = len(tok); pre = np.zeros(n, bool); pre[np.argsort(-score, kind="stable")[:int(round(K_PRE * n))]] = True
    late = ~pre & (tok > X); call = pre | late
    return float(np.where(call, g, q).mean()), float(np.where(pre, 0, np.minimum(tok, X)).sum() / tok.sum()), int(call.sum())


def cap(tok, q, g, X):
    call = tok > X
    return float(np.where(call, g, q).mean()), float(np.minimum(tok, X).sum() / tok.sum()), int(call.sum())


def cap_matched(tok, q, g, m):
    """Token cap whose threshold X' gives (at most) m Gemini calls: X' = (m+1)-th largest token count."""
    s = np.sort(tok)[::-1]; X = s[m] if m < len(s) else 0.0
    return cap(tok, q, g, X) + (float(X),)


def f1(T, score, X):
    tok, q, g = arrays(T)
    ah, uh, mh = hybrid(tok, q, g, score, X); ac, uc, mc, Xc = cap_matched(tok, q, g, mh)
    dt, da = [], []
    for _ in range(NB):
        i = RNG.integers(0, len(T), len(T))
        a1, u1, m1 = hybrid(tok[i], q[i], g[i], score[i], X); a2, u2, _, _ = cap_matched(tok[i], q[i], g[i], m1)
        dt.append(u1 - u2); da.append(a1 - a2)
    dt, da = np.array(dt), np.array(da)
    return dict(ah=ah, uh=uh, mh=mh / len(T), ac=ac, uc=uc, mc=mc / len(T), Xc=Xc, dt=dt, da=da, p=float((dt >= 0).mean()))


def ci(d, pct=False):
    f = (lambda v: f"{v:+.1%}") if pct else (lambda v: f"{v:+.3f}")
    return f"[{f(np.percentile(d, 2.5))}; {f(np.percentile(d, 97.5))}]"


def main() -> None:
    ae._PRED = {r: ae.ap.preds(r) for r in ("E4/thinking/C0", "E1/thinking/C0", "E5/thinking/C0", "E3/thinking/C0", "E1F/thinking/C0")}
    ae.STATES = paths.RESULTS_DIR / "viega" / "probe" / "states_ckpt"
    base = ae.load_items()
    pilot = set(ae.ids_file("mmmu_pilot_ids.txt"))
    train = [it for it in base if (it["run"] == "E4/thinking/C0" and it["sid"] in pilot) or it["run"] in ("E1/thinking/C0", "E5/thinking/C0", "E1F/thinking/C0")]
    e4 = {it["sid"]: it for it in base if it["run"] == "E4/thinking/C0" and it["sid"] not in pilot}
    e3 = {it["sid"]: it for it in base if it["run"] == "E3/thinking/C0"}
    subjects = sorted({it["subject"] for it in train})
    old = set(asm.ae.ap.preds("E9/thinking/SC1")) | (set() if DRY else set(asm.ae.ap.preds("E10/thinking/SC1")))
    M = [it for it in asm.sampled(RUN_M, e4) if DRY or it["sid"] not in old]
    V = asm.sampled(RUN_V, e3)
    if DRY:
        sh = np.random.default_rng(11)
        for it in V:
            it["tokens"] = float(sh.choice([t["tokens"] for t in V])); it["loop"] = it["tokens"] >= ae.LOOP; it["wrong"] = bool(sh.random() < 0.4)
    pr_loop, li = ae.fit_probe(train, 0, "loop"); bb_loop = ae.fit_bb(train, 0, "loop", subjects)
    pr_wr, _ = ae.fit_probe(train, 0, "wrong"); bb_wr = ae.fit_bb(train, 0, "wrong", subjects)

    r1 = f1(M, pr_loop(M), X_MAIN)
    yM = np.array([it["loop"] for it in M], float); A2, B2, d2, p2 = boot_auc_diff(yM, pr_loop(M), bb_loop(M))
    yV = np.array([it["loop"] for it in V], float); A3, B3, d3, p3 = boot_auc_diff(yV, pr_loop(V), bb_loop(V))
    holm = stats.holm({"F1": r1["p"], "F2": p2, "F3": p3})
    ok1 = holm["F1"]["p_holm"] < 0.05 and np.percentile(r1["da"], 2.5) > -0.02
    v = lambda k, ok=None: "ĐẠT" if (holm[k]["p_holm"] < 0.05 if ok is None else ok) else "KHÔNG ĐẠT"

    L = ["# Bộ dò trước khi nghĩ bổ sung cho hạn token? Câu hỏi mới, lấy mẫu — kết quả đăng ký trước (docs/fresh_prereg.md)", "",
         f"MMMU-Pro mới: {len(M)} câu ({int(yM.sum())} lặp vòng). VMMU Kiểm tra: {len(V)} câu ({int(yV.sum())} lặp vòng). "
         f"Bộ dò mốc 0 học trên {len(train)} câu (nhãn tham lam), lớp {[6, 12, 16, 20, 24, 28, 32, 36][li]}.", "",
         "## Kiểm định (Holm cho 3)", "",
         "| | Bộ dò / Kết hợp | Hộp đen / Hạn token | Hiệu [KTC 95%] | p | p Holm | Kết luận |", "|---|---|---|---|---|---|---|",
         f"| F1: token đã dùng — Kết hợp(6.000) vs Hạn token cùng lượt gọi (X' = {r1['Xc']:.0f}; lượt gọi {r1['mh']:.1%} vs {r1['mc']:.1%}) | "
         f"{r1['uh']:.1%} | {r1['uc']:.1%} | {r1['uh'] - r1['uc']:+.1%} {ci(r1['dt'], True)} | {r1['p']:.4f} | {holm['F1']['p_holm']:.4f} | {v('F1', ok1)} |",
         f"| F1: độ chính xác (không kém quá 2 điểm) | {r1['ah']:.3f} | {r1['ac']:.3f} | {r1['ah'] - r1['ac']:+.3f} {ci(r1['da'])} | – | – | "
         f"{'cận dưới > −0,02' if np.percentile(r1['da'], 2.5) > -0.02 else 'cận dưới ≤ −0,02'} |",
         f"| F2: AUROC lặp vòng, MMMU-Pro mới | {A2:.3f} | {B2:.3f} | {A2 - B2:+.3f} {ci(d2)} | {p2:.4f} | {holm['F2']['p_holm']:.4f} | {v('F2')} |",
         f"| F3: AUROC lặp vòng, VMMU Kiểm tra | {A3:.3f} | {B3:.3f} | {A3 - B3:+.3f} {ci(d3)} | {p3:.4f} | {holm['F3']['p_holm']:.4f} | {v('F3')} |", ""]

    L += ["## Mô tả: đường chi phí — độ chính xác", "",
          "| Tập | Chính sách | Độ chính xác | Token đã dùng | Lượt gọi Gemini |", "|---|---|---|---|---|"]
    for name, T in (("MMMU-Pro mới", M), ("VMMU Kiểm tra", V)):
        tok, q, g = arrays(T); n = len(T)
        L.append(f"| {name} | Nghĩ hết | {q.mean():.3f} | 100% | 0% |")
        L.append(f"| {name} | Gemini mọi câu | {g.mean():.3f} | 0% | 100% |")
        for X in (4000, 6000, 8000):
            ah, uh, mh = hybrid(tok, q, g, pr_loop(T), X); ac, uc, mc = cap(tok, q, g, X); am, um, mm, Xm = cap_matched(tok, q, g, mh)
            aw, uw, mw = hybrid(tok, q, g, pr_wr(T), X)
            L += [f"| {name} | Hạn token {X} | {ac:.3f} | {uc:.1%} | {mc / n:.1%} |",
                  f"| {name} | Hạn token cùng lượt gọi Kết hợp({X}) (X' = {Xm:.0f}) | {am:.3f} | {um:.1%} | {mm / n:.1%} |",
                  f"| {name} | **Kết hợp({X})**: bộ dò lặp vòng 10% + hạn | {ah:.3f} | {uh:.1%} | {mh / n:.1%} |",
                  f"| {name} | Kết hợp({X}) dùng điểm *sai* | {aw:.3f} | {uw:.1%} | {mw / n:.1%} |"]
        a, u, _ = ae.route_policy(T, pr_wr(T), 0, 0.25); b, w, _ = ae.route_policy(T, bb_wr(T), 0, 0.25)
        L.append(f"| {name} | Chuyển 25% trước khi nghĩ: bộ dò / hộp đen | {a:.3f} / {b:.3f} | {u:.1%} / {w:.1%} | 25% |")
        if name == "VMMU Kiểm tra":
            r = f1(T, pr_loop(T), X_MAIN)
            L.append(f"| {name} | F1 (mô tả): hiệu token {r['uh'] - r['uc']:+.1%} {ci(r['dt'], True)}; hiệu độ chính xác {r['ah'] - r['ac']:+.3f} {ci(r['da'])} | | | |")
    L.append("")

    L += ["## Mô tả: lấy mẫu so với tham lam trên cùng câu", "", "| Tập | Lặp vòng tham lam → lấy mẫu | Độ chính xác tham lam → lấy mẫu |", "|---|---|---|"]
    for name, T in (("MMMU-Pro mới", M), ("VMMU Kiểm tra", V)):
        L.append(f"| {name} | {np.mean([it['g_loop'] for it in T]):.1%} → {np.mean([it['loop'] for it in T]):.1%} | "
                 f"{np.mean([not it['g_wrong'] for it in T]):.3f} → {np.mean([not it['wrong'] for it in T]):.3f} |")
    if not DRY:
        P = M + asm.sampled("E10/thinking/SC1", e4); tok, q, g = arrays(P)
        ah, uh, mh = hybrid(tok, q, g, pr_loop(P), X_MAIN); am, um, mm, Xm = cap_matched(tok, q, g, mh)
        L += ["", f"Gộp E10 + E11 MMMU-Pro ({len(P)} câu): Kết hợp(6.000) {ah:.3f} / {uh:.1%} token; Hạn token cùng lượt gọi {am:.3f} / {um:.1%}."]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
