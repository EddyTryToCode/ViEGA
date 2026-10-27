"""Pre-registered scoring: is runaway reasoning predictable before thinking, on a new model / instruction / sampling?
(docs/runaway_prereg.md). Written BEFORE the E7 states exist and before any loop analysis of E7/E8/E9. Run once:
python scripts/analyze_runaway.py -> results/thesis/tables/viega/runaway.md
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_early_stop as ae  # noqa: E402
from src.thesis import data, paths, stats  # noqa: E402

PROBE = paths.RESULTS_DIR / "viega" / "probe"
OUT = paths.TABLES_DIR / "viega" / "runaway.md"
# Dry run (code check only): RUNAWAY_DRYRUN=<dir of fake E7 states> shuffles every label, writes to the scratch dir instead.
import os  # noqa: E402
DRY = os.environ.get("RUNAWAY_DRYRUN")
if DRY:
    OUT = Path(DRY) / "runaway_DRYRUN.md"
SHUF = np.random.default_rng(99)


def shuffle_labels(rows, keys=("loop", "wrong")):
    if DRY:
        for k in keys:
            v = [r[k] for r in rows]; SHUF.shuffle(v)
            for r, x in zip(rows, v):
                r[k] = x
    return rows
LOOP = ae.LOOP
NB = 2000
RNG = np.random.default_rng(2027)
SC_RUNS = ["E9/thinking/SC1", "E9/thinking/SC2", "E9/thinking/SC3", "E9/thinking/SC4"]


def boot_auc_diff(y, a, b, groups=None):
    """One-sided p for AUROC(a) > AUROC(b); bootstrap over items (or over groups = clusters)."""
    y, a, b = map(np.asarray, (y, a, b))
    if groups is None:
        groups = np.arange(len(y))
    ug = np.unique(groups); members = {g: np.where(groups == g)[0] for g in ug}
    d = []
    for _ in range(NB):
        idx = np.concatenate([members[g] for g in RNG.choice(ug, len(ug))])
        if 0 < y[idx].sum() < len(idx):
            d.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    d = np.array(d)
    return roc_auc_score(y, a), roc_auc_score(y, b), d, float((d <= 0).mean())


def fmt_auc(name, aa, bb, d, p, ph, n, npos):
    return (f"| {name} (n = {n}, lặp vòng {npos}) | {aa:.3f} | {bb:.3f} | {aa - bb:+.3f} [{np.percentile(d, 2.5):+.3f}; "
            f"{np.percentile(d, 97.5):+.3f}] | {p:.4f} | {ph:.4f} | {'ĐẠT' if ph < 0.05 else 'KHÔNG ĐẠT'} |")


# ---------------- R1: Qwen3-VL-4B (E8), existing `pre` states ----------------
def r1_4b():
    run = "E8/thinking4b/C0"
    recs = ae.ap.preds(run)
    lp = json.load(open(PROBE / "lp_4b.json"))
    pilot = set(ae.ids_file("mmmu_pilot_ids.txt"))
    gem = {s: data.as_bool(r["is_correct"]) for s, r in ae.ap.preds("E4/gemini_flash/C0").items()}
    rows = []
    for f in sorted((PROBE / "states_4b" / run.replace("/", "__")).glob("*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"])); s = m["sid"]; r = recs[s]
        ct = float(m.get("llama_completion_tokens") or r.get("completion_tokens") or 0)
        pd = lp.get(s, {}).get("p_direct")
        rows.append({"sid": s, "X": z["H"][0].astype(np.float32), "loop": ct >= LOOP, "wrong": not data.as_bool(r["is_correct"]),
                     "tokens": ct, "subject": r.get("subject"), "pt": float(r.get("prompt_tokens") or m.get("llama_prompt_tokens") or 0),
                     "pd": pd, "gem": gem.get(s), "train": s in pilot})
    shuffle_labels(rows)
    tr = [x for x in rows if x["train"]]; te = [x for x in rows if not x["train"]]
    subj = sorted({x["subject"] for x in tr})
    pd_fill = float(np.median([x["pd"] for x in tr if x["pd"] is not None]))
    bbf = lambda xs: np.array([[math.log1p(x["pt"]), x["pd"] if x["pd"] is not None else pd_fill] + [float(x["subject"] == s) for s in subj] for x in xs])
    out = {"n_train": len(tr), "n_test": len(te), "pd_missing": sum(x["pd"] is None for x in rows)}
    for tgt in ("loop", "wrong"):
        ytr = np.array([x[tgt] for x in tr], float); yte = np.array([x[tgt] for x in te], float)
        nl = tr[0]["X"].shape[0]
        li = ae.pick_layer([np.stack([x["X"][l] for x in tr]) for l in range(nl)], ytr)
        pm = make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=5000)).fit(np.stack([x["X"][li] for x in tr]), ytr)
        bm = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(bbf(tr), ytr)
        a = pm.predict_proba(np.stack([x["X"][li] for x in te]))[:, 1]; b = bm.predict_proba(bbf(te))[:, 1]
        out[tgt] = (yte, a, b, li)
    return te, out


# ---------------- 8B probe at c = 0, trained on the early_stop learning set ----------------
def load_8b():
    ae._PRED = {r: ae.ap.preds(r) for r in ("E4/thinking/C0", "E1/thinking/C0", "E5/thinking/C0", "E3/thinking/C0", "E1F/thinking/C0", "E7/thinking/EN")}
    ae.STATES = PROBE / "states_ckpt"
    base = ae.load_items()
    ae.STATES = Path(DRY) if DRY else PROBE / "states_runaway"
    e7 = ae.load_items()
    shuffle_labels(base); shuffle_labels(e7)
    pilot = set(ae.ids_file("mmmu_pilot_ids.txt"))
    train = [it for it in base if (it["run"] == "E4/thinking/C0" and it["sid"] in pilot) or it["run"] in ("E1/thinking/C0", "E5/thinking/C0", "E1F/thinking/C0")]
    e4 = {it["sid"]: it for it in base if it["run"] == "E4/thinking/C0"}
    return train, e7, e4


def main() -> None:
    L = ["# Lời giải chạy mất kiểm soát đoán được trước khi nghĩ? — kết quả đăng ký trước (docs/runaway_prereg.md)", ""]
    te4, o4 = r1_4b()
    train, e7, e4 = load_8b()
    subjects = sorted({it["subject"] for it in train})
    L.append(f"Học (8B): {len(train)} câu. E7 (lời dặn tiếng Anh): {len(e7)} câu. 4B: học {o4['n_train']}, kiểm tra {o4['n_test']} "
             f"(thiếu p_direct: {o4['pd_missing']}).")
    L.append("")

    # R1
    y1, a1, b1, li1 = o4["loop"]
    A1, B1, d1, p1 = boot_auc_diff(y1, a1, b1)
    # R2
    pr_loop, li2 = ae.fit_probe(train, 0, "loop"); bb_loop = ae.fit_bb(train, 0, "loop", subjects)
    y2 = np.array([it["loop"] for it in e7], float); a2, b2 = pr_loop(e7), bb_loop(e7)
    A2, B2, d2, p2 = boot_auc_diff(y2, a2, b2)
    # R3: E9 sampled traces, item states = E4 c = 0 states (same prompt)
    ys, as_, bs, gs = [], [], [], []
    sc_tab = {}
    for run in SC_RUNS:
        for s, r in ae.ap.preds(run).items():
            if s not in e4:
                continue
            lab = float(r.get("completion_tokens") or 0) >= LOOP
            sc_tab.setdefault(s, []).append(bool(SHUF.integers(2)) if DRY else lab)
    sids = sorted(sc_tab)
    sa, sb = dict(zip(sids, pr_loop([e4[s] for s in sids]))), dict(zip(sids, bb_loop([e4[s] for s in sids])))
    for gi, s in enumerate(sids):
        for lab in sc_tab[s]:
            ys.append(float(lab)); as_.append(sa[s]); bs.append(sb[s]); gs.append(gi)
    A3, B3, d3, p3 = boot_auc_diff(np.array(ys), np.array(as_), np.array(bs), np.array(gs))
    # R4: route at c = 0 on E7, 25% Gemini calls, P(wrong) ranking
    pr_wr, li4 = ae.fit_probe(train, 0, "wrong"); bb_wr = ae.fit_bb(train, 0, "wrong", subjects)
    sp, sb4 = pr_wr(e7), bb_wr(e7)
    accp, usedp, _ = ae.route_policy(e7, sp, 0, 0.25); accb, usedb, _ = ae.route_policy(e7, sb4, 0, 0.25)
    dt, da = [], []
    for _ in range(NB):
        i = RNG.integers(0, len(e7), len(e7)); sub = [e7[j] for j in i]
        ap_, up, _ = ae.route_policy(sub, sp[i], 0, 0.25); ab, ub, _ = ae.route_policy(sub, sb4[i], 0, 0.25)
        dt.append(up - ub); da.append(ap_ - ab)
    dt, da = np.array(dt), np.array(da)
    p4 = float((dt >= 0).mean())
    holm = stats.holm({"R1": p1, "R2": p2, "R3": p3, "R4": p4})
    ni4 = float(np.percentile(da, 2.5)) > -0.02

    L += ["## Giả thuyết (Holm cho 4) — AUROC đoán lặp vòng trước khi nghĩ", "",
          "| Giả thuyết | Bộ dò | Hộp đen | Hiệu [KTC 95%] | p | p Holm | Kết luận |", "|---|---|---|---|---|---|---|",
          fmt_auc(f"R1: Qwen3-VL-4B, 400 câu `LM` (lớp {[6, 12, 16, 20, 24, 28, 32, 36][li1]})", A1, B1, d1, p1, holm["R1"]["p_holm"], len(y1), int(y1.sum())),
          fmt_auc(f"R2: 8B, lời dặn tiếng Anh E7 (lớp {[6, 12, 16, 20, 24, 28, 32, 36][li2]})", A2, B2, d2, p2, holm["R2"]["p_holm"], len(y2), int(y2.sum())),
          fmt_auc(f"R3: 8B, mẫu ngẫu nhiên E9 ({len(sids)} câu, cặp câu–mẫu)", A3, B3, d3, p3, holm["R3"]["p_holm"], len(ys), int(sum(ys))),
          "",
          "## R4 — chuyển ngay trước khi nghĩ, 25% lượt gọi Gemini, E7", "",
          "| | Bộ dò | Hộp đen | Hiệu [KTC 95%] | p Holm | Kết luận |", "|---|---|---|---|---|---|",
          f"| Token suy nghĩ còn dùng | {usedp:.1%} | {usedb:.1%} | {usedp - usedb:+.1%} [{np.percentile(dt, 2.5):+.1%}; {np.percentile(dt, 97.5):+.1%}] | "
          f"{holm['R4']['p_holm']:.4f} | {'ĐẠT' if holm['R4']['p_holm'] < 0.05 and ni4 else 'KHÔNG ĐẠT'} |",
          f"| Độ chính xác (không kém quá 2 điểm) | {accp:.3f} | {accb:.3f} | {accp - accb:+.3f} [{np.percentile(da, 2.5):+.3f}; {np.percentile(da, 97.5):+.3f}] | – | "
          f"{'đạt' if ni4 else 'không đạt'} |", ""]
    q = np.array([not it["wrong"] for it in e7], float); g = np.array([bool(it["gem"]) for it in e7], float); tok = np.array([it["tokens"] for it in e7])
    k = int(round(0.25 * len(e7))); o = np.argsort(-tok, kind="stable")[:k]; sel = np.zeros(len(e7), bool); sel[o] = True
    L.append(f"Đối chứng E7: Qwen nghĩ hết {q.mean():.3f}; Gemini {g.mean():.3f}; nghĩ hết rồi chuyển 25% câu dài nhất {np.where(sel, g, q).mean():.3f} "
             f"(token suy nghĩ 100%, cộng lượt gọi). Tỉ lệ lặp vòng E7 {y2.mean():.1%}.")
    L.append("")

    # ---- descriptive ----
    L += ["## Mô tả (không phải giả thuyết)", ""]
    fr = np.array([np.mean(v) for v in sc_tab.values()])
    c0 = [e4[s]["loop"] for s in sids]
    L.append(f"- E9 ({len(sids)} câu, {len(ys)} mẫu): lặp ở mọi mẫu {np.mean(fr == 1):.1%}, không mẫu nào {np.mean(fr == 0):.1%}, lẫn lộn {np.mean((fr > 0) & (fr < 1)):.1%}. "
             f"Câu lặp ở lần chạy tham lam (E4): {np.mean(c0):.1%}; trong số đó lặp ở ≥ 1 mẫu: "
             f"{np.mean([fr[i] > 0 for i in range(len(sids)) if c0[i]]) if any(c0) else float('nan'):.1%}.")
    yw, aw, bw, liw = o4["wrong"]
    L.append(f"- 4B đoán *sai*: bộ dò {roc_auc_score(yw, aw):.3f} vs hộp đen {roc_auc_score(yw, bw):.3f}. Tỉ lệ lặp vòng 4B (kiểm tra) {y1.mean():.1%}.")
    yw7 = np.array([it["wrong"] for it in e7], float)
    L.append(f"- E7 đoán *sai*: bộ dò {roc_auc_score(yw7, sp):.3f} vs hộp đen {roc_auc_score(yw7, sb4):.3f}.")
    # R4 on 4B
    gm = np.array([x["gem"] is not None for x in te4])
    if gm.all():
        n = len(te4); kk = int(round(0.25 * n)); q4 = np.array([not x["wrong"] for x in te4], float); g4 = np.array([bool(x["gem"]) for x in te4], float)
        t4 = np.array([x["tokens"] for x in te4]); _, a_w, b_w, _ = o4["wrong"]
        for name, sc in (("bộ dò", a_w), ("hộp đen", b_w)):
            s_ = np.zeros(n, bool); s_[np.argsort(-sc, kind="stable")[:kk]] = True
            L.append(f"- 4B, chuyển 25% trước khi nghĩ theo {name}: độ chính xác {np.where(s_, g4, q4).mean():.3f}, token {t4[~s_].sum() / t4.sum():.1%} "
                     f"(4B nghĩ hết {q4.mean():.3f}).")
    # E7 by checkpoint
    L += ["", "| E7, mốc | còn chạy | lặp vòng: bộ dò | lặp vòng: hộp đen | ép trả lời đúng |", "|---|---|---|---|---|"]
    for c in ae.CKPTS:
        run = [it for it in e7 if c in it["ckpts"] and (c == 0 or c < it["n_reason"])]
        yy = np.array([it["loop"] for it in run], float)
        if len(run) < 20 or not 0 < yy.sum() < len(yy):
            continue
        pp, _ = ae.fit_probe(train, c, "loop"); bb = ae.fit_bb(train, c, "loop", subjects)
        fcs = [ae.forced_correct(it, it["ckpts"].index(c)) for it in run]
        fcs = [x[0] for x in fcs if x is not None]
        L.append(f"| {c} | {len(run)} | {roc_auc_score(yy, pp(run)):.3f} | {roc_auc_score(yy, bb(run)):.3f} | {np.mean(fcs):.3f} |")
    L.append("")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
