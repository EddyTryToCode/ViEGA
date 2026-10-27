"""Pre-registered scoring of early stopping / routing from mid-trace signals (docs/early_stop_prereg.md).
Written BEFORE the checkpoint states exist. Run once: python scripts/analyze_early_stop.py [states_dir]
-> results/thesis/tables/viega/early_stop.md
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_probe as ap  # noqa: E402
from src.thesis import data, paths, stats  # noqa: E402

STATES = Path(sys.argv[1]) if len(sys.argv) > 1 else paths.RESULTS_DIR / "viega" / "probe" / "states_ckpt"
OLD = paths.RESULTS_DIR / "viega" / "probe" / "states"  # per-token features of the full traces (tok arrays)
OUT = paths.TABLES_DIR / "viega" / "early_stop.md"
CKPTS = [0, 256, 512, 1024, 2048]
LOOP = 11900
RNG = np.random.default_rng(2026)
NB = 2000
REPEAT = re.compile(r"\b(Wait|wait|Hmm|hmm|Alternatively|alternatively|Let me|let me)\b")
SUBJ = None


def ids_file(name):
    return [l.strip() for l in open(paths.RESULTS_DIR / "viega" / "logprob_pilot" / name) if l.strip()]


def load_items():
    from transformers import AutoTokenizer
    tokz = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking")
    gem_v = {}
    for line in open(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl", encoding="utf-8"):
        r = json.loads(line); gem_v[r["sample_id"]] = bool(r["is_correct"])
    gem_m = {s: data.as_bool(r["is_correct"]) for s, r in ap.preds("E4/gemini_flash/C0").items()}
    items = []
    for f in sorted(STATES.glob("*/*.npz")):
        z = np.load(f)
        meta = json.loads(str(z["meta"])); letters = json.loads(str(z["letters"]))
        run = meta["run"]; s = meta["sid"]
        rec = ap.preds(run)[s] if run not in _PRED else _PRED[run][s]
        old = OLD / run.replace("/", "__") / f"{s}.npz"
        tok = np.load(old)["tok"].astype(np.float32) if old.exists() else None
        text = rec.get("reasoning_content") or ""
        rids = tokz(text, add_special_tokens=False)["input_ids"]
        items.append({"sid": s, "run": run, "H": z["H"].astype(np.float32), "ckpts": meta["ckpts"], "letters": letters,
                      "n_reason": meta["n_reason_hf"], "wrong": not meta["correct"], "loop": float(meta["completion_tokens"] or 0) >= LOOP,
                      "tokens": float(meta["completion_tokens"] or 0), "gt": str(meta["ground_truth"]).replace(",", "").replace(" ", "").upper(),
                      "gem": gem_m.get(s) if s.startswith("MMMUPro_") else gem_v.get(s), "tok": tok, "rids": rids, "tokz": tokz,
                      "subject": rec.get("subject"), "prompt_tokens": float(rec.get("prompt_tokens") or 0)})
    return items


_PRED = {}


def forced_correct(it, k):
    gt = it["gt"]
    if len(gt) != 1:
        return None
    alpha = "123456789" if gt.isdigit() else "ABCDEFGHIJ"
    p = it["letters"][k]
    best = max(alpha, key=lambda ch: p.get(ch, 0.0))
    return best == gt, max(p.get(ch, 0.0) for ch in alpha)


def bb_features(it, c, subjects):
    k = it["ckpts"].index(c) if c in it["ckpts"] else None
    finished = float(c >= it["n_reason"])
    tok = it["tok"]
    if tok is not None and c > 0:
        t = tok[:c]
        ent = float(t[:, 1].mean()); conf = t[:, 4]
        w = min(128, len(conf))
        low = float(np.convolve(conf, np.ones(w) / w, mode="valid").min()) if w > 0 else 0.0
    else:
        ent, low = 0.0, 0.0
    txt = it["tokz"].decode(it["rids"][:c]) if c > 0 else ""
    rep = len(REPEAT.findall(txt))
    fc = forced_correct(it, k) if k is not None else None
    fconf = fc[1] if fc else 0.0
    onehot = [float(it["subject"] == s) for s in subjects]
    return [finished, ent, low, math.log1p(rep), fconf, math.log1p(it["prompt_tokens"])] + onehot


def state(it, c, layer_idx):
    return it["H"][it["ckpts"].index(c), layer_idx]


def pick_layer(X_by_layer, y):
    best, bl = -1, 0
    for li, X in enumerate(X_by_layer):
        sc = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=5000)).fit(X[tr], y[tr])
            sc.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
        if np.mean(sc) > best:
            best, bl = float(np.mean(sc)), li
    return bl


def fit_probe(train, c, target):
    tr = [it for it in train if c in it["ckpts"]]
    y = np.array([it[target] for it in tr], float)
    nl = tr[0]["H"].shape[1]
    li = pick_layer([np.stack([state(it, c, l) for it in tr]) for l in range(nl)], y)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=5000)).fit(np.stack([state(it, c, li) for it in tr]), y)
    return lambda its: m.predict_proba(np.stack([state(it, c, li) for it in its]))[:, 1], li


def fit_bb(train, c, target, subjects):
    tr = [it for it in train if c in it["ckpts"] or c >= it["n_reason"]]
    y = np.array([it[target] for it in tr], float)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(np.array([bb_features(it, c, subjects) for it in tr]), y)
    return lambda its: m.predict_proba(np.array([bb_features(it, c, subjects) for it in its]))[:, 1]


def route_policy(test, score, c, budget):
    """Abort at c and route to Gemini the riskiest still-running items (up to budget * n); others keep their final answer."""
    n = len(test); k = int(round(budget * n))
    running = np.array([c < it["n_reason"] for it in test])
    s = np.where(running, score, -np.inf)
    sel = np.zeros(n, bool)
    order = np.argsort(-s, kind="stable")[:k]
    sel[order] = running[order]
    q = np.array([not it["wrong"] for it in test], float); g = np.array([bool(it["gem"]) for it in test], float)
    tok = np.array([it["tokens"] for it in test])
    acc = float(np.where(sel, g, q).mean()); used = float(np.where(sel, np.minimum(tok, c), tok).sum() / tok.sum())
    return acc, used, sel


def main() -> None:
    global _PRED
    _PRED = {r: ap.preds(r) for r in ("E4/thinking/C0", "E1/thinking/C0", "E5/thinking/C0", "E3/thinking/C0", "E1F/thinking/C0")}
    items = load_items()
    pilot, held = set(ids_file("mmmu_pilot_ids.txt")), set(ids_file("mmmu_heldout_ids.txt"))
    train = [it for it in items if (it["run"] == "E4/thinking/C0" and it["sid"] in pilot) or it["run"] in ("E1/thinking/C0", "E5/thinking/C0", "E1F/thinking/C0")]
    test_m = [it for it in items if it["run"] == "E4/thinking/C0" and it["sid"] in held]
    test_t = [it for it in items if it["run"] == "E3/thinking/C0"]
    subjects = sorted({it["subject"] for it in train})
    L = ["# Dừng sớm và chuyển tầng bằng tín hiệu giữa lời giải — kết quả đăng ký trước (docs/early_stop_prereg.md)", "",
         f"Câu có trạng thái: {len(items)}; học {len(train)}; kiểm tra chính MMMU-Pro {len(test_m)}; phụ VMMU Kiểm tra {len(test_t)}.", ""]

    # ---- S1: loop prediction at 1024 (items still running) ----
    c = 1024
    pr_loop, li = fit_probe(train, c, "loop"); bb_loop = fit_bb(train, c, "loop", subjects)
    run_m = [it for it in test_m if c < it["n_reason"]]
    y = np.array([it["loop"] for it in run_m], float); a, b = pr_loop(run_m), bb_loop(run_m)
    idx = [RNG.integers(0, len(run_m), len(run_m)) for _ in range(NB)]
    d1 = np.array([roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]) for i in idx if 0 < y[i].sum() < len(i)])
    p1 = float((d1 <= 0).mean())
    # ---- S2: route at 1024, budget 25%, probe vs black-box ranking of P(wrong) ----
    pr_wr, li2 = fit_probe(train, c, "wrong"); bb_wr = fit_bb(train, c, "wrong", subjects)
    sp_all = np.full(len(test_m), -np.inf); sb_all = np.full(len(test_m), -np.inf)
    runmask = np.array([c < it["n_reason"] for it in test_m])
    ridx = np.where(runmask)[0]
    sp_all[ridx] = pr_wr([test_m[i] for i in ridx]); sb_all[ridx] = bb_wr([test_m[i] for i in ridx])
    accp, usedp, _ = route_policy(test_m, sp_all, c, 0.25); accb, usedb, _ = route_policy(test_m, sb_all, c, 0.25)
    d2 = []
    for i in idx:
        sub = [test_m[j] for j in i]
        d2.append(route_policy(sub, sp_all[i], c, 0.25)[0] - route_policy(sub, sb_all[i], c, 0.25)[0])
    d2 = np.array(d2); p2 = float((d2 <= 0).mean())
    # ---- S3: loop items, forced answer at 2048 vs final ----
    loops = [it for it in test_m if it["loop"] and 2048 in it["ckpts"] and forced_correct(it, it["ckpts"].index(2048)) is not None]
    f = np.array([forced_correct(it, it["ckpts"].index(2048))[0] for it in loops], float)
    fin = np.array([not it["wrong"] for it in loops], float)
    d3 = np.array([f[i].mean() - fin[i].mean() for i in [RNG.integers(0, len(loops), len(loops)) for _ in range(NB)]])
    p3 = float((d3 <= -0.05).mean())
    holm = stats.holm({"S1": p1, "S2": p2, "S3": p3})
    ok = lambda k, extra=True: "ĐẠT" if holm[k]["p_holm"] < 0.05 and extra else "KHÔNG ĐẠT"
    L += ["## Giả thuyết (Holm cho 3)", "",
          "| Giả thuyết | Ước lượng [KTC 95%] | p | p Holm | Kết luận |", "|---|---|---|---|---|",
          f"| S1: AUROC lặp vòng tại 1.024, bộ dò ({roc_auc_score(y, a):.3f}, lớp {li}) > hộp đen ({roc_auc_score(y, b):.3f}); {len(run_m)} câu còn chạy | "
          f"{roc_auc_score(y, a) - roc_auc_score(y, b):+.3f} [{np.percentile(d1, 2.5):+.3f}; {np.percentile(d1, 97.5):+.3f}] | {p1:.4f} | {holm['S1']['p_holm']:.4f} | {ok('S1')} |",
          f"| S2: chuyển ở 1.024, 25% lượt gọi: bộ dò {accp:.3f} (token {usedp:.1%}) > hộp đen {accb:.3f} (token {usedb:.1%}) | "
          f"{accp - accb:+.3f} [{np.percentile(d2, 2.5):+.3f}; {np.percentile(d2, 97.5):+.3f}] | {p2:.4f} | {holm['S2']['p_holm']:.4f} | {ok('S2')} |",
          f"| S3: câu lặp vòng ({len(loops)}): ép trả lời ở 2.048 ({f.mean():.3f}) không kém đáp án cuối ({fin.mean():.3f}) quá 5 điểm | "
          f"{f.mean() - fin.mean():+.3f} [{np.percentile(d3, 2.5):+.3f}; {np.percentile(d3, 97.5):+.3f}] | {p3:.4f} | {holm['S3']['p_holm']:.4f} | {ok('S3', np.percentile(d3, 2.5) > -0.05)} |", ""]

    # ---- descriptive: AUROC by checkpoint, policies, VMMU ----
    for name, test in (("MMMU-Pro giữ riêng", test_m), ("VMMU Kiểm tra", test_t)):
        L += [f"## AUROC theo mốc — {name}", "", "| Mốc | còn chạy | lặp vòng: bộ dò | lặp vòng: hộp đen | sai: bộ dò | sai: hộp đen | đúng nếu dừng (ép trả lời) |", "|---|---|---|---|---|---|---|"]
        for c in CKPTS:
            run = [it for it in test if c in it["ckpts"] and (c == 0 or c < it["n_reason"])]
            if len(run) < 20:
                continue
            row = [str(c), str(len(run))]
            for tgt in ("loop", "wrong"):
                yy = np.array([it[tgt] for it in run], float)
                if 0 < yy.sum() < len(yy):
                    pp, _ = fit_probe(train, c, tgt); bb = fit_bb(train, c, tgt, subjects)
                    row += [f"{roc_auc_score(yy, pp(run)):.3f}", f"{roc_auc_score(yy, bb(run)):.3f}"]
                else:
                    row += ["–", "–"]
            fcs = [forced_correct(it, it["ckpts"].index(c)) for it in run]
            fcs = [x[0] for x in fcs if x is not None]
            row.append(f"{np.mean(fcs):.3f}" if fcs else "–")
            L.append("| " + " | ".join(row) + " |")
        L.append("")
        L += [f"## Chính sách dừng và chuyển — {name}", "", "| Ngân sách gọi | Mốc | bộ dò: độ chính xác / token | hộp đen: độ chính xác / token | nghĩ hết thì chuyển |", "|---|---|---|---|---|"]
        tok = np.array([it["tokens"] for it in test]); q = np.array([not it["wrong"] for it in test], float); g = np.array([bool(it["gem"]) for it in test], float)
        for bgt in (0.10, 0.20, 0.25, 0.30):
            k = int(round(bgt * len(test))); o = np.argsort(-tok, kind="stable")[:k]; sel = np.zeros(len(test), bool); sel[o] = True; cap = tok[o[-1]]
            base = f"{np.where(sel, g, q).mean():.3f} / {np.where(sel, np.minimum(tok, cap), tok).sum() / tok.sum():.1%}"
            for c in (0, 512, 1024, 2048):
                pp, _ = fit_probe(train, c, "wrong"); bb = fit_bb(train, c, "wrong", subjects)
                rm = np.array([c in it["ckpts"] and (c == 0 or c < it["n_reason"]) for it in test]); ri = np.where(rm)[0]
                sp = np.full(len(test), -np.inf); sb = np.full(len(test), -np.inf)
                if len(ri):
                    sp[ri] = pp([test[i] for i in ri]); sb[ri] = bb([test[i] for i in ri])
                ap_, up, _ = route_policy(test, sp, max(c, 0) if c else 0, bgt)
                ab, ub, _ = route_policy(test, sb, c, bgt)
                L.append(f"| {bgt:.0%} | {c} | {ap_:.3f} / {up:.1%} | {ab:.3f} / {ub:.1%} | {base} |")
        L.append("")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
