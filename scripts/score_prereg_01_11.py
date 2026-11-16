"""Pre-registered scoring of docs/plan_01_11.md. Written 31/10/2026 before any of these combinations is scored on held-out items.
  python scripts/score_prereg_01_11.py --dry-run   # pseudo test on development items only, checks the code path, writes nothing final
  python scripts/score_prereg_01_11.py --run       # ONCE, refuses if the output exists or the plan's sha256 differs
Training: MMMU-Pro pilot + VMMU H + X (same as the exported probes). Test: 1,330 held-out MMMU-Pro items (primary), VMMU T 200 (descriptive).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import analyze_probe as ap  # noqa: E402
import analyze_vmmu_pre as vp  # noqa: E402
import explore_new_signals_31_10 as E  # noqa: E402
from src.thesis import data, paths  # noqa: E402

PLAN = R / "docs/plan_01_11.md"
SHA = R / "docs/plan_01_11.sha256"
OUT = paths.TABLES_DIR / "viega" / "prereg_01_11.md"
DELTA, K_ROUTE, B = 0.03, 0.25, 2000
L = []


def out(s=""):
    L.append(s)
    print(s, flush=True)


def wr(r):
    return float(not data.as_bool(r["is_correct"]))


def load_rows(run, ids, gem_preds, tk, group):
    pr = ap.preds(run); tag = run.replace("/", "__"); rows = []
    for s in ids:
        f = ap.PD / "states" / tag / f"{s}.npz"
        if not f.exists() or s not in pr:
            continue
        z = np.load(f); r = pr[s]; tok = z["tok"].astype(np.float32)
        piece = [tk.decode([t]) for t in tk(r.get("reasoning_content") or "", add_special_tokens=False)["input_ids"][:len(tok)]]
        piv = np.array([bool(E.PIVOT.match(p)) for p in piece] + [False] * (len(tok) - len(piece)), bool)
        g = gem_preds.get(s)
        rows.append(dict(sid=s, group=group, H0=z["H"][0, 5].astype(np.float32), He=z["H"][4, 2].astype(np.float32), tok=tok, piv=piv, y=wr(r), subj=f"{group}_{r.get('subject')}", gem=wr(g) if g else np.nan,
                         ans=(r.get("parsed_answer") or "").strip().upper()))
    return rows


def arrays(rows):
    d = {k: np.array([r[k] for r in rows]) for k in ("y", "gem", "subj", "group", "sid", "ans")}
    d["H0"] = np.stack([r["H0"] for r in rows]); d["He"] = np.stack([r["He"] for r in rows]); d["ln"] = np.array([len(r["tok"]) for r in rows], float)
    d["F"] = np.array([E.entropy_features(r["tok"], r["piv"], len(r["tok"]), 10 ** 6) for r in rows], float)
    d["F1"] = np.array([E.entropy_features(r["tok"], r["piv"], len(r["tok"]), 1024) for r in rows], float)
    return d


def lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def oof(X, y, C, seeds=5):
    S = np.zeros((seeds, len(y)))
    for sd in range(seeds):
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=sd).split(X, y.astype(int)):
            S[sd, va] = lr(C).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return S.mean(0)


def frozen(tr, te):
    """Every model is fitted on the training rows only and applied unchanged to the test rows."""
    y = tr["y"]
    pre_oof, pre_te = logit(oof(tr["H0"], y, .001)), logit(lr(.001).fit(tr["H0"], y).predict_proba(te["H0"])[:, 1])
    end_te = lr(.001).fit(tr["He"], y).predict_proba(te["He"])[:, 1]
    st = lambda parts_tr, parts_te: lr(1.0).fit(np.column_stack(parts_tr), y).predict_proba(np.column_stack(parts_te))[:, 1]
    return {"pre": lr(.001).fit(tr["H0"], y).predict_proba(te["H0"])[:, 1], "end": end_te, "c1": st([pre_oof, tr["F"]], [pre_te, te["F"]]), "free": st([tr["F"]], [te["F"]]), "len": st([tr["F"][:, :2]], [te["F"][:, :2]]),
            "pre1024": st([pre_oof, tr["F1"][:, :2]], [pre_te, te["F1"][:, :2]]), "c1024": st([pre_oof, tr["F1"]], [pre_te, te["F1"]])}


def exam(s):
    """Same subject and test number in a VMMU id means the same exam paper; MMMU-Pro ids have no such structure."""
    m = re.match(r"^(.+?)_(\d+)_test_(\d+)_question_(\d+)_page_(\d+)", s)
    return f"{m[1]}_{m[3]}" if m else s


def shuffled(tr, te, seed=3407):
    """Negative control: same pipeline with permuted training labels; must sit near 0.5."""
    t2 = dict(tr); t2["y"] = np.random.default_rng(seed).permutation(tr["y"])
    return P_auc(te["y"], frozen(t2, te)["c1"])


def P_auc(y, s):
    return roc_auc_score(y, s)


def ci(fn, n, seed=3407):
    g = np.random.default_rng(seed); v = []
    for _ in range(B):
        i = g.integers(0, n, n); x = fn(i)
        if x is not None:
            v.append(x)
    return np.array(v)


def auc(y, s, i=None):
    i = np.arange(len(y)) if i is None else i
    return roc_auc_score(y[i], s[i]) if 0 < y[i].sum() < len(i) else None


def within(te, s):
    v, w = [], []
    for g in set(te["subj"]):
        m = te["subj"] == g
        if m.sum() >= 15 and 0 < te["y"][m].sum() < m.sum():
            v.append(roc_auc_score(te["y"][m], s[m])); w.append(m.sum())
    return float(np.average(v, weights=w)) if v else float("nan")


def table(te, S, name):
    y = te["y"]; n = len(y)
    out(f"### {name}: {n} câu, Qwen đúng {1 - y.mean():.3f}"); out()
    out("| Tín hiệu | AUROC [KTC 95%] | Trong cùng môn | Đoán Gemini sai | Hiệu với Dò-sau [KTC 95%] |"); out("|---|---|---|---|---|")
    use = ~np.isnan(te["gem"])
    for k, label in (("pre", "Dò-trước"), ("end", "Dò-sau"), ("c1", "Dò-trước + entropy cả lời giải"), ("free", "Chỉ entropy và số token"), ("len", "Chỉ số token"), ("pre1024", "Dò-trước + số token ở 1.024"), ("c1024", "Dò-trước + entropy ở 1.024")):
        a = ci(lambda i: auc(y, S[k], i), n); d = ci(lambda i: (lambda p, q: None if p is None or q is None else p - q)(auc(y, S[k], i), auc(y, S["end"], i)), n)
        out(f"| {label} | {auc(y, S[k]):.3f} [{np.percentile(a, 2.5):.3f}; {np.percentile(a, 97.5):.3f}] | {within(te, S[k]):.3f} | {roc_auc_score(te['gem'][use], S[k][use]):.3f} | "
            f"{auc(y, S[k]) - auc(y, S['end']):+.3f} [{np.percentile(d, 2.5):+.3f}; {np.percentile(d, 97.5):+.3f}] |")
    out()


def route(te, S):
    use = np.where(~np.isnan(te["gem"]))[0]; y, g, ln = te["y"], te["gem"], te["ln"]

    def r(s, cost, ids):
        o = ids[np.argsort(-s[ids])]; c = int(round(K_ROUTE * len(ids)))
        return ((1 - g[o[:c]]).sum() + (1 - y[o[c:]]).sum()) / len(ids), (cost[o[:c]].sum() + ln[o[c:]].sum()) / len(ids) / ln[ids].mean()

    c1024, z = np.minimum(ln, 1024), np.zeros(len(y))
    out(f"Chuyển {K_ROUTE:.0%} sang Gemini (câu trả lời đã lưu, không gọi mới), độ chính xác / tỉ lệ token so với nghĩ hết:"); out()
    out("| Tín hiệu | Kết quả |"); out("|---|---|")
    for k, label, c in (("pre", "Dò-trước, trước khi nghĩ", z), ("c1024", "Dò-trước + entropy, ở 1.024", c1024), ("end", "Dò-sau, sau khi nghĩ", ln), ("c1", "Dò-trước + entropy, sau khi nghĩ", ln)):
        a, t = r(S[k], c, use); out(f"| {label} | {a:.3f} / {t:.1%} |")
    g2 = np.random.default_rng(3407); d = []
    for _ in range(B):
        i = g2.choice(use, len(use)); d.append(r(S["c1024"], c1024, i)[0] - r(S["pre"], z, i)[0])
    out(); out(f"Chuyển ở 1.024 − chuyển trước khi nghĩ: {np.mean(d):+.3f} [{np.percentile(d, 2.5):+.3f}; {np.percentile(d, 97.5):+.3f}]."); out()


def rerun(te, S, second):
    have = np.array([s in second for s in te["sid"]])
    if have.sum() < 30:
        return
    idx = np.where(have)[0]; y = te["y"][idx]; differ = np.array([float(te["ans"][i] != (second[te["sid"][i]].get("parsed_answer") or "").strip().upper()) for i in idx])
    base = logit(S["end"][idx]); Z = np.column_stack([base, differ]); P = np.zeros((5, len(idx)))
    for sd in range(5):
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=sd).split(Z, y.astype(int)):
            P[sd, va] = lr(1.0).fit(Z[tr], y[tr]).predict_proba(Z[va])[:, 1]
    s = P.mean(0); d = ci(lambda i: (lambda p, q: None if p is None or q is None else p - q)(auc(y, s, i), auc(y, base, i)), len(y))
    out(f"Chạy lại một lần ({len(idx)} câu, chỉ mô tả): bất đồng {auc(y, differ):.3f}; Dò-sau {auc(y, base):.3f}; Dò-sau + bất đồng {auc(y, s):.3f}; hiệu {auc(y, s) - auc(y, base):+.3f} [{np.percentile(d, 2.5):+.3f}; {np.percentile(d, 97.5):+.3f}].")
    g = te["gem"][idx]; ok = np.where(~np.isnan(g))[0]; o = ok[np.argsort(-base[ok])]; top = o[:int(round(.3 * len(ok)))]; call = top[differ[top] == 1]; rest = np.setdiff1d(ok, call); direct = o[:len(call)]; rest2 = np.setdiff1d(ok, direct)
    extra = sum(float(second[te["sid"][idx[i]]].get("completion_tokens") or 0) for i in top) / te["ln"][idx[ok]].sum()
    out(f"Chạy lại 30% rủi ro cao, chỉ chuyển câu bất đồng: {((1 - g[call]).sum() + (1 - y[rest]).sum()) / len(ok):.3f}, gọi {len(call) / len(ok):.1%}, thêm {extra:.1%} token; chuyển thẳng cùng số lượt gọi: {((1 - g[direct]).sum() + (1 - y[rest2]).sum()) / len(ok):.3f}."); out()


def hypotheses(tr_all, tr_h, te):
    y = te["y"]; n = len(y); S = frozen(tr_all, te); T = frozen(tr_h, te)
    d1 = auc(y, S["c1"]) - auc(y, S["end"]); v1 = ci(lambda i: (lambda p, q: None if p is None or q is None else p - q)(auc(y, S["c1"], i), auc(y, S["end"], i)), n)
    d2 = auc(y, T["c1"]) - auc(y, T["end"]); v2 = ci(lambda i: (lambda p, q: None if p is None or q is None else p - q)(auc(y, T["c1"], i), auc(y, T["end"], i)), n)
    p1, p2 = float((v1 <= -DELTA).mean()), float((v2 <= 0).mean())
    hp = sorted([(p1, "H1"), (p2, "H2")]); holm = {hp[0][1]: min(1, 2 * hp[0][0]), hp[1][1]: max(min(1, 2 * hp[0][0]), hp[1][0])}
    out("## Giả thuyết chính (Holm cho 2, bootstrap 2.000 lần theo câu, một phía)"); out()
    out("| Giả thuyết | Ước lượng [KTC 95%] | p | p Holm | Kết luận |"); out("|---|---|---|---|---|")
    out(f"| Không kém: Dò-trước + entropy {auc(y, S['c1']):.3f} so với Dò-sau {auc(y, S['end']):.3f}, biên {DELTA} | {d1:+.3f} [{np.percentile(v1, 2.5):+.3f}; {np.percentile(v1, 97.5):+.3f}] | {p1:.4f} | {holm['H1']:.4f} | {'ĐẠT' if holm['H1'] < .05 else 'KHÔNG ĐẠT'} |")
    out(f"| Học chéo, học trên VMMU phát triển H: Dò-trước + entropy {auc(y, T['c1']):.3f} hơn Dò-sau {auc(y, T['end']):.3f} | {d2:+.3f} [{np.percentile(v2, 2.5):+.3f}; {np.percentile(v2, 97.5):+.3f}] | {p2:.4f} | {holm['H2']:.4f} | {'ĐẠT' if holm['H2'] < .05 else 'KHÔNG ĐẠT'} |")
    out()
    return S


def main():
    ag = argparse.ArgumentParser(); m = ag.add_mutually_exclusive_group(required=True); m.add_argument("--dry-run", action="store_true"); m.add_argument("--run", action="store_true")
    a = ag.parse_args()
    tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking", local_files_only=True)
    gm, gv = ap.preds("E4/gemini_flash/C0"), vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")
    pilot = ap.ids_file("mmmu_pilot_ids.txt"); H = [r["sample_id"] for r in data.read_set("H")]; X = [r["sample_id"] for r in data.read_set("X")]
    rows_m, rows_h, rows_x = load_rows("E4/thinking/C0", pilot, gm, tk, "M"), load_rows("E1/thinking/C0", H, gv, tk, "H"), load_rows("E5/thinking/C0", X, gv, tk, "X")
    if a.dry_run:
        out("# BẢN CHẠY THỬ MÃ CHẤM: chỉ dữ liệu phát triển, chia đôi giả làm tập kiểm tra. Không phải kết quả."); out()
        g = np.random.default_rng(0); sm, sh = g.permutation(len(rows_m)), g.permutation(len(rows_h))
        tr_rows = [rows_m[i] for i in sm[:200]] + [rows_h[i] for i in sh[:105]] + rows_x
        tr_all, tr_h, te_m, te_t = arrays(tr_rows), arrays([rows_h[i] for i in sh[:105]]), arrays([rows_m[i] for i in sm[200:]]), arrays([rows_h[i] for i in sh[105:]])
        second = ap.preds("E1R/thinking/C0")
    else:
        assert not OUT.exists(), f"{OUT} exists: scored already"
        assert hashlib.sha256(PLAN.read_bytes()).hexdigest() == SHA.read_text().split()[0], "plan changed after locking"
        tr_all, tr_h = arrays(rows_m + rows_h + rows_x), arrays(rows_h)
        te_m = arrays(load_rows("E4/thinking/C0", ap.ids_file("mmmu_heldout_ids.txt"), gm, tk, "M"))
        te_t = arrays(load_rows("E3/thinking/C0", [r["sample_id"] for r in data.read_set("T")], gv, tk, "T"))
        assert len(te_m["y"]) == 1330 and len(te_t["y"]) == 200
        second = ap.preds("E11/thinking/SC1")
        out("# Kết quả đăng ký trước, kế hoạch 01/11 (chấm một lần)"); out()
    S_m = hypotheses(tr_all, tr_h, te_m)
    out("## Chi tiết, chỉ mô tả ngoài hai giả thuyết trên"); out()
    table(te_m, S_m, "MMMU-Pro giữ riêng"); route(te_m, S_m); rerun(te_m, S_m, second)
    S_t = frozen(tr_all, te_t)
    table(te_t, S_t, "VMMU Kiểm tra"); route(te_t, S_t); rerun(te_t, S_t, second)
    if a.run:
        OUT.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
