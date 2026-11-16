"""Scores for the GPU tests of docs/plan_31_10.md, development data only (written 31/10/2026 before the states exist). Repeated 5-fold CV, nested for stacks.
  python scripts/analyze_gpu_tests_31_10.py prefix   # states_prefix/, page_siglip.npz, page_clip.npz -> plan_31_10_prefix.md
  python scripts/analyze_gpu_tests_31_10.py read     # readcheck/                                     -> plan_31_10_read.md
Representative sets only are reported: MMMU-Pro pilot (M) and VMMU H (H). VMMU X (chosen because the budget ran out) trains but is not scored.
"""
from __future__ import annotations

import difflib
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

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_new_signals_31_10 as E  # noqa: E402
from src.thesis import data, paths  # noqa: E402

PD = E.ap.PD
LAYERS = [6, 12, 16, 20, 24, 28, 32, 36]
NS = (128, 256, 512, 1024, 2048)
L = []


def out(s=""):
    L.append(s)
    print(s, flush=True)


def f3(x):
    return f"{x:.3f}".replace(".", ",")


rows = E.load()
sH = {r["sample_id"] for r in data.read_set("H")}
part = np.array(["M" if r["dom"] == "M" else ("H" if r["sid"] in sH else "X") for r in rows])
y = np.array([r["y"] for r in rows]); subj = np.array([r["subj"] for r in rows]); gem = np.array([r["gem"] for r in rows])
H0 = np.stack([r["H0"] for r in rows]); He = np.stack([r["He"] for r in rows]); n = len(y)
idx = {r["sid"]: i for i, r in enumerate(rows)}


def lr(C=1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def cv(X, C, mask=None, seeds=3):
    mask = np.ones(n, bool) if mask is None else mask
    ids = np.where(mask)[0]; o = np.full((seeds, n), np.nan)
    for sd in range(seeds):
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=sd).split(ids, y[ids].astype(int)):
            o[sd, ids[va]] = lr(C).fit(X[ids[tr]], y[ids[tr]]).predict_proba(X[ids[va]])[:, 1]
    return o


def stack(parts, mask=None, seeds=3):
    mask = np.ones(n, bool) if mask is None else mask
    return cv(np.column_stack(parts), 1.0, mask, seeds)


def mean_auc(S, m):
    return float(np.mean([roc_auc_score(y[m], s[m]) for s in S]))


def within(S, k):
    s = np.nanmean(S, 0); v, w = [], []
    for g in set(subj[part == k]):
        m = (subj == g) & (part == k) & ~np.isnan(s)
        if m.sum() >= 15 and 0 < y[m].sum() < m.sum():
            v.append(roc_auc_score(y[m], s[m])); w.append(m.sum())
    return float(np.average(v, weights=w)) if v else float("nan")


def boot(a, b, m):
    ids = np.where(m)[0]; g = np.random.default_rng(3407); d = []
    for _ in range(1500):
        i = g.choice(ids, len(ids))
        if 0 < y[i].sum() < len(i):
            d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return np.percentile(d, [2.5, 97.5])


HEAD = "| Tín hiệu | Chi phí | M | H | Trong môn M / H | Đoán Gemini M / H | Hiệu với mốc so M [KTC] | Hiệu với mốc so H [KTC] |"
SEP = "|---|---|---|---|---|---|---|---|"


def row(name, cost, S, base=None):
    cells = []; ok = ~np.isnan(np.nanmean(S, 0))
    for k in "MH":
        cells.append(mean_auc(S, (part == k) & ok))
    gm = []
    for k in "MH":
        m = (part == k) & ok & ~np.isnan(gem)
        gm.append(roc_auc_score(gem[m], np.nanmean(S, 0)[m]))
    d = ["—", "—"]
    if base is not None:
        a, b = np.nanmean(S, 0), np.nanmean(base, 0)
        for j, k in enumerate("MH"):
            m = (part == k) & ok & ~np.isnan(b)
            c = boot(a, b, m)
            d[j] = f"{roc_auc_score(y[m], a[m]) - roc_auc_score(y[m], b[m]):+.3f} [{c[0]:+.3f}; {c[1]:+.3f}]"
    out(f"| {name} | {cost} | {f3(cells[0])} | {f3(cells[1])} | {f3(within(S, 'M'))} / {f3(within(S, 'H'))} | {f3(gm[0])} / {f3(gm[1])} | {d[0]} | {d[1]} |")


def prefix():
    out("# Đọc gộp đoạn đầu lời giải và đối chứng chỉ nhìn trang đề (kế hoạch 31/10, thăm dò, dữ liệu phát triển)"); out()
    P, V0, V1, T, ok, Hk = {}, [], [], [], np.zeros(n, bool), [None] * n
    arr = {}
    for r in rows:
        tag = "E4__thinking__C0" if r["dom"] == "M" else ("E1__thinking__C0" if r["sid"] in sH else "E5__thinking__C0")
        f = PD / "states_prefix" / tag / f"{r['sid']}.npz"
        if f.exists():
            z = np.load(f); i = idx[r["sid"]]; ok[i] = True; arr[i] = {k: z[k].astype(np.float32) for k in ("P", "T", "V0", "V1", "H0")}
    out(f"Có trạng thái: {ok.sum()}/{n} câu."); out()
    ids = np.where(ok)[0]; pre = cv(H0[:, 5], .001, ok); end = cv(He[:, 2], .001, ok)
    rel = [abs(arr[i]["H0"][5] - H0[i, 5]).mean() for i in ids[:50]]
    out(f"Kiểm tra: lệch trung bình trạng thái fp16 so với trạng thái đã lưu ở lớp 28, 50 câu: {np.mean(rel):.4f}."); out()
    out("## Đọc gộp đoạn đầu: học lại bộ dò trên trung bình N token đầu (lớp 16 và 28)"); out(); out(HEAD); out(SEP)
    row("Dò-trước", "1 lượt", pre); row("Dò-sau", "cả lời giải + 1 lượt", end)
    FEAT = {N: np.array([E.entropy_features(r["tok"], r["piv"], len(r["tok"]), N) for r in rows], float) for N in (256, 512, 1024, 2048)}
    for N in (256, 512, 1024, 2048):
        j = NS.index(N)
        for li, ln in ((2, 16), (5, 28)):
            X = np.zeros((n, 4096), np.float32); Xw = np.zeros((n, 4096), np.float32)
            for i in ids:
                X[i] = arr[i]["P"][j, 0, li]; Xw[i] = arr[i]["P"][j, 1, li]
            sp = cv(X, .001, ok); sw = cv(Xw, .001, ok)
            base = stack([logit(np.nanmean(pre, 0)), FEAT[N][:, :2]], ok)
            ent = stack([logit(np.nanmean(pre, 0)), FEAT[N]], ok)
            if li == 2:
                row(f"Mốc so ở {N}: Dò-trước, xong chưa, số token", f"{N} token", base)
                row(f"Mốc so + entropy, {N}", f"{N} token", ent, base)
            row(f"Gộp {N} token đầu, lớp {ln}", f"{N} token + 1 lượt", sp, base)
            row(f"Gộp 64 token cuối trước {N}, lớp {ln}", f"{N} token + 1 lượt", sw, base)
            row(f"Mốc so + gộp {N} token, lớp {ln}", f"{N} token + 1 lượt", stack([logit(np.nanmean(base, 0)), logit(np.nanmean(sp, 0))], ok), base)
            row(f"Mốc so + entropy + gộp {N}, lớp {ln}", f"{N} token + 1 lượt", stack([logit(np.nanmean(ent, 0)), logit(np.nanmean(sp, 0))], ok), ent)
    out()
    out("## Khoảng cách giữa cả 36 lớp"); out(); out(HEAD); out(SEP)
    Tp, Tm = np.zeros((n, 35)), np.zeros((n, 35))
    for i in ids:
        Tp[i], Tm[i] = arr[i]["T"][0], arr[i]["T"][1]
    row("35 khoảng cách, trước khi nghĩ", "1 lượt", cv(Tp, 1.0, ok), pre)
    row("Dò-trước + 35 khoảng cách", "1 lượt", stack([logit(np.nanmean(pre, 0)), Tp], ok), pre)
    row("35 khoảng cách trên 1.024 token đầu", "1.024 token + 1 lượt", cv(Tm, 1.0, ok), pre)
    out()
    out("## Đối chứng chỉ nhìn trang đề"); out(); out(HEAD); out(SEP)
    V0x, V1x = np.zeros((n, arr[ids[0]]["V0"].shape[0]), np.float32), np.zeros((n, arr[ids[0]]["V1"].shape[0]), np.float32)
    for i in ids:
        V0x[i], V1x[i] = arr[i]["V0"], arr[i]["V1"]
    row("Bộ mã hóa ảnh của Qwen, trước bộ gộp", "chỉ phần nhìn", cv(V0x, .001, ok), pre)
    row("Bộ mã hóa ảnh của Qwen, sau bộ gộp", "chỉ phần nhìn", cv(V1x, .001, ok), pre)
    for name in ("siglip", "clip"):
        f = PD / f"page_{name}.npz"
        if not f.exists():
            out(f"| {name}: không có tệp | | | | | | | |"); continue
        z = np.load(f); emb = np.zeros((n, z["emb"].shape[1]), np.float32); m2 = np.zeros(n, bool)
        for s, e in zip(z["ids"], z["emb"]):
            if str(s) in idx:
                emb[idx[str(s)]] = e; m2[idx[str(s)]] = True
        row(f"Trang đề qua {name}", "mô hình ảnh rời", cv(emb, .01, m2), pre)
    out()
    (paths.TABLES_DIR / "viega" / "plan_31_10_prefix.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def read():
    out("# Đọc rồi kiểm và điểm rẽ của suy nghĩ (kế hoạch 31/10, thăm dò, dữ liệu phát triển)"); out()
    fs = list((PD / "readcheck").glob("*.json"))
    feats = {}
    for f in fs:
        d = json.load(open(f)); i = idx.get(d["sid"])
        if i is None:
            continue
        a, b = d["read"]; ta, tb = d["think"]
        ratio = difflib.SequenceMatcher(None, a["ids"], b["ids"], autojunk=False).ratio()
        nums = lambda t: re.findall(r"\d+(?:[.,]\d+)?", t)
        na, nb = nums(a["text"]), nums(b["text"])
        num_j = 1 - len(set(na) & set(nb)) / max(1, len(set(na) | set(nb)))
        div = next((k for k, (x, z) in enumerate(zip(ta["ids"], tb["ids"])) if x != z), min(len(ta["ids"]), len(tb["ids"])))
        tr = difflib.SequenceMatcher(None, ta["ids"], tb["ids"], autojunk=False).ratio()
        e = np.array(a["ent"] or [0.0]); t_e = np.array(ta["ent"] or [0.0]); tn = np.array(tb["ent"] or [0.0])
        top = lambda x: float(np.sort(x)[-max(1, len(x) // 10):].mean())
        feats[i] = dict(read_diff=1 - ratio, num_diff=num_j, len_gap=abs(len(a["ids"]) - len(b["ids"])) / max(1, len(a["ids"])), hit_cap=float(len(a["ids"]) >= 395),
                        read_ent=float(e.mean()), read_top=top(e), div=-float(div), think_diff=1 - tr, think_ent=float(t_e.mean()), think_top=top(t_e), noise_ent=float(tn.mean() - t_e.mean()))
    names = list(next(iter(feats.values())))
    ok = np.zeros(n, bool); F = np.zeros((n, len(names)))
    for i, v in feats.items():
        ok[i] = True; F[i] = [v[k] for k in names]
    out(f"Có kết quả: {ok.sum()} câu (M {int((ok & (part == 'M')).sum())}, H {int((ok & (part == 'H')).sum())}, X {int((ok & (part == 'X')).sum())})."); out()
    out("| Đặc trưng | M | H | Trung bình khi đúng / sai (M + H) |"); out("|---|---|---|---|")
    mh = ok & (part != "X")
    for j, k in enumerate(names):
        c = [roc_auc_score(y[ok & (part == p)], F[ok & (part == p), j]) for p in "MH"]
        out(f"| {k} | {f3(c[0])} | {f3(c[1])} | {F[mh & (y == 0), j].mean():.3f} / {F[mh & (y == 1), j].mean():.3f} |")
    out()
    pre = cv(H0[:, 5], .001, None)
    prem = np.nanmean(pre, 0)
    ids = np.where(ok)[0]
    full = stack([logit(prem), F], ok); only = cv(F, 1.0, ok); rd = cv(F[:, :6], 1.0, ok); th = cv(F[:, 6:], 1.0, ok); base = stack([logit(prem)], ok)
    out(HEAD); out(SEP)
    row("Dò-trước (cùng các câu này)", "1 lượt", base)
    row("Đọc rồi kiểm (một mình)", "2 × tối đa 400 token", rd, base)
    row("Điểm rẽ suy nghĩ (một mình)", "2 × 256 token", th, base)
    row("Dò-trước + đọc rồi kiểm", "1 lượt + 2 × 400 token", stack([logit(prem), F[:, :6]], ok), base)
    row("Dò-trước + điểm rẽ", "1 lượt + 2 × 256 token", stack([logit(prem), F[:, 6:]], ok), base)
    row("Dò-trước + cả hai", "1 lượt + cả hai", full, base)
    out()
    (paths.TABLES_DIR / "viega" / "plan_31_10_read.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    {"prefix": prefix, "read": read}[sys.argv[1]]()
