"""Can a light trained model beat the linear probe on the stored Qwen states? Exploratory, 01/11/2026. Written before any of it was run.

Questions
  A. Does any signal read the specific trace? Pairs of traces of one question (greedy E4/E3 and sampled E11) where one is right and one wrong: P(score wrong > score right), scores centred per run. Dò-trước reads the same prompt twice and must sit at 0.5 (null control).
  B. Is the linear probe limited by data? Learning curve of Dò-sau and Dò-trước.
  C. Does a light model beat it? Same folds, same training rows, paired against Dò-sau.

Data rules
  Pool: MMMU-Pro pilot + held-out (E4), VMMU H (E1), X (E5), T (E3), E12, and E11 as second traces. These held-out sets were already scored once, so everything here is development from now on and no number here may be reported as a held-out result.
  Untouched: the 748 unused VMMU items with even sha256(ID). The script asserts none is loaded. They are the only clean final test for anything found here.
  Folds: 5, grouped by exam for VMMU and by question for MMMU-Pro, so the second trace of a question and items of one exam never cross a fold. Inner splits are grouped the same way.
  Metric sets: MMMU-Pro E4 (1,730) and natural VMMU (H + T + E12). X is training only because it was selected for running out of budget; E11 is training only and used in part A.

Decision, fixed before running
  Worth a registered test only if a light model beats Dò-sau, same training rows, by at least +0.02 AUROC on BOTH MMMU-Pro and VMMU, with the 95% interval from resampling exams above 0 on both (0.01 AUROC is about 0.0055 accuracy at 30% routing, so 0.02 is the smallest gain worth a run), shuffled labels near 0.5, and the positive control passing. Otherwise a trained model on these states is dropped.
  Data-limited if Dò-sau gains at least +0.01 from 1,160 rows to the full pool on both sets.

  python scripts/explore_light_model_01_11.py cache
  python scripts/explore_light_model_01_11.py linear
  python scripts/explore_light_model_01_11.py neural [--smoke]
  python scripts/explore_light_model_01_11.py report -> results/thesis/tables/viega/light_model_01_11.md
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "2")
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_prereg_01_11 as P  # noqa: E402
from src.thesis import data, paths  # noqa: E402

C = Path(os.environ.get("LIGHT_CACHE", str(R / "results/thesis/viega/cache_02_11"))); OUT = paths.TABLES_DIR / "viega" / "light_model_01_11.md"
BINS, POS_END, POS_PRE, L16, L28 = 256, 4, 0, 2, 5


def untouched():
    rows = [json.loads(l) for l in open(paths.BASELINE_THINKING_PREDICTIONS)]; used = {r["sample_id"] for k in "HXTF" for r in data.read_set(k)}
    return {r["sample_id"] for r in rows if r["sample_id"] not in used and int(hashlib.sha256(r["sample_id"].encode()).hexdigest(), 16) % 2 == 0}


def bins(tok, piv):
    n = len(tok); e = np.linspace(0, n, BINS + 1).astype(int); o = np.zeros((7, BINS), np.float32)
    for b in range(BINS):
        lo = min(e[b], n - 1); hi = max(e[b + 1], lo + 1); t = tok[lo:hi]
        o[:5, b] = t.mean(0); o[5, b] = t[:, 1].max(); o[6, b] = piv[lo:hi].mean()
    return o


def cache():
    from transformers import AutoTokenizer
    C.mkdir(parents=True, exist_ok=True); tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking", local_files_only=True)
    gm, gv = P.ap.preds("E4/gemini_flash/C0"), P.vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")
    spec = [("E4/thinking/C0", "states", P.ap.ids_file("mmmu_pilot_ids.txt"), "pilot"), ("E4/thinking/C0", "states", P.ap.ids_file("mmmu_heldout_ids.txt"), "held"), ("E1/thinking/C0", "states", [r["sample_id"] for r in data.read_set("H")], "H"),
            ("E5/thinking/C0", "states", [r["sample_id"] for r in data.read_set("X")], "X"), ("E3/thinking/C0", "states", [r["sample_id"] for r in data.read_set("T")], "T"), ("E11/thinking/SC1", "states_e11", None, "E11"), ("E12/thinking/SC1", "states_e12", None, "E12")]
    jobs = []
    for run, sd, ids, name in spec:
        pr = P.ap.preds(run)
        jobs += [(run, sd, s, name, pr[s]) for s in (ids if ids is not None else list(pr)) if s in pr and (P.ap.PD / sd / run.replace("/", "__") / f"{s}.npz").exists()]
    bad = untouched() & {j[2] for j in jobs}; assert not bad, f"{len(bad)} untouched items in the pool"
    H = np.lib.format.open_memmap(C / "H.npy", "w+", dtype=np.float16, shape=(len(jobs), 5, 8, 4096)); seq = np.zeros((len(jobs), 7, BINS), np.float32); meta = []; F = np.zeros((len(jobs), 11)); ln = np.zeros(len(jobs))
    for i, (run, sd, s, name, r) in enumerate(jobs):
        z = np.load(P.ap.PD / sd / run.replace("/", "__") / f"{s}.npz"); H[i] = z["H"]; tok = z["tok"].astype(np.float32); tok = np.nan_to_num(tok, posinf=50, neginf=-50)
        piece = [tk.decode([t]) for t in tk(r.get("reasoning_content") or "", add_special_tokens=False)["input_ids"][:len(tok)]]
        piv = np.array([bool(P.E.PIVOT.match(p)) for p in piece] + [False] * (len(tok) - len(piece)), bool)
        seq[i] = bins(tok, piv); F[i] = P.E.entropy_features(tok, piv, len(tok), 10 ** 6); ln[i] = len(tok); g = (gm if s.startswith(data.MMMU_PRO_PREFIX) else gv).get(s)
        meta.append(dict(sid=s, src=name, dom="M" if s.startswith(data.MMMU_PRO_PREFIX) else "V", y=float(P.wr(r)), gem=float(P.wr(g)) if g else float("nan"), group=P.exam(s), subj=str(r.get("subject"))))
        if i % 500 == 0:
            print(i, len(jobs), flush=True)
    H.flush(); np.savez(C / "aux.npz", seq=seq, F=F, ln=ln); json.dump(meta, open(C / "meta.json", "w"))
    print(len(jobs), {n: sum(m["src"] == n for m in meta) for n in ("pilot", "held", "H", "X", "T", "E11", "E12")})


class D:
    def __init__(s):
        s.m = json.load(open(C / "meta.json")); s.H = np.load(C / "H.npy", mmap_mode="r"); a = np.load(C / "aux.npz"); s.seq, s.F, s.ln = a["seq"], a["F"], a["ln"]
        for k in ("sid", "src", "dom", "group", "subj"):
            setattr(s, k, np.array([m[k] for m in s.m]))
        s.y = np.array([m["y"] for m in s.m]); s.gem = np.array([m["gem"] for m in s.m]); s.gid = np.unique(s.group, return_inverse=True)[1]
        s.fold = np.zeros(len(s.y), int)
        for f, (_, va) in enumerate(GroupKFold(5).split(s.y, groups=np.random.default_rng(3407).permutation(s.gid.max() + 1)[s.gid])):
            s.fold[va] = f
        s.ev_m = (s.src == "pilot") | (s.src == "held"); s.ev_v = np.isin(s.src, ["H", "T", "E12"])


def lr(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))


def fit_pred(X, y, tr, te, c=.001):
    return lr(c).fit(np.asarray(X[tr], np.float32), y[tr]).decision_function(np.asarray(X[te], np.float32))


def inner_oof(X, y, gid, tr, c=.001):
    o = np.zeros(len(tr)); X_ = np.asarray(X[tr], np.float32)
    for a, b in GroupKFold(5).split(tr, groups=np.random.default_rng(1).permutation(gid.max() + 1)[gid[tr]]):
        o[b] = lr(c).fit(X_[a], y[tr][a]).decision_function(X_[b])
    return o


def train_rows(d, f, e11, n=None, rep=0):
    tr = np.where((d.fold != f) & ((d.src != "E11") | e11))[0]
    if n is not None and n < len(tr):
        g = np.unique(d.gid[tr]); r = np.random.default_rng(1000 * rep + f); r.shuffle(g); keep, c = [], 0
        cnt = {x: v for x, v in zip(*np.unique(d.gid[tr], return_counts=True))}
        for x in g:
            if c >= n:
                break
            keep.append(x); c += cnt[x]
        tr = tr[np.isin(d.gid[tr], keep)]
    return tr


D_ = None


def job(a):
    name, f, e11, n, rep, shuf = a; d = D_; te = np.where(d.fold == f)[0]; tr = train_rows(d, f, e11, n, rep); y = d.y.copy()
    if shuf:
        y[tr] = np.random.default_rng(777 + rep + f).permutation(y[tr])
    end = d.H[:, POS_END, L16]; pre = d.H[:, POS_PRE, L28]
    if name == "end":
        s = fit_pred(end, y, tr, te)
    elif name == "pre":
        s = fit_pred(pre, y, tr, te)
    elif name in ("free", "len"):
        X = d.F if name == "free" else d.F[:, :2]; s = fit_pred(X, y, tr, te, 1.0)
    elif name in ("c1", "e1", "all"):
        parts_tr, parts_te = [], []
        if name in ("c1", "all"):
            parts_tr.append(inner_oof(pre, y, d.gid, tr)); parts_te.append(fit_pred(pre, y, tr, te))
        if name in ("e1", "all"):
            parts_tr.append(inner_oof(end, y, d.gid, tr)); parts_te.append(fit_pred(end, y, tr, te))
        s = lr(1.0).fit(np.column_stack(parts_tr + [d.F[tr]]), y[tr]).decision_function(np.column_stack(parts_te + [d.F[te]]))
    elif name == "end8":
        X = d.H[:, POS_END]; a_ = np.asarray(X[tr], np.float32).reshape(len(tr), -1); b_ = np.asarray(X[te], np.float32).reshape(len(te), -1)
        s = make_pipeline(StandardScaler(), PCA(256, whiten=True, random_state=0, svd_solver="randomized"), LogisticRegression(C=.01, max_iter=3000)).fit(a_, y[tr]).decision_function(b_)
    return name, f, e11, n, rep, shuf, te, s


def linear():
    global D_
    D_ = d = D(); jobs = []
    for name in ("end", "pre", "c1", "e1", "all", "free", "len", "end8"):
        jobs += [(name, f, True, None, 0, False) for f in range(5)]
    for name in ("end", "pre"):
        jobs += [(name, f, False, None, 0, False) for f in range(5)]
        jobs += [(name, f, True, n, rep, False) for n in (300, 600, 1160, 2000) for rep in range(2) for f in range(5)]
    for rep in range(10):
        jobs += [("end", f, True, None, rep, True) for f in range(5)]
    print(len(jobs), "jobs", flush=True); res = {}
    with mp.get_context("fork").Pool(7) as p:
        for i, (name, f, e11, n, rep, shuf, te, s) in enumerate(p.imap_unordered(job, jobs)):
            k = f"{name}|{int(e11)}|{n}|{rep}|{int(shuf)}"; res.setdefault(k, np.full(len(d.y), np.nan))[te] = s
            if i % 20 == 0:
                print(i, flush=True)
    np.savez(C / "linear.npz", **res); print("done")


def neural(smoke=False):
    import torch
    import torch.nn as nn
    d = D(); dev = "cuda" if torch.cuda.is_available() else "cpu"; END = (POS_END, L16)

    class M(nn.Module):
        def __init__(s, kind, w=64):
            super().__init__(); s.kind = kind; s.state = kind in ("mlp", "fuse", "fuse+seq"); s.tseq = kind in ("seq", "fuse+seq"); out = 0
            if s.state:
                k = 1 if kind == "mlp" else 40
                s.drop = nn.Dropout(.5); s.proj = nn.Linear(4096, w); s.pe = nn.Parameter(torch.zeros(k, w)); s.att = nn.Linear(w, 1); out += w
            if s.tseq:
                s.cnn = nn.Sequential(nn.Conv1d(7, 16, 7, 2, 3), nn.GELU(), nn.Conv1d(16, 16, 5, 2, 2), nn.GELU(), nn.Conv1d(16, 16, 5, 2, 2), nn.GELU()); s.ff = nn.Linear(11, 16); out += 32
            s.head = nn.Sequential(nn.LayerNorm(out), nn.Linear(out, 32), nn.GELU(), nn.Dropout(.3), nn.Linear(32, 1))

        def forward(s, x, q, f):
            p = []
            if s.state:
                z = s.proj(s.drop(x)) + s.pe; a = torch.softmax(s.att(torch.tanh(z)), 1); p.append((a * z).sum(1))
            if s.tseq:
                c = s.cnn(q); p += [c.mean(-1) + c.amax(-1), s.ff(f)]
            return s.head(torch.cat(p, 1)).squeeze(1)

    def xof(idx, kind):
        H = d.H
        return np.asarray(H[idx, END[0], END[1]], np.float32)[:, None] if kind == "mlp" else np.asarray(H[idx], np.float32).reshape(len(idx), 40, 4096)

    def fit(kind, tr, te, y, seed, ep=40):
        torch.manual_seed(seed); g = np.unique(d.gid[tr]); np.random.default_rng(seed).shuffle(g); hold = np.isin(d.gid[tr], g[:len(g) // 10]); fit_, val = tr[~hold], tr[hold]
        st = kind != "seq"; xmu = xsd = None
        if st:
            a = np.stack([xof(fit_[i:i + 256], kind).mean(0) for i in range(0, len(fit_), 256)]).mean(0); xmu = a[None]; b = np.stack([(xof(fit_[i:i + 256], kind) ** 2).mean(0) for i in range(0, len(fit_), 256)]).mean(0); xsd = np.sqrt(np.maximum(b - a ** 2, 1e-6))[None]
        qmu, qsd = d.seq[fit_].mean((0, 2), keepdims=True), d.seq[fit_].std((0, 2), keepdims=True) + 1e-6; fmu, fsd = d.F[fit_].mean(0), d.F[fit_].std(0) + 1e-6
        def bt(i):
            x = torch.from_numpy((xof(i, kind) - xmu) / xsd).to(dev).float() if st else None
            return x, torch.from_numpy((d.seq[i] - qmu) / qsd).to(dev).float(), torch.from_numpy((d.F[i] - fmu) / fsd).to(dev).float()
        @torch.no_grad()
        def pred(idx):
            m.eval(); o = [m(*bt(idx[i:i + 128])).cpu().numpy() for i in range(0, len(idx), 128)]; return np.concatenate(o)
        m = M(kind).to(dev); op = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=.05); loss = nn.BCEWithLogitsLoss(); best, bs, wait = -1, None, 0
        for e in range(ep):
            m.train(); o = np.random.default_rng(seed + e).permutation(fit_)
            for i in range(0, len(o), 64):
                b = o[i:i + 64]; op.zero_grad(); loss(m(*bt(b)), torch.from_numpy(y[b]).to(dev).float()).backward(); op.step()
            v = roc_auc_score(y[val], pred(val)) if len(set(y[val])) > 1 else .5
            if v > best + 1e-4:
                best, bs, wait = v, {k: t.cpu().clone() for k, t in m.state_dict().items()}, 0
            else:
                wait += 1
                if wait >= 6:
                    break
        m.load_state_dict(bs); return pred(te), best, e + 1

    if smoke:
        for kind in ("mlp", "fuse", "seq", "fuse+seq"):
            tr = train_rows(d, 0, True, 800); te = np.where(d.fold == 0)[0][:400]; yl = (d.ln > np.median(d.ln)).astype(float); s, b, e = fit(kind, tr, te, yl, 0, 10)
            print("positive control, long trace", kind, round(roc_auc_score(yl[te], s), 3), "val", round(b, 3), "epochs", e, flush=True)
        return
    f_ = C / "neural.npz"; res = dict(np.load(f_)) if f_.exists() else {}
    for kind, shuf in [("mlp", 0), ("seq", 0), ("fuse", 0), ("fuse+seq", 0), ("fuse+seq", 1)]:
        k = f"{kind}|{shuf}"
        if k in res:
            continue
        S = np.zeros(len(d.y))
        for f in range(5):
            tr = train_rows(d, f, True); te = np.where(d.fold == f)[0]; y = d.y.copy()
            if shuf:
                y[tr] = np.random.default_rng(99 + f).permutation(y[tr])
            for seed in range(2):
                s, b, e = fit(kind, tr, te, y, seed); S[te] += s / 2; print(kind, shuf, "fold", f, "seed", seed, "val", round(b, 3), "epochs", e, flush=True)
        res[k] = S; np.savez(f_, **res); print(k, "M", round(roc_auc_score(d.y[d.ev_m], S[d.ev_m]), 3), "V", round(roc_auc_score(d.y[d.ev_v], S[d.ev_v]), 3), flush=True)


def report():
    d = D(); L = np.load(C / "linear.npz"); N = np.load(C / "neural.npz") if (C / "neural.npz").exists() else {}
    o = ["# Mô hình nhẹ có học trên trạng thái Qwen (thăm dò 01/11/2026, không phải kết quả giữ riêng)", ""]
    A = lambda s, m: roc_auc_score(d.y[m], s[m]); base = L["end|1|None|0|0"]; idx = {x: np.where(d.gid == x)[0] for x in np.unique(d.gid)}
    def boot(s, m, B=2000, seed=3407):
        g = np.unique(d.gid[m]); r = np.random.default_rng(seed); pos = {x: idx[x][m[idx[x]]] for x in g}; v = []
        for _ in range(B):
            i = np.concatenate([pos[x] for x in r.choice(g, len(g))]); v.append(roc_auc_score(d.y[i], s[i]) - roc_auc_score(d.y[i], base[i]))
        return np.percentile(v, [2.5, 97.5])
    def route(s, m, k=.25):
        t = np.where(m & ~np.isnan(d.gem))[0]; r = np.zeros(len(t), bool); r[np.argsort(-s[t])[:int(k * len(t))]] = True; return float(1 - np.where(r, d.gem[t], d.y[t]).mean())
    names = {"end|1|None|0|0": "Dò-sau, tuyến tính (mốc)", "end|0|None|0|0": "Dò-sau, không có lần chạy thứ hai khi học", "pre|1|None|0|0": "Dò-trước, tuyến tính", "c1|1|None|0|0": "Dò-trước + entropy", "e1|1|None|0|0": "Dò-sau + entropy", "all|1|None|0|0": "Dò-trước + Dò-sau + entropy", "free|1|None|0|0": "Chỉ entropy và số token", "len|1|None|0|0": "Chỉ số token", "end8|1|None|0|0": "Ghép 8 lớp cuối, giảm 256 chiều"}
    nn_names = {"mlp|0": "Mô hình nhẹ: một trạng thái", "seq|0": "Mô hình nhẹ: chuỗi entropy theo token", "fuse|0": "Mô hình nhẹ: 40 trạng thái (5 vị trí × 8 lớp)", "fuse+seq|0": "Mô hình nhẹ: 40 trạng thái + chuỗi"}
    o += [f"Câu: MMMU-Pro {d.ev_m.sum()}, VMMU tự nhiên {d.ev_v.sum()}; học thêm Cạn ngân sách và lần chạy thứ hai. 5 phần theo đề hoặc câu.", "", "## So cùng phần, cùng dữ liệu học", "", "| Tín hiệu | MMMU-Pro | Hiệu với Dò-sau [KTC 95%] | VMMU | Hiệu với Dò-sau [KTC 95%] | Chuyển 25%: MMMU-Pro / VMMU |", "|---|---|---|---|---|---|"]
    allm = [(names[k], L[k]) for k in names if k in L] + [(nn_names[k], N[k]) for k in nn_names if k in N]
    for nm, s in allm:
        a, b = boot(s, d.ev_m), boot(s, d.ev_v)
        o.append(f"| {nm} | {A(s, d.ev_m):.3f} | {A(s, d.ev_m) - A(base, d.ev_m):+.3f} [{a[0]:+.3f}; {a[1]:+.3f}] | {A(s, d.ev_v):.3f} | {A(s, d.ev_v) - A(base, d.ev_v):+.3f} [{b[0]:+.3f}; {b[1]:+.3f}] | {route(s, d.ev_m):.3f} / {route(s, d.ev_v):.3f} |")
    o += ["", "## Đường học", "", "| Số dòng học | Dò-sau MMMU-Pro / VMMU | Dò-trước MMMU-Pro / VMMU |", "|---|---|---|"]
    for n in (300, 600, 1160, 2000, None):
        def mean(nm):
            ks = [k for k in L.files if k.startswith(f"{nm}|1|{n}|") and k.endswith("|0")]
            return np.mean([A(L[k], d.ev_m) for k in ks]), np.mean([A(L[k], d.ev_v) for k in ks])
        e, p = mean("end"), mean("pre"); nn = int(np.mean([len(train_rows(d, f, True, n)) for f in range(5)]))
        o.append(f"| {nn} | {e[0]:.3f} / {e[1]:.3f} | {p[0]:.3f} / {p[1]:.3f} |")
    sh = [L[k] for k in L.files if k.endswith("|1")]
    o += ["", f"Xáo nhãn phần học, Dò-sau, {len(sh)} lần: MMMU-Pro {np.mean([A(s, d.ev_m) for s in sh]):.3f}, VMMU {np.mean([A(s, d.ev_v) for s in sh]):.3f}."]
    if "fuse+seq|1" in N:
        o.append(f"Xáo nhãn, mô hình nhẹ đầy đủ, 1 lần: MMMU-Pro {A(N['fuse+seq|1'], d.ev_m):.3f}, VMMU {A(N['fuse+seq|1'], d.ev_v):.3f}.")
    second = np.where(d.src == "E11")[0]; first = {s: i for i, s in enumerate(d.sid) if d.src[i] in ("pilot", "held", "T")}; pairs = [(first[d.sid[i]], i) for i in second if d.sid[i] in first and d.y[first[d.sid[i]]] != d.y[i]]; pairs = np.array(pairs)
    o += ["", "## Cùng một câu, hai lời giải, một đúng một sai", "", f"{len(pairs)} cặp trong {sum(d.sid[i] in first for i in second)} câu có hai lời giải; lời giải sai do lần tham lam ở {int(d.y[pairs[:, 0]].sum())} cặp. Xác suất điểm của lời giải sai cao hơn; 0,5 là không đọc được gì về lời giải cụ thể.", "", "| Tín hiệu | P(điểm lời giải sai cao hơn) [KTC 95%] |", "|---|---|"]
    for nm, s in allm:
        c = s.copy(); both = np.unique(pairs); r1, r2 = pairs[:, 0], pairs[:, 1]; c[d.src == "E11"] -= np.nanmean(s[second]); c[np.isin(d.src, ["pilot", "held", "T"])] -= np.nanmean(s[np.isin(d.src, ["pilot", "held", "T"])])
        wrong, right = np.where(d.y[r1] == 1, r1, r2), np.where(d.y[r1] == 1, r2, r1); w = (c[wrong] > c[right]).astype(float) + .5 * (c[wrong] == c[right]); r = np.random.default_rng(3407); v = [w[r.integers(0, len(w), len(w))].mean() for _ in range(5000)]
        o.append(f"| {nm} | {w.mean():.3f} [{np.percentile(v, 2.5):.3f}; {np.percentile(v, 97.5):.3f}] |")
    OUT.write_text("\n".join(o) + "\n", encoding="utf-8"); print("\n".join(o))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"cache": cache, "linear": linear, "neural": lambda: neural("--smoke" in a), "report": report}[a[0]]()
