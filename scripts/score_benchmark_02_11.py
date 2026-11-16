"""The one table of docs/benchmark_02_11.md. Every tool and every agent, the same rows, the same metrics.
Fit on train (stacking through out-of-fold scores by exam); report on val. With --test, fit on train + val, calibrate on out-of-fold train + val scores, score the test sets once.
  python scripts/score_benchmark_02_11.py --val
  python scripts/score_benchmark_02_11.py --test    # ONCE -> results/thesis/tables/viega/benchmark_test_02_11.md
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression as LR
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_light_model_01_11 as M  # noqa: E402
from src.thesis import bench, paths  # noqa: E402

P = M.P; PD = P.ap.PD; LAY = [6, 12, 16, 20, 24, 28, 32, 36]; OUT = paths.TABLES_DIR / "viega"; a_ = lambda r: (r.get("parsed_answer") or "").strip().upper(); logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); RUN = {"pilot": "E4/thinking/C0", "held": "E4/thinking/C0", "H": "E1/thinking/C0", "X": "E5/thinking/C0", "T": "E3/thinking/C0", "E12": "E12/thinking/SC1", "E11": "E11/thinking/SC1"}
S = bench.load_split(); G = {**P.ap.preds("E4/gemini_flash/C0"), **P.vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")}


def self_grade():
    """P(right) with the code where 1 means right: stored ask and swap for the first 608 items, ask1 for the others."""
    import make_modal_ask_02_11 as K
    o = {}
    for root, tag, fixed in (("states_ask", "ask", None), ("states_ask2", "swap", "swap"), ("states_ask1", "ask1", 0)):
        for f in sorted((PD / root / tag).glob("*.npz")) if (PD / root / tag).exists() else []:
            s = f.name[:-4]; c = fixed if fixed == 0 else (K.code(s) if fixed is None else 1 - K.code(s))
            if c == 0:
                L = json.loads(str(np.load(f)["letters"])); o[s] = L.get("1", 0) / (L.get("1", 0) + L.get("2", 0) + 1e-12)
    return o


def load():
    d = M.D(); pr = {r: P.ap.preds(r) for r in set(RUN.values())}; n = len(d.y); split = np.array([S.get(s, "none") for s in d.sid], dtype="<U16"); split[d.src == "E11"] = np.where(split[d.src == "E11"] == "train", "train_extra", "none"); split[(d.src == "X") & (split == "train")] = "train_x"; rec = [pr[RUN[d.src[i]]][d.sid[i]] for i in range(n)]
    sg = self_grade(); selfp = np.array([sg.get(d.sid[i], np.nan) if d.src[i] != "E11" else np.nan for i in range(n)]); gem = np.array([float(a_(rec[i]) != a_(G[d.sid[i]])) if d.sid[i] in G and a_(G[d.sid[i]]) and a_(rec[i]) else np.nan for i in range(n)])
    def judge():
        p, h = np.full(n, np.nan), np.zeros((n, 4096), np.float32)
        for i in range(n):
            f = PD / "judge" / RUN[d.src[i]].replace("/", "__") / f"{d.sid[i]}.npz"
            if f.exists():
                z = np.load(f); p[i] = float(z["ptrue"]); h[i] = z["H"][3].astype(np.float32)
        return p, h
    def gate(dirn, frac=.75):
        rows = {}
        for i in range(n):
            if d.src[i] == "E11":
                continue
            f = PD / dirn / RUN[d.src[i]].replace("/", "__") / f"{d.sid[i]}.npz"
            if f.exists():
                z = np.load(f); rows[i] = z["H"][0, int(frac * z["H"].shape[1]) - 1].astype(np.float32)
        dim = len(next(iter(rows.values()))); a = np.zeros((n, dim), np.float32); ok = np.zeros(n, bool)
        for i, v in rows.items():
            a[i] = v; ok[i] = True
        return a, ok
    jp, jh = judge(); g2, o2 = gate("states_2b"); g4, o4 = gate("states_4b_pre")
    return dict(d=d, split=split, rec=rec, selfp=selfp, gem=gem, jp=jp, jh=jh, g2=g2, o2=o2, g4=g4, o4=o4, text=[(r.get("reasoning_content") or "")[-6000:] for r in rec])


def ofold(X, y, g, fit_rows, c):
    """Out-of-fold scores on fit_rows by exam, and a final model on all of them."""
    s = np.full(len(y), np.nan); X_ = np.asarray(X[fit_rows], np.float32); y_ = y[fit_rows]; gg = g[fit_rows]
    for a, b in GroupKFold(5).split(y_, groups=np.random.default_rng(3407).permutation(g.max() + 1)[gg]):
        s[fit_rows[b]] = make_pipeline(StandardScaler(), LR(C=c, max_iter=3000)).fit(X_[a], y_[a]).decision_function(X_[b])
    return s, make_pipeline(StandardScaler(), LR(C=c, max_iter=3000)).fit(X_, y_)


JOB = {}


def tool_job(name):
    T, d, fit_rows, rest = JOB["T"], JOB["T"]["d"], JOB["fit"], JOB["rest"]; y, g = d.y, d.gid; s = np.full(len(y), np.nan)
    if name in ("pre28", "end16", "end20", "pre24"):
        X = {"pre28": d.H[:, 0, 5], "pre24": d.H[:, 0, 4], "end16": d.H[:, 4, 2], "end20": d.H[:, 4, 3]}[name]; oof, m = ofold(X, y, g, fit_rows, .001); s = oof; s[rest] = m.decision_function(np.asarray(X[rest], np.float32))
    elif name == "entropy":
        oof, m = ofold(d.F, y, g, fit_rows, 1.); s = oof; s[rest] = m.decision_function(d.F[rest])
    elif name == "token":
        X = np.log1p(d.ln)[:, None]; oof, m = ofold(X, y, g, fit_rows, 1.); s = oof; s[rest] = m.decision_function(X[rest])
    elif name == "judge_state":
        ok = T["jp"] == T["jp"]; fr = fit_rows[ok[fit_rows]]; oof, m = ofold(T["jh"], y, g, fr, .001); s = oof; re = rest[ok[rest]]; s[re] = m.decision_function(T["jh"][re])
    elif name in ("gate2b", "gate4b"):
        X, ok = (T["g2"], T["o2"]) if name == "gate2b" else (T["g4"], T["o4"]); fr = fit_rows[ok[fit_rows]]; oof, m = ofold(X, y, g, fr, .001); s = oof; re = rest[ok[rest]]; s[re] = m.decision_function(X[re])
    elif name == "text":
        tx = T["text"]; gg = g[fit_rows]; yy = y[fit_rows]; docs = [tx[i] for i in fit_rows]
        for a, b in GroupKFold(5).split(yy, groups=np.random.default_rng(3407).permutation(g.max() + 1)[gg]):
            v = TfidfVectorizer(max_features=80000, ngram_range=(1, 2), sublinear_tf=True, min_df=3, dtype=np.float32); s[fit_rows[b]] = LR(C=1., max_iter=400).fit(v.fit_transform([docs[i] for i in a]), yy[a]).decision_function(v.transform([docs[i] for i in b]))
        v = TfidfVectorizer(max_features=80000, ngram_range=(1, 2), sublinear_tf=True, min_df=3, dtype=np.float32); m = LR(C=1., max_iter=400).fit(v.fit_transform(docs), yy); s[rest] = m.decision_function(v.transform([tx[i] for i in rest]))
    return name, s


def table(tools, y, group, masks):
    rows = ["| Phương pháp | Bộ | Câu | Sai | AUROC | AURC | Đúng khi giữ 50 / 70 / 90% | ECE | NLL |", "|---|---|---|---|---|---|---|---|---|"]
    for nm, (s, p) in tools.items():
        for k, m in masks.items():
            q = m & np.isfinite(s)
            if q.sum() < 30:
                continue
            r = bench.metrics(y[q], s[q], None if p is None else p[q]); rows.append(f"| {nm} | {k} | {r['n']} | {r['error']:.3f} | {r['auroc']:.3f} | {r['aurc']:.3f} | {r['acc@50']:.3f} / {r['acc@70']:.3f} / {r['acc@90']:.3f} | {r.get('ece', float('nan')):.3f} | {r.get('nll', float('nan')):.3f} |")
    return rows


def main():
    ag = argparse.ArgumentParser(); mx = ag.add_mutually_exclusive_group(required=True); mx.add_argument("--val", action="store_true"); mx.add_argument("--test", action="store_true"); a = ag.parse_args()
    if a.test:
        raise SystemExit("--test is enabled only after the lock in docs/benchmark_02_11_lock.md")
    T = load(); d, split = T["d"], T["split"]; y, g = d.y, d.gid; fit = np.where(np.isin(split, ["train", "train_x", "train_extra"]))[0]; ev = np.where(split == "val")[0]; stack = np.where(split == "train")[0]; JOB.update(T=T, fit=fit, rest=ev); names = ["pre28", "pre24", "end16", "end20", "entropy", "token", "judge_state", "gate2b", "gate4b", "text"]; Sc = {}
    with mp.get_context("fork").Pool(7) as p:
        for name, s in p.imap_unordered(tool_job, names):
            Sc[name] = s; print("tool", name, flush=True)
    Sc["self"] = -logit(T["selfp"]); Sc["judge"] = -logit(T["jp"]); Sc["gem"] = T["gem"]; np.savez_compressed(M.C / "bench_scores_val.npz", **Sc)
    masks = {"MMMU-Pro": (split == "val") & (d.dom == "M"), "VMMU": (split == "val") & (d.dom == "V"), "Gộp": split == "val"}; names_vn = {"token": "Số token", "entropy": "Entropy kiểu DeepConf", "self": "Tự chấm kèm lời giải", "pre28": "Dò-trước, lớp 28", "end16": "Dò-sau, lớp 16", "end20": "Dò-sau, lớp 20", "text": "Chữ của lời giải", "judge": "Giám khảo khác họ, tự chấm", "judge_state": "Giám khảo khác họ, bộ dò", "gate2b": "Gác cổng Qwen 2B", "gate4b": "Gác cổng Qwen 4B", "gem": "So đáp án Gemini"}
    SETS = {"Không đọc lại: Dò-trước + entropy + chữ": ["pre28", "entropy", "text"], "Một lượt đọc: thêm Dò-sau + tự chấm": ["pre28", "entropy", "text", "end20", "self"], "Thêm giám khảo": ["pre28", "entropy", "text", "end20", "self", "judge", "judge_state"]}; tools = {names_vn[k]: (Sc[k], None) for k in names_vn}
    ok = lambda cols, rows: rows[np.all([np.isfinite(Sc[c][rows]) for c in cols], 0)]
    def head(cols, kind="lr"):
        tr = ok(cols, stack); te = ok(cols, ev); X = np.column_stack([Sc[c] for c in cols]); s = np.full(len(y), np.nan); p = np.full(len(y), np.nan); m = make_pipeline(StandardScaler(), LR(C=1., max_iter=3000)) if kind == "lr" else HistGradientBoostingClassifier(max_depth=2, learning_rate=.05, max_iter=120, random_state=0); m.fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]; s[te] = logit(p[te]); return s, p
    for nm, cols in SETS.items():
        tools["Tác tử: " + nm] = head(cols)
    tools["Tác tử, cây quyết định: Một lượt đọc"] = head(SETS["Một lượt đọc: thêm Dò-sau + tự chấm"], "gb"); tools["Tác tử: Một lượt đọc + Gemini, kiểm mọi câu"] = head(SETS["Một lượt đọc: thêm Dò-sau + tự chấm"] + ["gem"])
    o = ["# Bộ chuẩn, phần Val (docs/benchmark_02_11.md)", "", f"Học trên Train: {(split == 'train').sum()} câu, thêm Cạn ngân sách {(split == 'train_x').sum()} và lần chạy thứ hai {(split == 'train_extra').sum()} cho các bộ dò. Tự chấm có trên {np.isfinite(Sc['self'][ev]).sum()}/{len(ev)} câu Val và {np.isfinite(Sc['self'][stack]).sum()}/{len(stack)} câu Train. Mọi hàng trên đúng những câu có công cụ đó; bảng so sánh dưới dùng chung một nhóm câu.", ""] + table(tools, y, g, masks)
    common = np.all([np.isfinite(s) for k_, (s, _) in tools.items() if "Gác cổng" not in k_], 0) & (split == "val")  # the gatekeepers have no state yet for E12 pages; they are compared on their own rows; o += ["", f"## So cặp trên đúng cùng {common.sum()} câu Val có mọi công cụ", "", "| Phương pháp | MMMU-Pro AUROC / AURC | VMMU AUROC / AURC | Gộp AUROC / AURC |", "|---|---|---|---|"]
    for nm, (s, _) in tools.items():
        if "Gác cổng" in nm:
            continue
        cell = []
        for k in ("M", "V", None):
            q = common & ((d.dom == k) if k else True); cell.append(f"{bench._rank_auc(y[q], s[q]):.3f} / {bench.aurc(y[q], s[q]):.3f}" if q.sum() > 30 else "–")
        o.append(f"| {nm} | {' | '.join(cell)} |")
    ref = tools["Dò-sau, lớp 20"][0]; o += ["", "## So với Dò-sau lớp 20, cùng các câu, lấy mẫu lại theo đề", "", "| Phương pháp | AUROC gộp | AURC gộp |", "|---|---|---|"]; idx = np.where(common)[0]; gr = g[idx]
    for nm, (s, _) in tools.items():
        if s is ref or "Gác cổng" in nm:
            continue
        c1, _ = bench.boot_diff(lambda i: bench._rank_auc(y[idx[i]], s[idx[i]]) - bench._rank_auc(y[idx[i]], ref[idx[i]]), gr, 800); c2, _ = bench.boot_diff(lambda i: bench.aurc(y[idx[i]], s[idx[i]]) - bench.aurc(y[idx[i]], ref[idx[i]]), gr, 800); o.append(f"| {nm} | {bench._rank_auc(y[idx], s[idx]) - bench._rank_auc(y[idx], ref[idx]):+.3f} [{c1[0]:+.3f}; {c1[1]:+.3f}] | {bench.aurc(y[idx], s[idx]) - bench.aurc(y[idx], ref[idx]):+.4f} [{c2[0]:+.4f}; {c2[1]:+.4f}] |")
    gm = np.isfinite(Sc["gate2b"]) & np.isfinite(Sc["pre28"]) & (split == "val"); o += ["", f"## Người gác cổng trên {gm.sum()} câu Val có ảnh (không gồm câu mới VMMU), so với Dò-trước 8B", "", "| Bộ | Câu | 2B | 4B | 8B lớp 28 | 2B − 8B [KTC 95%] | 4B − 8B [KTC 95%] |", "|---|---|---|---|---|---|---|"]
    for k, m_ in (("MMMU-Pro", gm & (d.dom == "M")), ("VMMU", gm & (d.dom == "V"))):
        i_ = np.where(m_)[0]; c2, _ = bench.boot_diff(lambda i: bench._rank_auc(y[i_[i]], Sc["gate2b"][i_[i]]) - bench._rank_auc(y[i_[i]], Sc["pre28"][i_[i]]), g[i_], 800); c4, _ = bench.boot_diff(lambda i: bench._rank_auc(y[i_[i]], Sc["gate4b"][i_[i]]) - bench._rank_auc(y[i_[i]], Sc["pre28"][i_[i]]), g[i_], 800); o.append(f"| {k} | {len(i_)} | {bench._rank_auc(y[i_], Sc['gate2b'][i_]):.3f} | {bench._rank_auc(y[i_], Sc['gate4b'][i_]):.3f} | {bench._rank_auc(y[i_], Sc['pre28'][i_]):.3f} | {c2[0]:+.3f}; {c2[1]:+.3f} | {c4[0]:+.3f}; {c4[1]:+.3f} |")
    text = "\n".join(o) + "\n"; (OUT / "benchmark_val_02_11.md").write_text(text, encoding="utf-8"); print(text)


if __name__ == "__main__":
    main()
