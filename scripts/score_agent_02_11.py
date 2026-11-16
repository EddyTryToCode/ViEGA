"""Experiment 5 of docs/plan_02_11.md: the agent's confidence on fresh Vietnamese traces. Written before the traces exist.
Agent: belief from the free signals and the sword (Dò-trước, entropy, Dò-sau at the chosen layers), then a budget of 30% stored Gemini answers spent on the questions where the belief is closest to 0.5, then the belief refitted with the agreement flag. Fitted on development data minus every item of the test fold's exams; fresh labels are never used for fitting.
Main hypothesis, one-sided, alpha 0.05: cross-entropy of the agent is lower than spending the same budget on random questions (exact expectation over random choices), resampling exams.
Reported, not tested: internal belief without any external model, each tool alone, other budgets, calibration error, recalibration on a 10% random check with the agreement flag as a stand-in label (no true answers).
  python scripts/score_agent_02_11.py --dry-run   # E12 as pseudo fresh, removed from training, code path and power only
  python scripts/score_agent_02_11.py --run       # ONCE, E13 traces and states_i -> results/thesis/tables/viega/prereg_02_11_agent.md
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as A
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_light_model_01_11 as M  # noqa: E402
from src.thesis import paths  # noqa: E402

P = M.P; OUT = paths.TABLES_DIR / "viega" / "prereg_02_11_agent.md"; CHOICE = OUT.with_name("layer_choice_02_11.json"); LAY = [6, 12, 16, 20, 24, 28, 32, 36]; a_ = lambda r: (r.get("parsed_answer") or "").strip().upper(); ce = lambda p, t: -(t * np.log2(np.clip(p, 1e-4, 1 - 1e-4)) + (1 - t) * np.log2(1 - np.clip(p, 1e-4, 1 - 1e-4)))
d = M.D(); RUN = {"pilot": "E4/thinking/C0", "held": "E4/thinking/C0", "H": "E1/thinking/C0", "X": "E5/thinking/C0", "T": "E3/thinking/C0", "E12": "E12/thinking/SC1"}; gm, gv = P.ap.preds("E4/gemini_flash/C0"), P.vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl"); G = {**gm, **gv}; pr = {r: P.ap.preds(r) for r in set(RUN.values())}
agree = np.full(len(d.y), np.nan)
for i in range(len(d.y)):
    if d.src[i] in RUN and d.sid[i] in G and a_(G[d.sid[i]]) and a_(pr[RUN[d.src[i]]][d.sid[i]]):
        agree[i] = float(a_(pr[RUN[d.src[i]]][d.sid[i]]) == a_(G[d.sid[i]]))
T = F_ = None


def lr(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))


def job(a):
    f, tr_mask, Lp, Le = a; tr = np.where(tr_mask)[0]; te = np.where(F_ == f)[0]; gid = d.gid[tr]; pre = np.asarray(d.H[tr, 0, Lp], np.float32); end = np.asarray(d.H[tr, 4, Le], np.float32); y = d.y[tr]; op, oe = np.zeros(len(tr)), np.zeros(len(tr))
    for x, z in GroupKFold(5).split(tr, groups=np.random.default_rng(1).permutation(gid.max() + 1)[gid]):
        op[z] = lr(.001).fit(pre[x], y[x]).decision_function(pre[z]); oe[z] = lr(.001).fit(end[x], y[x]).decision_function(end[z])
    end16 = np.asarray(d.H[tr, 4, 2], np.float32); pt, et = lr(.001).fit(pre, y).decision_function(T["pre"][te]), lr(.001).fit(end, y).decision_function(T["end"][te]); Ft, Fe = d.F[tr], T["F"][te]; ag = agree[tr]; ok = ~np.isnan(ag); out = {}
    def fit(cols_tr, cols_te, m=None):
        m = np.ones(len(tr), bool) if m is None else m; Xt = np.column_stack(cols_tr)[m]; return LogisticRegression(C=1., max_iter=3000).fit(StandardScaler().fit_transform(Xt), y[m]), StandardScaler().fit(Xt), np.column_stack(cols_te)
    def run(cols_tr, cols_te, m=None):
        c, sc, Xe = fit(cols_tr, cols_te, m); return c.predict_proba(sc.transform(Xe))[:, 1]
    out["end16"] = lr(.001).fit(end16, y).predict_proba(T["end16"][te])[:, 1]; out["pre"], out["end"] = run([op], [pt]), run([oe], [et]); out["free"] = run([op, Ft], [pt, Fe]); out["internal"] = run([op, oe, Ft], [pt, et, Fe]); out["gem"] = run([ag[ok]], [T["agree"][te]], None) if False else LogisticRegression(C=1.).fit(ag[ok, None], y[ok]).predict_proba(T["agree"][te, None])[:, 1]; out["all"] = run([op, oe, Ft, ag], [pt, et, Fe, T["agree"][te]], ok)
    return f, te, out


def main():
    global T, F_
    ag = argparse.ArgumentParser(); m = ag.add_mutually_exclusive_group(required=True); m.add_argument("--dry-run", action="store_true"); m.add_argument("--run", action="store_true"); a = ag.parse_args(); tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking", local_files_only=True)
    if a.run:
        assert not OUT.exists(), "scored already"; ch = json.load(open(CHOICE)); Lp, Le = ch["trước khi nghĩ"]["chosen"], ch["sau khi nghĩ"]["chosen"]; run, sd, tag, drop = "E13/thinking/SC1", "states_i", "E13__thinking__SC1", []
    else:
        Lp, Le = 28, 20; run, sd, tag, drop = "E12/thinking/SC1", "states_e12", "E12__thinking__SC1", ["E12"]
    assert Lp in LAY and Le in LAY, "plan section 9: read the chosen layer for development data first"; Lpi, Lei = LAY.index(Lp), LAY.index(Le); rec = P.ap.preds(run); rows = []
    for s, r in rec.items():
        f = P.ap.PD / sd / tag / f"{s}.npz"
        if not f.exists() or s not in G or not a_(G[s]) or not a_(r):
            continue
        z = np.load(f); li = json.loads(str(z["meta"]))["layers"]; tok = np.nan_to_num(z["tok"].astype(np.float32), posinf=50, neginf=-50); piece = [tk.decode([t]) for t in tk(r.get("reasoning_content") or "", add_special_tokens=False)["input_ids"][:len(tok)]]; piv = np.array([bool(P.E.PIVOT.match(p)) for p in piece] + [False] * (len(tok) - len(piece)), bool)
        rows.append(dict(sid=s, pre=z["H"][0, li.index(Lp)].astype(np.float32), end=z["H"][4, li.index(Le)].astype(np.float32), end16=z["H"][4, li.index(16)].astype(np.float32), F=P.E.entropy_features(tok, piv, len(tok), 10 ** 6), y=P.wr(r), agree=float(a_(r) == a_(G[s])), gem=P.wr(G[s])))
    T = {k: np.array([x[k] for x in rows]) for k in ("pre", "end", "end16", "F", "y", "agree", "gem", "sid")}; y = T["y"]; ex = np.array([P.exam(s) for s in T["sid"]]); gid = np.unique(ex, return_inverse=True)[1]; F_ = np.zeros(len(y), int)
    for f, (_, va) in enumerate(GroupKFold(5).split(y, groups=np.random.default_rng(3407).permutation(gid.max() + 1)[gid])):
        F_[va] = f
    base = (d.src != "E11") & ~np.isin(d.src, drop) & ~np.isnan(np.where(d.src == "X", 0, agree)); jobs = [(f, base & ~np.isin(d.group, list(set(ex[F_ == f]))), Lpi, Lei) for f in range(5)]; Pr = {}
    with mp.get_context("fork").Pool(5) as pool:
        for f, te, out in pool.imap_unordered(job, jobs):
            for k, v in out.items():
                Pr.setdefault(k, np.zeros(len(y)))[te] = v
    p0, p1 = Pr["internal"], Pr["all"]; u = np.unique(gid); pos = {x: np.where(gid == x)[0] for x in u}; r = np.random.default_rng(3407)
    def ece(p, t, n=10):
        e = np.linspace(0, 1, n + 1); return sum((((p >= e[i]) & (p < e[i + 1])).sum() / len(p)) * abs(t[(p >= e[i]) & (p < e[i + 1])].mean() - p[(p >= e[i]) & (p < e[i + 1])].mean()) for i in range(n) if ((p >= e[i]) & (p < e[i + 1])).any())
    def agent(k):
        n = int(k * len(y)); on = np.zeros(len(y), bool); on[np.argsort(np.abs(p0 - .5))[:n]] = True; return np.where(on, p1, p0), on
    o = ["# Độ tự tin của tác tử trên lời giải mới (chấm một lần)" if a.run else "# CHẠY THỬ MÃ: câu mới của lần trước giả làm tập kiểm tra. Không phải kết quả.", "", f"{len(y)} câu, {len(u)} đề; Qwen sai {y.mean():.3f}; Gemini đã lưu, sai {T['gem'].mean():.3f}; khác đáp án {(1 - T['agree']).mean():.3f}. Lớp trước khi nghĩ {Lp}, sau khi nghĩ {Le}.", "", "| Tín hiệu | AUROC | Entropy chéo (bit) | Sai số hiệu chỉnh |", "|---|---|---|---|"]
    for nm, k in (("Dò-trước", "pre"), ("Dò-sau", "end"), ("Dò-trước + entropy", "free"), ("Nội bộ: Dò-trước + entropy + Dò-sau", "internal"), ("Chỉ so đáp án Gemini", "gem"), ("Tất cả, kiểm mọi câu", "all")):
        o.append(f"| {nm} | {A(y, Pr[k]):.3f} | {ce(Pr[k], y).mean():.3f} | {ece(Pr[k], y):.3f} |")
    o += ["", "| Ngân sách | Tác tử: AUROC, CE, sai số hiệu chỉnh | Ngẫu nhiên: CE | Hiệu CE [KTC 95%] |", "|---|---|---|---|"]
    for k in (.1, .2, .3, .5):
        q, on = agent(k); per = ce(q, y) - ((1 - k) * ce(p0, y) + k * ce(p1, y)); v = np.array([per[np.concatenate([pos[x] for x in r.choice(u, len(u))])].mean() for _ in range(5000)]); o.append(f"| {k:.0%} | {A(y, q):.3f}, {ce(q, y).mean():.3f}, {ece(q, y):.3f} | {((1 - k) * ce(p0, y) + k * ce(p1, y)).mean():.3f} | {per.mean():+.4f} [{np.percentile(v, 2.5):+.4f}; {np.percentile(v, 97.5):+.4f}] |")
        if k == .3:
            pv = float((v >= 0).mean()); verdict = f"**Giả thuyết chính, ngân sách 30%:** hiệu {per.mean():+.4f} bit, p một phía {pv:.4f}: {'ĐẠT' if pv < .05 else 'KHÔNG ĐẠT'}."
    def logit(x):
        x = np.clip(x, 1e-4, 1 - 1e-4); return np.log(x / (1 - x))
    pseudo = 1 - T["agree"]; rc = {}
    for nm, b in (("Nội bộ", p0), ("Dò-sau", Pr["end"])):
        v = []
        for sd_ in range(50):
            g = np.random.default_rng(sd_); i = g.choice(len(y), int(.1 * len(y)), replace=False); rest = np.setdiff1d(np.arange(len(y)), i); c = LogisticRegression(C=1e4).fit(logit(b[i])[:, None], pseudo[i]); q = c.predict_proba(logit(b)[:, None])[:, 1]; v.append((A(y[rest], q[rest]), ce(q[rest], y[rest]).mean(), ece(q[rest], y[rest])))
        rc[nm] = np.mean(v, 0); o.append(f"Hiệu chỉnh lại bằng cách kiểm 10% câu ngẫu nhiên, lấy khác đáp án Gemini làm nhãn tạm, không dùng đáp án thật, {nm}, 50 lần: AUROC {rc[nm][0]:.3f}, CE {rc[nm][1]:.3f}, sai số hiệu chỉnh {rc[nm][2]:.3f}.")
    q30, _ = agent(.3); cov = []
    for nm, s_ in (("Nội bộ", p0), ("Tác tử, ngân sách 30%", q30)):
        order = np.argsort(s_); cov.append(f"{nm}: " + ", ".join(f"giữ {c:.0%} đúng {1 - y[order[:int(c * len(y))]].mean():.3f}" for c in (.5, .7, .9)))
    dl = np.array([A(y[i], Pr["end"][i]) - A(y[i], Pr["end16"][i]) for i in (np.concatenate([pos[x] for x in r.choice(u, len(u))]) for _ in range(2000))]); o += ["", "Độ chính xác trên phần câu tự tin nhất (toàn bộ đúng " + f"{1 - y.mean():.3f}" + "): " + "; ".join(cov) + ".", f"Sau khi nghĩ, lớp {Le} so với lớp 16 đã đăng ký: {A(y, Pr['end']):.3f} và {A(y, Pr['end16']):.3f}, hiệu {A(y, Pr['end']) - A(y, Pr['end16']):+.3f} [{np.percentile(dl, 2.5):+.3f}; {np.percentile(dl, 97.5):+.3f}]."]
    o += ["", verdict]; text = "\n".join(o) + "\n"; print(text)
    if a.run:
        OUT.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
