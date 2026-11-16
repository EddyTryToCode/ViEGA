"""The final score of docs/benchmark_02_11.md, with the choices frozen in docs/benchmark_02_11_lock.md.
Probes fit on the fit rows, the head fit on out-of-fold tool scores, everything applied to the evaluation rows through one code path.
  python scripts/score_test_02_11.py --dry-run    # fit on Train, evaluate Val through the same path -> scratch table, no test rows read
  python scripts/score_test_02_11.py --check-gate <gate_dir>  # the test reader on 30 stored items against the stored features
  python scripts/score_test_02_11.py --test       # ONCE, needs the lock -> results/thesis/tables/viega/benchmark_test_02_11.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from scipy.stats import beta
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression as LR
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_benchmark_02_11 as B  # noqa: E402
from src.thesis import bench  # noqa: E402

M, P = B.M, B.P; logit = B.logit; L_ST = [6, 12, 16, 20, 24, 28, 32, 36]; CHOSEN = dict(pre=24, end=24); REF = "Dò-sau, lớp 24"; NO_READ = ["pre", "entropy", "text"]; ONE_READ = NO_READ + ["end", "self"]; BUDGETS = (.1, .3, .5); PRIMARY_BUDGET = .3; ALPHAS = (.1, .15, .2, .3)
LOCK = R / "docs/benchmark_02_11_lock.md"; TEST_DIR = R / "results/thesis/viega/test_02_11"; STATES = P.ap.PD / "states_test/test"; NAMES = {"token": "Số token", "entropy": "Entropy kiểu DeepConf", "self": "Tự chấm kèm lời giải", "pre": "Dò-trước, lớp 24", "end": REF, "end16": "Dò-sau, lớp 16 (đã đăng ký)", "text": "Chữ của lời giải"}
JOB = {}


def self_of(letters):
    return letters.get("1", 0) / (letters.get("1", 0) + letters.get("2", 0) + 1e-12)


def entropy_of(tok, trace, tk):
    tok = np.nan_to_num(tok.astype(np.float32), posinf=50, neginf=-50); piece = [tk.decode([t]) for t in tk(trace or "", add_special_tokens=False)["input_ids"][:len(tok)]]; piv = np.array([bool(P.E.PIVOT.match(x)) for x in piece] + [False] * (len(tok) - len(piece)), bool); return P.E.entropy_features(tok, piv, len(tok), 10 ** 6), len(tok)


def read_state(f, trace, tk):
    """Test reader: position 0 is before thinking, 3 is "{", the asked token is 4."""
    z = np.load(f); m = json.loads(str(z["meta"])); ix = {L: m["layers"].index(L) for L in (16, CHOSEN["pre"], CHOSEN["end"])}; assert m["ans_tok"].strip().endswith("{"), m["ans_tok"]
    F, n = entropy_of(z["tok"], trace, tk); return dict(pre=z["H"][0, ix[CHOSEN["pre"]]].astype(np.float32), end=z["H"][3, ix[CHOSEN["end"]]].astype(np.float32), end16=z["H"][3, ix[16]].astype(np.float32), F=F, ln=n, self=self_of(json.loads(str(z["letters"]))))


def test_rows():
    """Reading the labels here is the scoring: only --test calls this."""
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking", local_files_only=True); S = B.S; recs = {}
    for f in ("p0.jsonl", "p1.jsonl"):
        for l in open(TEST_DIR / f):
            r = json.loads(l); recs[r["sample_id"]] = r
    sid = sorted(recs); rows = [read_state(STATES / f"{s}.npz", recs[s]["reasoning_content"], tk) for s in sid]; a_ = B.a_
    return dict(sid=np.array(sid), part=np.array([S[s] for s in sid], dtype="<U16"), y=np.array([float(P.wr(recs[s])) for s in sid]), pre=np.stack([r["pre"] for r in rows]), end=np.stack([r["end"] for r in rows]), end16=np.stack([r["end16"] for r in rows]), F=np.array([r["F"] for r in rows]), ln=np.array([r["ln"] for r in rows], float), selfp=np.array([r["self"] for r in rows]), text=[(recs[s].get("reasoning_content") or "")[-6000:] for s in sid], gem=np.array([float(a_(recs[s]) != a_(B.G[s])) if s in B.G and a_(B.G[s]) and a_(recs[s]) else np.nan for s in sid]), gw=np.array([float(P.wr(B.G[s])) if s in B.G else np.nan for s in sid]), group=np.array([bench.exam(s) for s in sid]))


def groups_folds(g, seed=3407):
    return list(GroupKFold(5).split(g, groups=np.random.default_rng(seed).permutation(g.max() + 1)[g]))


def dense(name):
    Xf, y, g, Xe, c = JOB["dense"][name]; s = np.full(len(y), np.nan); fit_c = lambda: make_pipeline(StandardScaler(), LR(C=c, max_iter=3000))
    for a, b in groups_folds(g):
        s[b] = fit_c().fit(np.asarray(Xf[a], np.float32), y[a]).decision_function(np.asarray(Xf[b], np.float32))
    return name, s, fit_c().fit(np.asarray(Xf, np.float32), y).decision_function(np.asarray(Xe, np.float32))


def text_tool(docs, y, g, docs_e):
    s = np.full(len(y), np.nan); mk = lambda: TfidfVectorizer(max_features=80000, ngram_range=(1, 2), sublinear_tf=True, min_df=3, dtype=np.float32)
    for a, b in groups_folds(g):
        v = mk(); s[b] = LR(C=1., max_iter=400).fit(v.fit_transform([docs[i] for i in a]), y[a]).decision_function(v.transform([docs[i] for i in b]))
    v = mk(); return s, LR(C=1., max_iter=400).fit(v.fit_transform(docs), y).decision_function(v.transform(docs_e))


def fit_tools(Dt, fit, E):
    """Dt: the development data. fit: rows that train the probes. E: evaluation rows."""
    d = Dt["d"]; y, g = d.y[fit], d.gid[fit]; JOB["dense"] = {"pre": (d.H[fit, 0, L_ST.index(CHOSEN["pre"])], y, g, E["pre"], .001), "end": (d.H[fit, 4, L_ST.index(CHOSEN["end"])], y, g, E["end"], .001), "end16": (d.H[fit, 4, 2], y, g, E["end16"], .001), "entropy": (d.F[fit], y, g, E["F"], 1.), "token": (np.log1p(d.ln[fit])[:, None], y, g, np.log1p(E["ln"])[:, None], 1.)}; oof, sc = {}, {}
    with mp.get_context("fork").Pool(5) as p:
        for name, s, se in p.imap_unordered(dense, list(JOB["dense"])):
            oof[name], sc[name] = s, se; print("tool", name, flush=True)
    oof["text"], sc["text"] = text_tool([Dt["text"][i] for i in fit], y, g, E["text"]); oof["self"], sc["self"] = -logit(Dt["selfp"][fit]), -logit(E["selfp"]); oof["gem"], sc["gem"] = Dt["gem"][fit], E["gem"]; return oof, sc


def boot(fn, g, n=4000):
    c, b = bench.boot_diff(fn, g, n); return c, b


def p_less(fn, g, n=4000, seed=3407):
    """Share of exam resamples where the difference is not below 0: one-sided p for "lower is better"."""
    u = np.unique(g); pos = {x: np.where(g == x)[0] for x in u}; r = np.random.default_rng(seed); v = np.array([fn(np.concatenate([pos[x] for x in r.choice(u, len(u))])) for _ in range(n)]); return float((v >= 0).mean()), np.percentile(v, [2.5, 97.5])


def evaluate(Dt, fit, stack_mask, E, title, sets, clean, vi_key):
    """stack_mask over fit: rows whose out-of-fold scores fit the head. sets: name -> evaluation mask."""
    oof, sc = fit_tools(Dt, fit, E); y_f = Dt["d"].y[fit]; g_f = Dt["d"].gid[fit]; y, g = E["y"], E["gid"]; o = [f"# {title}", ""]
    def head(cols):
        rows = np.where(stack_mask & np.all([np.isfinite(oof[c]) for c in cols], 0))[0]; Xf = np.column_stack([oof[c] for c in cols]); Xe = np.column_stack([sc[c] for c in cols]); mk = lambda: make_pipeline(StandardScaler(), LR(C=1., max_iter=3000)); m = mk().fit(Xf[rows], y_f[rows]); p = np.full(len(y), np.nan); ok = np.all(np.isfinite(Xe), 1); p[ok] = m.predict_proba(Xe[ok])[:, 1]; po = np.full(len(y_f), np.nan)
        for a, b in groups_folds(g_f[rows]):
            po[rows[b]] = mk().fit(Xf[rows[a]], y_f[rows[a]]).predict_proba(Xf[rows[b]])[:, 1]
        return p, po
    P0, P0o = head(NO_READ); P1, P1o = head(ONE_READ); PG, _ = head(ONE_READ + ["gem"]); PN, _ = head(NO_READ + ["gem"])
    tools = {NAMES[k]: (sc[k], None) for k in NAMES}; tools["Tác tử nội bộ: không đọc lại"] = (logit(P0), P0); tools["Tác tử nội bộ: một lượt đọc"] = (logit(P1), P1); tools["Tác tử: một lượt đọc + Gemini, kiểm mọi câu"] = (logit(PG), PG)
    # A real plan per question: free tools first, the read only for the questions they leave most uncertain. Probabilities from both heads are on one scale.
    for k in (.3, .5):
        q = np.where(np.isfinite(P1))[0]; on = q[np.argsort(np.abs(P0[q] - .5))[:int(k * len(q))]]; st = P0.copy(); st[on] = P1[on]; tools[f"Tác tử theo bước: đọc lại {k:.0%} câu bất định nhất"] = (logit(st), st)
    o += B.table(tools, y, g, sets)
    # Hypothesis 1
    q = np.where(clean & np.isfinite(P1))[0]; s_a, s_r = tools["Tác tử nội bộ: một lượt đọc"][0], tools[REF][0]; f1 = lambda i: bench.aurc(y[q[i]], s_a[q[i]]) - bench.aurc(y[q[i]], s_r[q[i]]); p1, ci1 = p_less(f1, g[q]); d1 = f1(np.arange(len(q))); fa = lambda i: bench._rank_auc(y[q[i]], s_a[q[i]]) - bench._rank_auc(y[q[i]], s_r[q[i]]); ca, _ = boot(fa, g[q], 2000)
    # Hypothesis 2
    qv = np.where(sets[vi_key] & np.isfinite(PG))[0]; k = PRIMARY_BUDGET; ce = lambda p_: -(y * np.log(np.clip(p_, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - p_, 1e-4, 1))); on = np.zeros(len(y), bool); on[qv[np.argsort(np.abs(P1[qv] - .5))[:int(k * len(qv))]]] = True; per = ce(np.where(on, PG, P1)) - ((1 - k) * ce(P1) + k * ce(PG)); f2 = lambda i: per[qv[i]].mean(); p2, ci2 = p_less(f2, g[qv]); d2 = per[qv].mean()
    ps = sorted([(p1, 1), (p2, 2)]); adj = {}; run = 0.
    for i, (p, h) in enumerate(ps):
        run = max(run, min(1., p * (2 - i))); adj[h] = run
    o += ["", "## Hai giả thuyết chính, Holm", "", "| Giả thuyết | Hiệu | KTC 95% | p một phía | p Holm | Đạt ở 0,05 |", "|---|---|---|---|---|---|", f"| Tác tử nội bộ hơn {REF}, AURC, gộp hai tập sạch, {len(q)} câu | {d1:+.4f} | [{ci1[0]:+.4f}; {ci1[1]:+.4f}] | {p1:.4f} | {adj[1]:.4f} | {'đạt' if adj[1] < .05 else 'không'} |", f"| Chọn câu kiểm theo độ bất định hơn ngẫu nhiên, NLL, ngân sách {k:.0%}, {vi_key}, {len(qv)} câu | {d2:+.4f} | [{ci2[0]:+.4f}; {ci2[1]:+.4f}] | {p2:.4f} | {adj[2]:.4f} | {'đạt' if adj[2] < .05 else 'không'} |", "", f"Phụ: AUROC tác tử − {REF}, gộp hai tập sạch {fa(np.arange(len(q))):+.4f} [{ca[0]:+.4f}; {ca[1]:+.4f}]."]
    # Tool against tool
    o += ["", "## Phụ: cùng các câu, gộp hai tập sạch", "", f"| Phương pháp | AUROC | AURC | Hiệu AURC với {REF} [KTC 95%] |", "|---|---|---|---|"]
    for nm, (s, _) in tools.items():
        if "Gemini" in nm or not np.isfinite(s[q]).all():
            continue
        c, _ = boot(lambda i: bench.aurc(y[q[i]], s[q[i]]) - bench.aurc(y[q[i]], s_r[q[i]]), g[q], 1000); o.append(f"| {nm} | {bench._rank_auc(y[q], s[q]):.3f} | {bench.aurc(y[q], s[q]):.3f} | {bench.aurc(y[q], s[q]) - bench.aurc(y[q], s_r[q]):+.4f} [{c[0]:+.4f}; {c[1]:+.4f}] |")
    # Budgets and routing where Gemini answers are stored
    o += ["", "## Kiểm bằng Gemini theo ngân sách", "", "| Bộ | Ngân sách | Tác tử: NLL / AUROC | Ngẫu nhiên: NLL | Hiệu NLL [KTC 95%] |", "|---|---|---|---|---|"]; rg = np.random.default_rng(3407)
    for nm, m in sets.items():
        if nm == "Hai tập sạch":  # Gemini answers exist only on VMMU, so this row would repeat it
            continue
        base, full = (P1, PG) if np.isfinite(P1[m]).all() else (P0, PN); qq = np.where(m & np.isfinite(full))[0]
        if len(qq) < 30:
            continue
        for k in BUDGETS:
            on = np.zeros(len(y), bool); on[qq[np.argsort(np.abs(base[qq] - .5))[:int(k * len(qq))]]] = True; mix = np.where(on, full, base); per = ce(mix) - ((1 - k) * ce(base) + k * ce(full)); c, _ = boot(lambda i: per[qq[i]].mean(), g[qq], 1500); o.append(f"| {nm} | {k:.0%} | {bench.nll(y[qq], mix[qq]):.3f} / {bench._rank_auc(y[qq], mix[qq]):.3f} | {((1 - k) * ce(base) + k * ce(full))[qq].mean():.3f} | {per[qq].mean():+.4f} [{c[0]:+.4f}; {c[1]:+.4f}] |")
    o += ["", "## Hành động thật: chuyển k% câu rủi ro nhất sang Gemini đã lưu, độ chính xác cuối", "", "| Bộ | k | Tác tử | Ngẫu nhiên | Qwen một mình | Gemini một mình |", "|---|---|---|---|---|---|"]
    for nm, m in sets.items():
        if nm == "Hai tập sạch":
            continue
        base = P1 if np.isfinite(P1[m]).all() else P0; qq = np.where(m & np.isfinite(E["gw"]) & np.isfinite(base))[0]
        if len(qq) < 30:
            continue
        def route(risk, k):
            r = np.zeros(len(qq), bool); r[np.argsort(-risk[qq])[:int(k * len(qq))]] = True; return float(1 - np.where(r, E["gw"][qq], y[qq]).mean())
        for k in BUDGETS:
            rnd = np.mean([route(rg.random(len(y)), k) for _ in range(200)]); o.append(f"| {nm} | {k:.0%} | {route(base, k):.3f} | {rnd:.3f} | {1 - y[qq].mean():.3f} | {1 - E['gw'][qq].mean():.3f} |")
    # Guarantee: threshold from out-of-fold development scores only
    o += ["", "## Bảo đảm: ngưỡng từ điểm chéo trên dữ liệu phát triển (Clopper-Pearson 95%), đo ở từng bộ", "", "| Mức sai cho phép | Ngưỡng | " + " | ".join(f"{nm}: giữ / sai" for nm in sets) + " |", "|---|---|" + "---|" * len(sets)]; rows_ = np.where(np.isfinite(P1o))[0]
    for al in ALPHAS:
        best = None; po, yo = P1o[rows_], y_f[rows_]; order = np.argsort(po); e_ = np.cumsum(yo[order]); n_ = np.arange(1, len(order) + 1)
        for i in range(len(order)):
            if n_[i] >= 30 and beta.ppf(.95, e_[i] + 1, n_[i] - e_[i]) <= al:
                best = po[order[i]]
        if best is None:
            o.append(f"| {al:.0%} | không có | " + " | ".join("–" for _ in sets) + " |"); continue
        cells = []
        for nm, m in sets.items():
            base = P1 if np.isfinite(P1[m]).all() else P0; qq = m & np.isfinite(base) & (base <= best); cells.append(f"{qq.sum() / max(1, (m & np.isfinite(base)).sum()):.3f} / {y[qq].mean() if qq.any() else float('nan'):.3f}")
        o.append(f"| {al:.0%} | {best:.3f} | " + " | ".join(cells) + " |")
    np.savez_compressed(M.C / ("scores_" + title.split()[0] + ".npz"), P0=P0, P1=P1, PG=PG, y=y, **{k: v for k, v in sc.items()}); return "\n".join(o) + "\n"


def dev_rows(val_in_fit):
    T = B.load(); d, split = T["d"], T["split"]; ok = ["train", "train_x", "train_extra"] + (["val"] if val_in_fit else []); fit = np.where(np.isin(split, ok))[0]; st = np.isin(split[fit], ["train"] + (["val"] if val_in_fit else [])); return T, d, split, fit, st


def dry():
    T, d, split, fit, st = dev_rows(False); ev = np.where(split == "val")[0]; g = d.gid[ev]; gw = np.array([float(P.wr(B.G[s])) if s in B.G else np.nan for s in d.sid[ev]])
    E = dict(pre=d.H[ev, 0, L_ST.index(CHOSEN["pre"])], end=d.H[ev, 4, L_ST.index(CHOSEN["end"])], end16=d.H[ev, 4, 2], F=d.F[ev], ln=d.ln[ev], selfp=T["selfp"][ev], gem=T["gem"][ev], text=[T["text"][i] for i in ev], y=d.y[ev], gid=g, gw=gw); sets = {"MMMU-Pro": d.dom[ev] == "M", "VMMU": d.dom[ev] == "V", "Gộp": np.ones(len(ev), bool)}; text = evaluate(T, fit, st, E, "Dry chạy thử trên Val, cùng đường mã với Test", sets, np.ones(len(ev), bool), "VMMU"); print(text); (M.C / "dry_val_table.md").write_text(text, encoding="utf-8")


def check_gate(gdir):
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking", local_files_only=True); d = M.D(); ix = {s: i for i, s in enumerate(d.sid) if d.src[i] in ("pilot", "held")}; pr = P.ap.preds("E4/thinking/C0"); c, cp, fd, ln = [], [], [], []
    for f in sorted(Path(gdir).glob("*.npz")):
        s = f.name[:-4]; r = read_state(f, pr[s].get("reasoning_content"), tk); i = ix[s]; ref = np.asarray(d.H[i, 4, 4], np.float32); rp = np.asarray(d.H[i, 0, 4], np.float32); c.append(r["end"] @ ref / np.linalg.norm(r["end"]) / np.linalg.norm(ref)); cp.append(r["pre"] @ rp / np.linalg.norm(r["pre"]) / np.linalg.norm(rp)); fd.append(np.abs(np.array(r["F"]) - d.F[i]).max()); ln.append(r["ln"] - d.ln[i])
    print(f"{len(c)} items, cos end L24 min {min(c):.4f}, cos pre L24 min {min(cp):.4f}, max |entropy feature diff| {max(fd):.4f}, token count diff max {max(np.abs(ln))}")


def score_test():
    out = B.OUT / "benchmark_test_02_11.md"; assert LOCK.exists(), "write the lock first"; assert not out.exists(), "already scored"; T, d, split, fit, st = dev_rows(True); E = test_rows(); mm = np.where(split == "test_mmmu")[0]; n = len(E["y"]); nm = len(mm); cat = lambda a, b: np.concatenate([a, np.asarray(b)], 0)
    E2 = dict(sid=cat(E["sid"], d.sid[mm]), part=cat(E["part"], np.array(["test_mmmu"] * nm, dtype="<U16")), y=cat(E["y"], d.y[mm]), pre=cat(E["pre"], np.asarray(d.H[mm, 0, L_ST.index(CHOSEN["pre"])], np.float32)), end=cat(E["end"], np.asarray(d.H[mm, 4, L_ST.index(CHOSEN["end"])], np.float32)), end16=cat(E["end16"], np.asarray(d.H[mm, 4, 2], np.float32)), F=cat(E["F"], d.F[mm]), ln=cat(E["ln"], d.ln[mm]), selfp=cat(E["selfp"], T["selfp"][mm]), gem=cat(E["gem"], T["gem"][mm]), gw=cat(E["gw"], [float(P.wr(B.G[s])) if s in B.G else np.nan for s in d.sid[mm]]), text=E["text"] + [T["text"][i] for i in mm]); E2["gid"] = np.unique(cat(E["group"], d.group[mm]), return_inverse=True)[1]; part = E2["part"]
    sets = {"VMMU": part == "test_vi", "EXAMS-V": part == "test_en", "Hai tập sạch": np.isin(part, ["test_vi", "test_en"]), "MMMU-Pro (phụ)": part == "test_mmmu"}; text = evaluate(T, fit, st, E2, "Test bộ chuẩn, chấm một lần (docs/benchmark_02_11.md, khóa: benchmark_02_11_lock.md)", sets, sets["Hai tập sạch"], "VMMU"); out.write_text(text, encoding="utf-8"); print(text)


if __name__ == "__main__":
    ag = argparse.ArgumentParser(); mx = ag.add_mutually_exclusive_group(required=True); mx.add_argument("--dry-run", action="store_true"); mx.add_argument("--test", action="store_true"); mx.add_argument("--check-gate"); a = ag.parse_args()
    dry() if a.dry_run else (check_gate(a.check_gate) if a.check_gate else score_test())
