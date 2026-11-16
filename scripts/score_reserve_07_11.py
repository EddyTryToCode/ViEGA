"""Score of docs/plan_07_11.md part A on the 697 reserve EXAMS-V items. Run --run ONCE, after the states arrive; --dry runs the same code with the old EXAMS-V test set as a stand-in reserve (labels already open) to check the code path.
Learning rows: every labelled row so far (Học, Chọn, Chấm). Same probe and head settings as the lock of 02/11.
  python scripts/score_reserve_07_11.py --dry
  python scripts/score_reserve_07_11.py --run   # -> results/thesis/tables/viega/reserve_07_11.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression as LR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_benchmark_02_11 as B  # noqa: E402
import score_test_02_11 as T  # noqa: E402
from src.thesis import bench  # noqa: E402

M, P = B.M, B.P; A = bench._rank_auc; logit = B.logit; OUT = B.OUT / "reserve_07_11.md"; STATES = P.ap.PD / "states_reserve/reserve"; PRED = R / "results/thesis/runs/E17/thinking/SC1/predictions.jsonl"; ORDER = R / "results/thesis/viega/reserve_order_07_11.json"; NB = 4000


def rows_dev():
    TT = B.load(); d, split = TT["d"], TT["split"]; fit = np.where(np.isin(split, ["train", "train_x", "train_extra", "val"]))[0]; stack = np.isin(split[fit], ["train", "val"])
    mm = np.where(split == "test_mmmu")[0]
    dev = dict(sid=d.sid[fit], y=d.y[fit], pre=np.asarray(d.H[fit, 0, 4], np.float32), end=np.asarray(d.H[fit, 4, 4], np.float32), F=d.F[fit], ln=d.ln[fit], selfp=TT["selfp"][fit], text=[TT["text"][i] for i in fit], group=d.group[fit], stack=stack, src=np.array(["dev"] * len(fit)), gem=TT["gem"][fit], gw=np.array([float(P.wr(B.G[x])) if x in B.G else np.nan for x in d.sid[fit]]))
    mmr = dict(sid=d.sid[mm], y=d.y[mm], pre=np.asarray(d.H[mm, 0, 4], np.float32), end=np.asarray(d.H[mm, 4, 4], np.float32), F=d.F[mm], ln=d.ln[mm], selfp=TT["selfp"][mm], text=[TT["text"][i] for i in mm], group=d.group[mm], stack=np.ones(len(mm), bool), src=np.array(["test_mmmu"] * len(mm)), gem=TT["gem"][mm], gw=np.array([float(P.wr(B.G[x])) if x in B.G else np.nan for x in d.sid[mm]]))
    E = T.test_rows(); te = dict(sid=E["sid"], y=E["y"], pre=E["pre"], end=E["end"], F=E["F"], ln=E["ln"], selfp=E["selfp"], text=E["text"], group=E["group"], stack=np.ones(len(E["y"]), bool), src=E["part"], gem=E["gem"], gw=E["gw"])
    return dev, mmr, te


import re
norm = lambda r: re.sub(r"[^A-Z0-9,]", "", (r.get("parsed_answer") or "").upper())


def cat(*parts):
    o = {}
    for k in parts[0]:
        o[k] = sum((list(p[k]) for p in parts), []) if k == "text" else np.concatenate([np.asarray(p[k]) for p in parts])
    return o


def take(D, m):
    return {k: ([v[i] for i in np.where(m)[0]] if k == "text" else v[m]) for k, v in D.items()}


def reserve_rows():
    from transformers import AutoTokenizer
    GF = R / "results/thesis/runs/E18/gemini_flash/C0/predictions.jsonl"; G = {json.loads(l)["sample_id"]: json.loads(l) for l in open(GF)} if GF.exists() else {}
    tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking", local_files_only=True); recs = {json.loads(l)["sample_id"]: json.loads(l) for l in open(PRED)}; sid = sorted(s for s in recs if (STATES / f"{s}.npz").exists() and json.loads(str(np.load(STATES / f"{s}.npz")["meta"]))["ans_tok"].strip().endswith("{")); print("reserve rows with a state at {:", len(sid), flush=True); rr = [T.read_state(STATES / f"{s}.npz", recs[s]["reasoning_content"], tk) for s in sid]
    return dict(sid=np.array(sid), y=np.array([float(P.wr(recs[s])) for s in sid]), pre=np.stack([r["pre"] for r in rr]), end=np.stack([r["end"] for r in rr]), F=np.array([r["F"] for r in rr]), ln=np.array([r["ln"] for r in rr], float), selfp=np.array([r["self"] for r in rr]), text=[(recs[s].get("reasoning_content") or "")[-6000:] for s in sid], group=np.array(sid), stack=np.ones(len(sid), bool), src=np.array(["reserve"] * len(sid)), gem=np.array([float(norm(G[s_]) != norm(recs[s_])) if s_ in G and norm(G[s_]) and norm(recs[s_]) else np.nan for s_ in sid]), gw=np.array([float(P.wr(G[s_])) if s_ in G else np.nan for s_ in sid]))


def fit_tools(Tr, Ev):
    """Tool scores on the evaluation rows (models on all training rows) and out-of-fold scores on the training rows (for the head)."""
    g = np.unique(Tr["group"], return_inverse=True)[1]; y = Tr["y"]; folds = T.groups_folds(g); oof, ev = {}, {}
    spec = {"pre": (Tr["pre"], Ev["pre"], .001), "end": (Tr["end"], Ev["end"], .001), "entropy": (Tr["F"], Ev["F"], 1.), "token": (np.log1p(Tr["ln"])[:, None], np.log1p(Ev["ln"])[:, None], 1.)}
    for k, (X, Xe, c) in spec.items():
        mk = lambda: make_pipeline(StandardScaler(), LR(C=c, max_iter=3000)); s = np.zeros(len(y))
        for a, b_ in folds:
            s[b_] = mk().fit(X[a], y[a]).decision_function(X[b_])
        oof[k], ev[k] = s, mk().fit(X, y).decision_function(Xe); print("tool", k, flush=True)
    oof["text"], ev["text"] = T.text_tool(Tr["text"], y, g, Ev["text"]); oof["self"], ev["self"] = -logit(Tr["selfp"]), -logit(Ev["selfp"]); oof["gem"], ev["gem"] = Tr["gem"], Ev["gem"]
    return oof, ev


def head(oof, ev, Tr, cols):
    rows = Tr["stack"] & np.all([np.isfinite(oof[c]) for c in cols], 0); X = np.column_stack([oof[c] for c in cols]); Xe = np.column_stack([ev[c] for c in cols]); mk = lambda: make_pipeline(StandardScaler(), LR(C=1., max_iter=3000)); m = mk().fit(X[rows], Tr["y"][rows])
    g = np.unique(Tr["group"], return_inverse=True)[1]; po = np.full(len(Tr["y"]), np.nan); idx = np.where(rows)[0]
    for a, b_ in T.groups_folds(g[idx]):
        po[idx[b_]] = mk().fit(X[idx[a]], Tr["y"][idx[a]]).predict_proba(X[idx[b_]])[:, 1]
    p = np.full(len(Xe), np.nan); ok = np.all(np.isfinite(Xe), 1); p[ok] = m.predict_proba(Xe[ok])[:, 1]; return p, po


def p_greater(fn, n, seed=3407):
    r = np.random.default_rng(seed); v = np.array([fn(r.integers(0, n, n)) for _ in range(NB)]); return float((v <= 0).mean()), np.percentile(v, [2.5, 97.5])


def cp_threshold(p, y, al, nmin=10):
    o = np.argsort(p); e = np.cumsum(y[o]); k = np.arange(1, len(o) + 1); ok = np.where((k >= nmin) & (beta.ppf(.95, e + 1, k - e) <= al))[0]; return p[o[ok[-1]]] if len(ok) else None


def evaluate(Tr, Tr_wo, Ev, title, order=None):
    oof, ev = fit_tools(Tr, Ev); _, ev_wo = fit_tools(Tr_wo, Ev); y = Ev["y"]; n = len(y); o = [f"# {title}", "", f"{n} câu, Qwen sai {y.mean():.3f}. Học trên {len(Tr['y'])} câu (bản không có EXAMS-V cũ: {len(Tr_wo['y'])}).", ""]
    P1, P1o = head(oof, ev, Tr, ["pre", "entropy", "text", "end", "self"]); tools = {"Số token": ev["token"], "Entropy kiểu DeepConf": ev["entropy"], "Dò-trước lớp 24": ev["pre"], "Chữ của lời giải": ev["text"], "Tự chấm kèm lời giải": ev["self"], "Dò-sau lớp 24": ev["end"], "Dò-sau lớp 24, học không có EXAMS-V cũ": ev_wo["end"], "Tác tử một lượt đọc": logit(P1)}
    o += ["| Phương pháp | AUROC | AURC | Đúng khi giữ 50 / 70 / 90% |", "|---|---|---|---|"]
    for k, s in tools.items():
        q = np.isfinite(s); r = bench.metrics(y[q], s[q]); o.append(f"| {k} | {r['auroc']:.3f} | {r['aurc']:.3f} | {r['acc@50']:.3f} / {r['acc@70']:.3f} / {r['acc@90']:.3f} |")
    e, q = ev["end"], np.isfinite(ev["self"])
    tests = [("1. Dò-sau hơn entropy, AUROC", lambda i: A(y[i], e[i]) - A(y[i], ev["entropy"][i])), ("2. Dò-sau hơn số token, AUROC", lambda i: A(y[i], e[i]) - A(y[i], ev["token"][i])), ("3. Dò-sau học có EXAMS-V cũ hơn không có, AUROC", lambda i: A(y[i], e[i]) - A(y[i], ev_wo["end"][i]))]
    res = [(nm, fn(np.arange(n)),) + p_greater(fn, n) for nm, fn in tests]; ps = sorted(range(3), key=lambda k: res[k][2]); adj = [0.] * 3; run = 0.
    for i, k in enumerate(ps):
        run = max(run, min(1., res[k][2] * (3 - i))); adj[k] = run
    o += ["", "## Ba giả thuyết chính (Holm cho 3, một phía, lấy mẫu lại theo câu)", "", "| Giả thuyết | Hiệu | KTC 95% | p | p Holm | Kết luận |", "|---|---|---|---|---|---|"] + [f"| {nm} | {d_:+.4f} | [{ci[0]:+.4f}; {ci[1]:+.4f}] | {p:.4f} | {adj[k]:.4f} | {'đạt' if adj[k] < .05 else 'không đạt'} |" for k, (nm, d_, p, ci) in enumerate(res)]
    s1 = logit(P1); qq = np.where(np.isfinite(s1))[0]; f = lambda i: bench.aurc(y[qq[i]], s1[qq[i]]) - bench.aurc(y[qq[i]], e[qq[i]]); _, ci = p_greater(f, len(qq)); o += ["", f"Phụ: AURC tác tử − Dò-sau {f(np.arange(len(qq))):+.4f} [{ci[0]:+.4f}; {ci[1]:+.4f}] (hai phía)."]
    if np.isfinite(Ev["gem"]).sum() >= 600:  # conditional part of the plan: the agent chooses which answers to check with Gemini
        PG, _ = head(oof, ev, Tr, ["pre", "entropy", "text", "end", "self", "gem"]); qv = np.where(np.isfinite(PG) & np.isfinite(P1))[0]; ce = lambda p_: -(y * np.log(np.clip(p_, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - p_, 1e-4, 1)))
        o += ["", "## Có điều kiện: chọn câu kiểm bằng Gemini theo độ bất định so với ngẫu nhiên (lặp lại giả thuyết 2 cũ bằng tiếng Anh)", "", "| Ngân sách | Tác tử: NLL / AUROC | Ngẫu nhiên: NLL | Hiệu NLL [KTC 95%] | p một phía | Chuyển câu sang Gemini: tác tử / ngẫu nhiên |", "|---|---|---|---|---|---|"]; gw = Ev["gw"]; rg = np.random.default_rng(3407)
        for k in (.1, .3, .5):
            on = np.zeros(n, bool); on[qv[np.argsort(np.abs(P1[qv] - .5))[:int(k * len(qv))]]] = True; per = ce(np.where(on, PG, P1)) - ((1 - k) * ce(P1) + k * ce(PG)); fper = lambda i: -per[qv[i]].mean(); pval, ci = p_greater(fper, len(qv))
            qr = qv[np.isfinite(gw[qv])]; route = lambda risk: 1 - np.where(np.isin(np.arange(len(qr)), np.argsort(-risk[qr])[:int(k * len(qr))]), gw[qr], y[qr]).mean(); rnd = np.mean([route(rg.random(n)) for _ in range(200)])
            o.append(f"| {k:.0%}{' (chính)' if k == .3 else ''} | {bench.nll(y[qv], np.where(on, PG, P1)[qv]):.3f} / {A(y[qv], np.where(on, PG, P1)[qv]):.3f} | {((1 - k) * ce(P1) + k * ce(PG))[qv].mean():.3f} | {per[qv].mean():+.4f} [{-ci[1]:+.4f}; {-ci[0]:+.4f}] | {pval:.4f} | {route(P1):.3f} / {rnd:.3f} |")
        o.append(f"\nQwen một mình {1 - y.mean():.3f}; Gemini một mình {1 - np.nanmean(gw):.3f}.")
    if order is not None:
        pos = {s: i for i, s in enumerate(order)}; rk = np.array([pos[s] for s in Ev["sid"]]); aud = rk < 100; rest = ~aud & np.isfinite(P1); trp = np.isfinite(P1o); o += ["", "## Bảo đảm mức sai: ngưỡng từ dữ liệu học so với ngưỡng đặt lại trên 100 câu dự trữ đầu tiên; đo trên các câu còn lại", "", "| Mức cho phép | Không kiểm toán: giữ / sai | Kiểm toán 100 câu: giữ / sai |", "|---|---|---|"]
        cols = ["pre", "end", "entropy", "token", "text", "self"]; okt = trp & np.all([np.isfinite(oof[c]) for c in cols], 0); oke = np.all([np.isfinite(ev[c]) for c in cols], 0)
        Xd = np.vstack([np.column_stack([oof[c][okt] for c in cols]), np.column_stack([ev[c][oke] for c in cols])]); yd = np.r_[np.zeros(okt.sum()), np.ones(oke.sum())]
        pd_ = make_pipeline(StandardScaler(), LR(C=1., max_iter=3000)).fit(Xd, yd).predict_proba(Xd[:okt.sum()])[:, 1]; wts = np.clip(pd_ / (1 - pd_) * (okt.sum() / oke.sum()), .05, 20)
        def wthr(al):
            p_, y_ = P1o[okt], Tr["y"][okt]; o_ = np.argsort(p_); cw, cwy, cw2 = np.cumsum(wts[o_]), np.cumsum(wts[o_] * y_[o_]), np.cumsum(wts[o_] ** 2); best = None
            for i in range(len(o_)):
                ne = cw[i] ** 2 / cw2[i]; k_ = cwy[i] / cw[i] * ne
                if ne >= 30 and beta.ppf(.95, k_ + 1, max(ne - k_, 1e-6)) <= al:
                    best = p_[o_[i]]
            return best
        o[-2] = "| Mức cho phép | Không kiểm toán: giữ / sai | Kiểm toán 100 câu: giữ / sai | Trọng số dịch chuyển, không nhãn: giữ / sai |"; o[-1] = "|---|---|---|---|"
        for al in (.1, .2, .3):
            cells = []
            for t in (cp_threshold(P1o[trp], Tr["y"][trp], al, 30), cp_threshold(P1[aud & np.isfinite(P1)], y[aud & np.isfinite(P1)], al), wthr(al)):
                if t is None:
                    cells.append("không có ngưỡng"); continue
                k_ = rest & (P1 <= t); cells.append(f"{k_.sum() / rest.sum():.3f} / {y[k_].mean() if k_.any() else float('nan'):.3f}")
            o.append(f"| {al:.0%} | {cells[0]} | {cells[1]} | {cells[2]} |")
        if np.isfinite(Ev["gem"]).sum() >= 600:  # appendix 07/11 ~13:00: prediction-powered audit with Gemini disagreement as stand-in label
            import explore_07_11 as X
            f = np.where(np.isfinite(Ev["gem"]), Ev["gem"], .5); okp = np.isfinite(P1); o += ["", "## Phụ lục 07/11: kiểm toán ít nhãn, Gemini khác Qwen làm nhãn thay thế (PPI), đo trên cùng các câu còn lại", "", "| Mức cho phép | Nhãn người | Clopper–Pearson: giữ / sai | PPI: giữ / sai | PPI nửa lượt Gemini (30% chuyển + 20% ngẫu nhiên): giữ / sai |", "|---|---|---|---|---|"]
            import explore3_07_11 as X3
            idx = np.where(okp)[0]; pp = P1[idx]; top = np.zeros(len(idx), bool); top[np.argsort(-pp)[:int(.3 * len(idx))]] = True; rnd = np.random.default_rng(2026).random(len(idx)) < .2
            for al in (.1, .2, .3):
                for na in (25, 50, 100):
                    a_ = (rk < na) & okp; lab = np.where(a_[idx])[0]; cells = []; part = {"all": top, "any": top | rnd | np.isin(np.arange(len(idx)), lab)}
                    half = X3.scan(pp, *X3.make_ppi(pp, f[idx], part, lab, np.ones(len(idx)), y[idx], al), True)
                    for t in (X.cp_thr(P1[a_], y[a_], al), X.ppi_thr(P1[idx], f[idx], lab, y[idx], al), half):
                        k_ = rest & (P1 <= t); cells.append(f"{k_.sum() / rest.sum():.3f} / {y[k_].mean() if k_.any() else float('nan'):.3f}")
                    o.append(f"| {al:.0%} | {na} | {cells[0]} | {cells[1]} | {cells[2]} |")
    return "\n".join(o) + "\n"


def main():
    ag = argparse.ArgumentParser(); mx = ag.add_mutually_exclusive_group(required=True); mx.add_argument("--dry", action="store_true"); mx.add_argument("--run", action="store_true"); a = ag.parse_args()
    dev, mmr, te = rows_dev()
    if a.dry:
        en = te["src"] == "test_en"; Tr = cat(dev, mmr, take(te, ~en)); Tr_wo = cat(dev, take(te, te["src"] == "test_vi")); Ev = take(te, en)
        t = evaluate(Tr, Tr_wo, Ev, "CHẠY THỬ MÃ: EXAMS-V cũ làm dự trữ giả (bản ``không có'' bỏ MMMU-Pro cũ), không phải kết quả", json.load(open(os.environ["DRY_ORDER"])) if os.environ.get("DRY_ORDER") else None); (M.C / "reserve_dry.md").write_text(t, encoding="utf-8"); print(t)
    else:
        assert not OUT.exists(), "already scored"; Ev = reserve_rows(); assert len(Ev["y"]) >= 600, len(Ev["y"]); Tr = cat(dev, mmr, te); Tr_wo = take(Tr, Tr["src"] != "test_en")
        t = evaluate(Tr, Tr_wo, Ev, "Kiểm định xác nhận trên câu EXAMS-V dự trữ (docs/plan_07_11.md), chấm một lần", json.load(open(ORDER)))
        # secondary of docs/plan_07_11_phuluc.md: the end probe without the 500 old MMMU-Pro test rows
        Tr_nm = take(Tr, Tr["src"] != "test_mmmu"); _, ev_nm = fit_tools(Tr_nm, Ev); _, ev_all = fit_tools(Tr, Ev); y = Ev["y"]; n = len(y); f = lambda i: A(y[i], ev_nm["end"][i]) - A(y[i], ev_all["end"][i]); _, ci = p_greater(f, n)
        t += f"\nPhụ (phụ lục 07/11): Dò-sau học không có MMMU-Pro cũ {A(y, ev_nm['end']):.3f} so với bản chính {A(y, ev_all['end']):.3f}, hiệu {f(np.arange(n)):+.4f} [{ci[0]:+.4f}; {ci[1]:+.4f}].\n"
        OUT.write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
