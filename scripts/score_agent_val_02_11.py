"""Decisions on val for docs/benchmark_02_11.md, from the tool scores of score_benchmark_02_11.py --val. Leave-one-tool-out, the head of the agent, routing accuracy, risk guarantee. Nothing from test.
python scripts/score_agent_val_02_11.py -> results/thesis/tables/viega/agent_val_02_11.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression as LR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_light_model_01_11 as M  # noqa: E402
import score_benchmark_02_11 as B  # noqa: E402
from src.thesis import bench  # noqa: E402

d = M.D(); S = bench.load_split(); split = np.array([S.get(s, "none") if d.src[i] != "E11" else "none" for i, s in enumerate(d.sid)], dtype="<U16"); split[d.src == "X"] = "none"; Sc = dict(np.load(M.C / "bench_scores_val.npz")); y, g, dom = d.y, d.gid, d.dom; logit = B.logit; o = ["# Quyết định trên Val (docs/benchmark_02_11.md)", ""]
ALL = ["pre28", "entropy", "text", "end20", "self"]; rows = np.all([np.isfinite(Sc[c]) for c in ALL + ["gem", "judge_state"]], 0); tr, va = np.where(rows & (split == "train"))[0], np.where(rows & (split == "val"))[0]; v_m, v_v = va[dom[va] == "M"], va[dom[va] == "V"]


def head(cols, langfix=False):
    X = np.column_stack([Sc[c] for c in cols] + ([(dom == "M").astype(float)] if langfix else [])); m = make_pipeline(StandardScaler(), LR(C=1., max_iter=3000)).fit(X[tr], y[tr]); o_ = np.full(len(y), np.nan); o_[va] = m.predict_proba(X[va])[:, 1]; return o_


def row(nm, p):
    r = bench.metrics(y[va], logit(p[va]), p[va]); c = bench.metrics(y[v_m], logit(p[v_m]), p[v_m]); e = bench.metrics(y[v_v], logit(p[v_v]), p[v_v]); return f"| {nm} | {c['auroc']:.3f} / {c['aurc']:.3f} / {c['nll']:.3f} | {e['auroc']:.3f} / {e['aurc']:.3f} / {e['nll']:.3f} | {r['auroc']:.3f} / {r['aurc']:.3f} / {r['nll']:.3f} / {r['ece']:.3f} |"


P = head(ALL); o += [f"Train {len(tr)}, Val {len(va)} (MMMU-Pro {len(v_m)}, VMMU {len(v_v)}), đúng cùng các câu.", "", "## Bỏ từng công cụ", "", "| Bộ gộp | MMMU-Pro AUROC / AURC / NLL | VMMU AUROC / AURC / NLL | Gộp AUROC / AURC / NLL / ECE |", "|---|---|---|---|", row("Đủ 5 công cụ", P)]
names = {"pre28": "Dò-trước", "entropy": "entropy", "text": "chữ", "end20": "Dò-sau", "self": "tự chấm"}; drop = {}
for c in ALL:
    q = head([x for x in ALL if x != c]); drop[c] = q; o.append(row(f"Bỏ {names[c]}", q))
o += ["", "| Bỏ công cụ, so với đủ | NLL gộp [KTC 95%] | AURC gộp [KTC 95%] |", "|---|---|---|"]; gr = g[va]
for c in ALL:
    a, _ = bench.boot_diff(lambda i: bench.nll(y[va[i]], drop[c][va[i]]) - bench.nll(y[va[i]], P[va[i]]), gr, 1000); b, _ = bench.boot_diff(lambda i: bench.aurc(y[va[i]], drop[c][va[i]]) - bench.aurc(y[va[i]], P[va[i]]), gr, 1000); o.append(f"| Bỏ {names[c]} | {bench.nll(y[va], drop[c][va]) - bench.nll(y[va], P[va]):+.4f} [{a[0]:+.4f}; {a[1]:+.4f}] | {bench.aurc(y[va], drop[c][va]) - bench.aurc(y[va], P[va]):+.4f} [{b[0]:+.4f}; {b[1]:+.4f}] |")
o += ["", "## Thêm công cụ khác", "", "| Bộ gộp | MMMU-Pro | VMMU | Gộp |", "|---|---|---|---|"]
for nm, cols, lf in (("Thêm bộ dò của giám khảo", ALL + ["judge_state"], False), ("Thêm tự chấm của giám khảo", ALL + ["judge"], False), ("Thêm hệ số theo bộ đề", ALL, True), ("Thêm Dò-sau lớp 16", ALL + ["end16"], False), ("Thêm Dò-trước lớp 24", ALL + ["pre24"], False)):
    o.append(row(nm, head(cols, lf)))
# Routing: the real action
gw = np.array([B.P.wr(B.G[s]) if s in B.G else np.nan for s in d.sid]); PG = head(ALL + ["gem"]); o += ["", "## Hành động thật: chuyển k% câu rủi ro nhất sang Gemini đã lưu, độ chính xác cuối", "", "| k | Niềm tin | MMMU-Pro | VMMU | Gộp |", "|---|---|---|---|---|"]
def route(p, k, idx):
    r = np.zeros(len(idx), bool); r[np.argsort(-p[idx])[:int(k * len(idx))]] = True; return float(1 - np.where(r, gw[idx], y[idx]).mean())
rg = np.random.default_rng(3407)
for k in (.1, .3, .5):
    for nm, p in (("Tác tử đủ 5 công cụ", P), ("Dò-sau lớp 20", Sc["end20"]), ("Dò-trước", Sc["pre28"]), ("Tự chấm", Sc["self"])):
        o.append(f"| {k:.0%} | {nm} | {route(p, k, v_m):.3f} | {route(p, k, v_v):.3f} | {route(p, k, va):.3f} |")
    rnd = np.mean([[route(rg.random(len(y)), k, x) for x in (v_m, v_v, va)] for _ in range(200)], 0); o.append(f"| {k:.0%} | Ngẫu nhiên | {rnd[0]:.3f} | {rnd[1]:.3f} | {rnd[2]:.3f} |")
o.append(f"| Mốc | Qwen một mình / Gemini một mình | {1 - y[v_m].mean():.3f} / {1 - gw[v_m].mean():.3f} | {1 - y[v_v].mean():.3f} / {1 - gw[v_v].mean():.3f} | {1 - y[va].mean():.3f} / {1 - gw[va].mean():.3f} |")
# Budgeted check by uncertainty
o += ["", "## Kiểm bằng Gemini theo ngân sách: chọn câu bất định nhất so với ngẫu nhiên", "", "| Ngân sách | Tác tử: NLL / AUROC | Ngẫu nhiên: NLL | Hiệu NLL [KTC 95%] |", "|---|---|---|---|"]
for k in (.1, .3, .5):
    on = np.zeros(len(y), bool); on[va[np.argsort(np.abs(P[va] - .5))[:int(k * len(va))]]] = True; q = np.where(on, PG, P); ce = lambda p_: -(y * np.log(np.clip(p_, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - p_, 1e-4, 1))); per = ce(q) - ((1 - k) * ce(P) + k * ce(PG)); c, _ = bench.boot_diff(lambda i: per[va[i]].mean(), gr, 1500); o.append(f"| {k:.0%} | {bench.nll(y[va], q[va]):.3f} / {bench._rank_auc(y[va], q[va]):.3f} | {((1 - k) * ce(P) + k * ce(PG))[va].mean():.3f} | {per[va].mean():+.4f} [{c[0]:+.4f}; {c[1]:+.4f}] |")
# Guarantee: threshold on half of val, checked on the other half
idx = np.random.default_rng(1).permutation(va); a_, b_ = idx[: len(idx) // 2], idx[len(idx) // 2:]; o += ["", "## Bảo đảm: chọn ngưỡng trên nửa Val bằng cận Clopper-Pearson 95%, đo trên nửa kia", "", "| Mức sai cho phép | Giữ lại | Sai thực tế trên nửa kia |", "|---|---|---|"]
for al in (.1, .15, .2, .3):
    best = None
    for t in np.sort(P[a_]):
        m_ = P[a_] <= t; n, e = m_.sum(), y[a_][m_].sum()
        if n >= 10 and beta.ppf(.95, e + 1, n - e) <= al:
            best = t
    if best is None:
        o.append(f"| {al:.0%} | không có ngưỡng | – |"); continue
    m_ = P[b_] <= best; o.append(f"| {al:.0%} | {m_.mean():.3f} | {y[b_][m_].mean() if m_.any() else float('nan'):.3f} |")
text = "\n".join(o) + "\n"; (B.OUT / "agent_val_02_11.md").write_text(text, encoding="utf-8"); print(text)
