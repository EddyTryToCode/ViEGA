"""The Val gate of docs/view_02_11_plan.md for one tool: does its disagreement add to the agent, on the same rows, with the fixed rule. Also the same-rows table of Qwen alone, the tool's own answer, Gemini alone, and routing.
python scripts/score_view_val_02_11.py E14/thinking/VW "Đổi góc nhìn" [more runs and names] -> results/thesis/tables/viega/view_val_02_11.md
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression as LR
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_benchmark_02_11 as B  # noqa: E402
from src.thesis import bench  # noqa: E402

M, P = B.M, B.P; d = M.D(); S = bench.load_split(); sp = np.array([S.get(s, "none") if d.src[i] not in ("E11", "X") else "none" for i, s in enumerate(d.sid)], dtype="<U16"); va = np.where(sp == "val")[0]; Z = np.load(M.C / "scores_Dry.npz"); assert (Z["y"] == d.y[va]).all(); y = d.y[va]; g = d.gid[va]; dom = d.dom[va]; sid = d.sid[va]; P1 = Z["P1"]; ans = lambda r: (r.get("parsed_answer") or "").strip().upper(); A = bench._rank_auc; RUN = B.RUN; pr = {r: P.ap.preds(r) for r in set(RUN[d.src[i]] for i in va)}; base = [pr[RUN[d.src[i]]][d.sid[i]] for i in va]; bans = np.array([ans(r) for r in base]); logit = B.logit
RULE_GAIN, RULE_FLOOR, CAP = .02, -.01, 8192  # docs/view_02_11_plan_phuluc.md


def jl(run):
    return {json.loads(l)["sample_id"]: json.loads(l) for l in open(R / "results/thesis/runs" / run / "predictions.jsonl")}


def cv(X, q):
    s = np.zeros(len(q)); p = s.copy(); G = g[q]
    for tr, te in GroupKFold(5).split(q, groups=np.random.default_rng(3407).permutation(g.max() + 1)[G]):
        m = make_pipeline(StandardScaler(), LR(C=1., max_iter=2000)).fit(X[tr], y[q][tr]); p[te] = m.predict_proba(X[te])[:, 1]; s[te] = m.decision_function(X[te])
    return s, p


def gate(name, x, q, out, verdict=True):
    X0 = logit(P1[q])[:, None]; X1 = np.column_stack([X0, x[q]]); s0, p0 = cv(X0, q); s1, p1 = cv(X1, q); yy = y[q]; G = g[q]; dq = dom[q]; c, _ = bench.boot_diff(lambda i: A(yy[i], s1[i]) - A(yy[i], s0[i]), G, 2000); au = A(yy, s1) - A(yy, s0); per = {}
    for k in ("M", "V"):
        m = np.where(dq == k)[0]
        if len(m) < 25:
            per[k] = None; continue
        cc, _ = bench.boot_diff(lambda i: A(yy[m][i], s1[m][i]) - A(yy[m][i], s0[m][i]), G[m], 1500); per[k] = (A(yy[m], s0[m]), A(yy[m], s1[m]), A(yy[m], x[q][m]), cc)
    ca, _ = bench.boot_diff(lambda i: bench.aurc(yy[i], s1[i]) - bench.aurc(yy[i], s0[i]), G, 1500); cn, _ = bench.boot_diff(lambda i: bench.nll(yy[i], p1[i]) - bench.nll(yy[i], p0[i]), G, 1500); ok = au >= RULE_GAIN and c[0] > 0 and all(per[k] is None or per[k][1] - per[k][0] >= RULE_FLOOR for k in per)
    out += [f"### {name}, {len(q)} câu", "", f"Khác đáp án Qwen: {x[q].mean():.3f}. Sai khi trùng {yy[x[q] == 0].mean():.3f}, sai khi khác {yy[x[q] == 1].mean():.3f}. Một mình AUROC {A(yy, x[q]):.3f}.", "", "| | Tác tử | Tác tử + công cụ | Hiệu [KTC 95%] |", "|---|---|---|---|", f"| AUROC gộp | {A(yy, s0):.3f} | {A(yy, s1):.3f} | {au:+.3f} [{c[0]:+.3f}; {c[1]:+.3f}] |", f"| AURC gộp | {bench.aurc(yy, s0):.3f} | {bench.aurc(yy, s1):.3f} | {bench.aurc(yy, s1) - bench.aurc(yy, s0):+.3f} [{ca[0]:+.3f}; {ca[1]:+.3f}] |", f"| NLL gộp | {bench.nll(yy, p0):.3f} | {bench.nll(yy, p1):.3f} | {bench.nll(yy, p1) - bench.nll(yy, p0):+.3f} [{cn[0]:+.3f}; {cn[1]:+.3f}] |"]
    for k, nm in (("M", "MMMU-Pro"), ("V", "VMMU")):
        if per[k]:
            a0, a1, al, cc = per[k]; out.append(f"| AUROC {nm} (một mình {al:.3f}) | {a0:.3f} | {a1:.3f} | {a1 - a0:+.3f} [{cc[0]:+.3f}; {cc[1]:+.3f}] |")
    if verdict:
        out += ["", f"**Tiêu chí: {'ĐẠT' if ok else 'KHÔNG ĐẠT'}.** Cần AUROC gộp ≥ +{RULE_GAIN}, KTC trên 0, mỗi bộ đề ≥ {RULE_FLOOR}.", ""]
    else:
        out.append("")
    return ok


def table(name, rr, q, out):
    w = np.array([float(P.wr(rr[sid[i]])) for i in q]); gw = np.array([float(P.wr(B.G[sid[i]])) if sid[i] in B.G else np.nan for i in q]); out += [f"### {name}: cùng các câu, độ chính xác", "", "| Bộ | Câu | Qwen | Công cụ một mình | Gemini | Chuyển 30% rủi ro nhất sang công cụ | Chuyển 50% | Đổi theo công cụ khi khác đáp án và tác tử đang nghi (rủi ro > 0,5) |", "|---|---|---|---|---|---|---|---|"]
    for k, nm in (("M", "MMMU-Pro"), ("V", "VMMU"), (None, "Gộp")):
        m = np.where(dom[q] == k)[0] if k else np.arange(len(q))
        if not len(m):
            continue
        yy = y[q][m]; ww = w[m]; ris = P1[q][m]; rk = np.argsort(-ris); rt = lambda f: 1 - np.where(np.isin(np.arange(len(m)), rk[:int(f * len(m))]), ww, yy).mean(); sw = (bans[q][m] != np.array([ans(rr[sid[i]]) for i in q[m]])) & (ris > .5); out.append(f"| {nm} | {len(m)} | {1 - yy.mean():.3f} | {1 - ww.mean():.3f} | {1 - np.nanmean(gw[m]):.3f} | {rt(.3):.3f} | {rt(.5):.3f} | {1 - np.where(sw, ww, yy).mean():.3f} (đổi {sw.mean():.2f}) |")
    out.append("")


def main():
    a = sys.argv[1:]; out = ["# Cổng trên Val: đổi góc nhìn và giám khảo khác họ (docs/view_02_11_plan.md)", ""]
    for run, name in zip(a[0::2], a[1::2]):
        rr = jl(run); q = np.array([i for i in range(len(va)) if sid[i] in rr and np.isfinite(P1[i]) and bans[i]]); x = np.full(len(va), np.nan); x[q] = [float(ans(rr[sid[i]]) != bans[i] or (rr[sid[i]].get("completion_tokens") or 0) > CAP) for i in q]; out += [f"## {name}", ""]; ok = gate(name, x, q, out); table(name, rr, q, out)
        # control on the rows that have a plain second run
        e11 = jl("E11/thinking/SC1"); q2 = np.array([i for i in q if sid[i] in e11 and ans(e11[sid[i]])])
        if len(q2) >= 60:
            x2 = np.full(len(va), np.nan); x2[q2] = [float(ans(e11[sid[i]]) != bans[i]) for i in q2]; out += ["Đối chứng trên các câu có lần chạy thứ hai:", ""]; gate("Chạy lại y nguyên", x2, q2, out, False); gate(name + ", cùng các câu đối chứng", x, q2, out, False)
    t = "\n".join(out) + "\n"; (B.OUT / "view_val_02_11.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
