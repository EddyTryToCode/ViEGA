"""Score of docs/gemma_02_11_lock.md, once, after the answers are in. Agent scores are the stored ones; Gemma answers come from viega-v-out; head from the Val rows.
python scripts/score_gemma_test_02_11.py <p0.jsonl> <p1.jsonl> -> results/thesis/tables/viega/gemma_test_02_11.md
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression as LR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_benchmark_02_11 as B  # noqa: E402
import score_test_02_11 as T  # noqa: E402
from src.thesis import bench  # noqa: E402

M, P = B.M, B.P; A = bench._rank_auc; ans = lambda r: (r.get("parsed_answer") or "").strip().upper(); logit = B.logit; S = bench.load_split(); CAP = 8192
sig = lambda r, base: float(not ans(r) or ans(r) != ans(base) or (r.get("completion_tokens") or 0) > CAP)


def main(files):
    out_f = B.OUT / "gemma_test_02_11.md"; assert not out_f.exists(), "already scored"
    d = M.D(); sp = np.array([S.get(s, "none") if d.src[i] not in ("E11", "X") else "none" for i, s in enumerate(d.sid)], dtype="<U16"); va = np.where(sp == "val")[0]; Zv = np.load(M.C / "scores_Dry.npz"); assert (Zv["y"] == d.y[va]).all(); pr = {r: P.ap.preds(r) for r in set(B.RUN[d.src[i]] for i in va)}; bv = {d.sid[i]: pr[B.RUN[d.src[i]]][d.sid[i]] for i in va}; gv = {json.loads(l)["sample_id"]: json.loads(l) for l in open(R / "results/thesis/runs/E15/gemma4/SC1/predictions.jsonl")}; ix = {d.sid[i]: k for k, i in enumerate(va)}; q = [ix[s] for s in gv if s in ix and np.isfinite(Zv["P1"][ix[s]])]; Xv = np.column_stack([logit(Zv["P1"][q]), [sig(gv[d.sid[va[k]]], bv[d.sid[va[k]]]) for k in q]]); head = make_pipeline(StandardScaler(), LR(C=1., max_iter=2000)).fit(Xv, d.y[va][q])
    qr = {json.loads(l)["sample_id"]: json.loads(l) for f in ("p0", "p1") for l in open(R / f"results/thesis/viega/test_02_11/{f}.jsonl")}; ids = sorted(qr); Zt = np.load(M.C / "scores_Test.npz"); n = len(ids); P1 = Zt["P1"][:n]; y = Zt["y"][:n]; assert (y == np.array([float(P.wr(qr[s])) for s in ids])).all(); part = np.array([S[s] for s in ids]); g = np.unique([bench.exam(s) for s in ids], return_inverse=True)[1]; gm = {}
    for f in files:
        for l in open(f):
            r = json.loads(l); gm[r["sample_id"]] = r
    has = np.array([s in gm for s in ids]); x = np.array([sig(gm[s], qr[s]) if s in gm else np.nan for s in ids]); Pn = P1.copy(); Pn[has] = head.predict_proba(np.column_stack([logit(P1[has]), x[has]]))[:, 1]; s0, s1 = logit(P1), logit(Pn); gw = np.array([float(P.wr(gm[s])) if s in gm else np.nan for s in ids]); na = np.array([not ans(gm[s]) if s in gm else False for s in ids]); fw = np.array([float(P.wr(B.G[s])) if s in B.G else np.nan for s in ids])
    o = ["# Giám khảo khác họ trên Test (docs/gemma_02_11_lock.md, đăng ký mới, khám phá sau khi đã mở nhãn tổng hợp)", "", f"Đã chạy {has.sum()}/{n} câu (VMMU {(has & (part == 'test_vi')).sum()}/417, EXAMS-V {(has & (part == 'test_en')).sum()}/500), câu bất định nhất trước. Hệ số bộ gộp: {np.round(head[-1].coef_[0], 3).tolist()}, học trên {len(q)} câu Val.", ""]
    f = lambda i: bench.aurc(y[i], s1[i]) - bench.aurc(y[i], s0[i]); p, ci = T.p_less(f, g); o += ["## Giả thuyết chính", "", f"AURC tác tử {bench.aurc(y, s0):.4f} → tác tử + giám khảo {bench.aurc(y, s1):.4f}; hiệu {f(np.arange(n)):+.4f} [{ci[0]:+.4f}; {ci[1]:+.4f}], p một phía {p:.4f}: **{'đạt' if p < .05 else 'không đạt'}**.", "", "## Theo bộ", "", "| Bộ | Câu | AUROC tác tử | + giám khảo | Hiệu [KTC 95%] | AURC tác tử | + giám khảo | ECE / NLL tác tử | ECE / NLL + giám khảo |", "|---|---|---|---|---|---|---|---|---|"]
    for nm, m in (("VMMU", part == "test_vi"), ("EXAMS-V", part == "test_en"), ("Hai tập sạch", np.ones(n, bool))):
        i_ = np.where(m)[0]; c, _ = bench.boot_diff(lambda j: A(y[i_][j], s1[i_][j]) - A(y[i_][j], s0[i_][j]), g[i_], 2000); o.append(f"| {nm} | {len(i_)} | {A(y[i_], s0[i_]):.3f} | {A(y[i_], s1[i_]):.3f} | {A(y[i_], s1[i_]) - A(y[i_], s0[i_]):+.3f} [{c[0]:+.3f}; {c[1]:+.3f}] | {bench.aurc(y[i_], s0[i_]):.3f} | {bench.aurc(y[i_], s1[i_]):.3f} | {bench.ece(y[i_], P1[i_]):.3f} / {bench.nll(y[i_], P1[i_]):.3f} | {bench.ece(y[i_], Pn[i_]):.3f} / {bench.nll(y[i_], Pn[i_]):.3f} |")
    o += ["", "## Trên các câu đã chạy (nhóm bất định, không đại diện cả bộ)", "", "| Bộ | Câu | Không chốt được | Qwen | Gemma (không chốt tính sai) | Gemma trên câu chốt được / Qwen cùng câu | Đổi sang Gemma khi chốt được và khác | Gemini | Sai khi trùng / khác |", "|---|---|---|---|---|---|---|---|---|"]
    for nm, m in (("VMMU", part == "test_vi"), ("EXAMS-V", part == "test_en")):
        i_ = np.where(m & has)[0]
        if not len(i_):
            continue
        sw = (~na[i_]) & (x[i_] == 1); fin = np.where(sw, gw[i_], y[i_]); a_ = ~na[i_]; ag = x[i_] == 0; o.append(f"| {nm} | {len(i_)} | {na[i_].mean():.3f} | {1 - y[i_].mean():.3f} | {1 - gw[i_].mean():.3f} | {1 - gw[i_][a_].mean():.3f} / {1 - y[i_][a_].mean():.3f} | {1 - fin.mean():.3f} (đổi {sw.mean():.2f}) | {(1 - np.nanmean(fw[i_])) if np.isfinite(fw[i_]).any() else float('nan'):.3f} | {y[i_][ag].mean():.3f} / {y[i_][~ag].mean():.3f} |")
    o += ["", "## Toàn bộ, sau khi áp luật đổi đáp án (câu chưa chạy giữ Qwen)", "", "| Bộ | Câu | Qwen một mình | Qwen + đổi sang Gemma | Gemini một mình |", "|---|---|---|---|---|"]
    for nm, m in (("VMMU", part == "test_vi"), ("EXAMS-V", part == "test_en")):
        i_ = np.where(m)[0]; sw = has[i_] & (~na[i_]) & (x[i_] == 1); o.append(f"| {nm} | {len(i_)} | {1 - y[i_].mean():.3f} | {1 - np.where(sw, gw[i_], y[i_]).mean():.3f} | {(1 - np.nanmean(fw[i_])) if np.isfinite(fw[i_]).any() else float('nan'):.3f} |")
    t = "\n".join(o) + "\n"; out_f.write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main(sys.argv[1:])
