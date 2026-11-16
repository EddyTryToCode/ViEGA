"""Gate of docs/plan_07_11.md part B on Chọn: does VisualPRM add to the agent? Same rule as the gate of 02/11 (+0.02 pooled AUROC, CI above 0, each set >= -0.01). Test rows are reported as exploration only.
python scripts/score_prm_val_07_11.py <prm.jsonl> -> results/thesis/tables/viega/prm_val_07_11.md
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_view_val_02_11 as SV  # noqa: E402

A, bench, logit = SV.A, SV.bench, SV.logit


def feats(sc):
    s = np.array(sc, float); body = s[:-1] if len(s) > 1 else s; return [1 - body.mean(), 1 - body.min(), 1 - s[-1]]


def main(path):
    prm = {}
    for l in open(path):
        r = json.loads(l)
        if "scores" in r and r["scores"]:
            prm[r["id"]] = feats(r["scores"])
    q = np.array([i for i in range(len(SV.va)) if SV.sid[i] in prm and np.isfinite(SV.P1[i])]); X = np.array([prm[SV.sid[i]] for i in q]); y, g, dom = SV.y[q], SV.g[q], SV.dom[q]
    full = np.full((len(SV.va), 3), np.nan); full[q] = X
    s0, p0 = SV.cv(logit(SV.P1[q])[:, None], q); s1, p1 = SV.cv(np.column_stack([logit(SV.P1[q]), X]), q)
    c, _ = bench.boot_diff(lambda i: A(y[i], s1[i]) - A(y[i], s0[i]), g, 2000); au = A(y, s1) - A(y, s0); o = ["# VisualPRM trên Chọn (docs/plan_07_11.md, phần B)", "", f"{len(q)} câu. Đặc trưng: 1 − trung bình, 1 − nhỏ nhất (các bước), 1 − bước đáp án.", "", "| | MMMU-Pro | VMMU | Gộp |", "|---|---|---|---|"]
    for k, nm in enumerate(("1 − trung bình", "1 − nhỏ nhất", "1 − bước đáp án")):
        o.append(f"| VisualPRM một mình, {nm} | {A(y[dom == 'M'], X[dom == 'M', k]):.3f} | {A(y[dom == 'V'], X[dom == 'V', k]):.3f} | {A(y, X[:, k]):.3f} |")
    per = {}
    for k in ("M", "V"):
        m = dom == k; cc, _ = bench.boot_diff(lambda i: A(y[m][i], s1[m][i]) - A(y[m][i], s0[m][i]), g[m], 1500); per[k] = (A(y[m], s0[m]), A(y[m], s1[m]), cc)
    o.append(f"| Tác tử | {per['M'][0]:.3f} | {per['V'][0]:.3f} | {A(y, s0):.3f} |"); o.append(f"| Tác tử + VisualPRM | {per['M'][1]:.3f} | {per['V'][1]:.3f} | {A(y, s1):.3f} |")
    ok = au >= .02 and c[0] > 0 and all(per[k][1] - per[k][0] >= -.01 for k in per)
    o += ["", f"Hiệu AUROC gộp {au:+.3f} [{c[0]:+.3f}; {c[1]:+.3f}]; MMMU-Pro {per['M'][1] - per['M'][0]:+.3f} [{per['M'][2][0]:+.3f}; {per['M'][2][1]:+.3f}]; VMMU {per['V'][1] - per['V'][0]:+.3f} [{per['V'][2][0]:+.3f}; {per['V'][2][1]:+.3f}].", f"AURC {bench.aurc(y, s0):.3f} → {bench.aurc(y, s1):.3f}; NLL {bench.nll(y, p0):.3f} → {bench.nll(y, p1):.3f}.", "", f"**Cổng: {'ĐẠT' if ok else 'KHÔNG ĐẠT'}.**", ""]
    # exploration on the opened test sets: VisualPRM alone
    S = bench.load_split(); recs = {json.loads(l)["sample_id"]: json.loads(l) for f in ("p0", "p1") for l in open(R / f"results/thesis/viega/test_02_11/{f}.jsonl")}
    o += ["## Khám phá trên phần Chấm (đã mở), VisualPRM một mình", "", "| Bộ | Câu | 1 − trung bình | 1 − nhỏ nhất | 1 − bước đáp án |", "|---|---|---|---|---|"]
    for part, nm in (("test_vi", "VMMU"), ("test_en", "EXAMS-V")):
        ids = [s for s in recs if S[s] == part and s in prm]; yy = np.array([float(SV.P.wr(recs[s])) for s in ids]); XX = np.array([prm[s] for s in ids])
        o.append(f"| {nm} | {len(ids)} | " + " | ".join(f"{A(yy, XX[:, k]):.3f}" for k in range(3)) + " |")
    t = "\n".join(o) + "\n"; (SV.B.OUT / "prm_val_07_11.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main(sys.argv[1])
