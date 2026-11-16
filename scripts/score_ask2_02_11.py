"""Experiment 12 (docs/plan_02_11_phuluc.md, section 3): self-grading with the trace in context. Same rows for every comparison; no fitting for the self-grade itself.
python scripts/score_ask2_02_11.py -> results/thesis/tables/viega/ask2_02_11.md
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score as A

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_light_model_01_11 as M  # noqa: E402
import make_modal_ask_02_11 as K  # noqa: E402
from src.thesis import bench  # noqa: E402

P = M.P; d = M.D(); PD = P.ap.PD; Z = np.load(M.C / "layers.npz")


def read(tag, root="states_ask2", ask=True):
    o = {}
    for f in sorted((PD / root / tag).glob("*.npz")):
        z = np.load(f); q = json.loads(str(z["meta"])); L = json.loads(str(z["letters"])); c = K.code(q["sid"]); a, b = L.get("1", 0), L.get("2", 0); o[q["sid"]] = dict(code=c, a=a, b=b, y=float(not q["correct"]), end=z["H"][4].astype(np.float32))
    return o


def true_prob(r, code):
    yes, no = (r["a"], r["b"]) if code == 0 else (r["b"], r["a"]); return yes / (yes + no + 1e-12)


base = read("ask", "states_ask"); swap, err = read("swap"), read("err"); ids = sorted(set(base) & set(swap) & set(err)); idx = {s: i for i, s in enumerate(d.sid) if d.src[i] in ("pilot", "held", "H", "T")}; ii = np.array([idx[s] for s in ids]); y = d.y[ii]; dom = d.dom[ii]; G = d.gid[ii]
p0 = np.array([true_prob(base[s], K.code(s)) for s in ids]); p1 = np.array([true_prob(swap[s], 1 - K.code(s)) for s in ids]); pe = np.array([true_prob(err[s], K.code(s)) for s in ids]); logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
avg = (logit(p0) + logit(p1)) / 2; avg3 = (logit(p0) + logit(p1) + logit(pe)) / 3; end16 = Z["4_2"][ii]; end20 = Z["4_3"][ii]; pre = Z["0_5"][ii]; o = ["# Tự chấm kèm lời giải (thăm dò, không phải kết quả giữ riêng)", "", f"{len(ids)} câu: MMMU-Pro {(dom == 'M').sum()}, VMMU {(dom == 'V').sum()}. Bộ dò học trên toàn bộ phần còn lại, phần này không học gì cho tự chấm.", "", "| Tín hiệu | MMMU-Pro | VMMU | Gộp |", "|---|---|---|---|"]
def row(nm, s):
    return f"| {nm} | {A(y[dom == 'M'], s[dom == 'M']):.3f} | {A(y[dom == 'V'], s[dom == 'V']):.3f} | {A(y, s):.3f} |"
for nm, s in (("Hỏi đúng hay sai, mã 1 là đúng hoặc mã 2 là đúng, một lượt", -logit(p0)), ("Như trên, mã ngược", -logit(p1)), ("Trung bình hai mã", -avg), ("Hỏi có lỗi không", -logit(pe)), ("Trung bình cả ba", -avg3), ("Dò-sau, lớp 16", end16), ("Dò-sau, lớp 20", end20), ("Dò-trước, lớp 28", pre), ("Số token", np.log1p(d.ln[ii]))):
    o.append(row(nm, s))
c, _ = bench.boot_diff(lambda i: A(y[i], -avg3[i]) - A(y[i], end20[i]), G); o += ["", f"Trung bình cả ba so với Dò-sau lớp 20, gộp: {A(y, -avg3) - A(y, end20):+.3f} [{c[0]:+.3f}; {c[1]:+.3f}]. Hỏi một lượt, đúng khi P(đúng) > 0,5: giữ lại {(p0 > .5).mean():.3f} câu, đúng {1 - y[p0 > .5].mean():.3f}; báo sai đúng {y[p0 <= .5].mean():.3f}."]
# Pairs of one question, one right trace and one wrong, same code in the pair
e11, first = read("E11"), read("first"); yy = []; ps = []; pr = []; send = []
fy = {s: float(not P.ap.preds(("E4/thinking/C0" if s.startswith("MMMU") else "E3/thinking/C0"))[s]["is_correct"]) for s in e11}
for s in e11:
    f = first.get(s) or base.get(s)
    if f is None or fy[s] == e11[s]["y"]:
        continue
    pf, pe11 = true_prob(f, f["code"] if s in first else K.code(s)), true_prob(e11[s], e11[s]["code"]); wrong_lower = (pe11 < pf) if e11[s]["y"] == 1 else (pf < pe11); tie = abs(pe11 - pf) < 1e-9; yy.append(.5 if tie else float(wrong_lower)); ps.append(s)
h = np.array(yy); g = np.random.default_rng(3407); v = [h[g.integers(0, len(h), len(h))].mean() for _ in range(5000)]; byd = {k: np.mean([x for x, s in zip(h, ps) if s.startswith("MMMU") == (k == "M")]) for k in "MV"}
o += ["", f"## Cùng một câu, hai lời giải, một đúng một sai ({len(h)} cặp)", "", f"Lời giải sai bị tự chấm thấp hơn: **{h.mean():.3f} [{np.percentile(v, 2.5):.3f}; {np.percentile(v, 97.5):.3f}]**, MMMU-Pro {byd['M']:.3f}, VMMU {byd['V']:.3f}. Dò-sau lớp 16 trên 171 cặp là 0,632 [0,556; 0,702]."]
text = "\n".join(o) + "\n"; M.OUT.with_name("ask2_02_11.md").write_text(text, encoding="utf-8"); print(text)
