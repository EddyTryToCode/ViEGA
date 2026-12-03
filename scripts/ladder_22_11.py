"""Tác tử leo thang ưu tiên chạy tại chỗ (docs/plan_thang_22_11.md, hash docs/plan_thang_22_11.sha256).
Actions after Qwen's scored answer: keep / resample locally (cost c_r, observe agreement; at most 2: SC2 then SC3) / call Gemini (c_g + c_p).
Agent: expected-utility dynamic programming over cross-fitted logistic beliefs; no threshold tuned on labels.
Baselines: B1 agent without resampling; B2 three-zone rule (a, b tuned); B3 always resample twice, Gemini if disagreement >= t (t tuned).
python scripts/ladder_22_11.py -> results/thesis/tables/viega/ladder_22_11.md (+ .json)
"""
import glob
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R), str(R / "scripts")]
import score_sc_10_11 as O  # noqa: E402
from src.thesis import bench  # noqa: E402

CG, CP, CR = (0.05, 0.1, 0.2), (0.0, 0.1, 0.3), (0.02, 0.05)
CELLS = list(product(CG, CP, CR)); NB = 2000; SEED = 2026


def data():
    z = np.load(R / "results/thesis/viega/final_bench_v1_0_scores.npz", allow_pickle=True)
    order = json.load(open(R / "results/thesis/viega/mm_order_08_11.json")); idx = {s: i for i, s in enumerate(z["sid"])}
    ii = np.array([idx[s] for s in order]); sid, st = z["sid"][ii], z["set"][ii]
    first = {}
    for p in ("results/thesis/viega/test_02_11/p0.jsonl", "results/thesis/viega/test_02_11/p1.jsonl"):
        first.update(O.load(R / p))
    sc = {}
    for k in (2, 3):
        d = {}
        for p in sorted(glob.glob(str(R / f"results/thesis/runs/E22/thinking/SC{k}/predictions*.jsonl"))):
            d.update(O.load(p))
        sc[k] = d
    dis = lambda s, k: O.sc_risk(first[s], [sc[k][s]])  # noqa: E731  (1 = differs or unparsed)
    d2 = np.array([dis(s, 2) for s in sid]); d3 = np.array([dis(s, 3) for s in sid])
    grp = np.array([bench.exam(s) if t == "VMMU" else s for s, t in zip(sid, st)])
    return dict(sid=sid, set=st, y=z["y"][ii], gw=z["gw"][ii], P=z["P1"][ii], d2=d2, d3=d3, grp=grp)


def folds(grp):
    u = np.unique(grp); rng = np.random.default_rng(SEED); f = dict(zip(rng.permutation(u), np.arange(len(u)) % 5))
    return np.array([f[g] for g in grp])


def lr(X, t):
    if len(np.unique(t)) < 2:
        c = float(t.mean()); return lambda Z: np.full(len(Z), c)
    m = LogisticRegression(C=1.0, max_iter=2000).fit(X, t); return lambda Z: m.predict_proba(Z)[:, 1]


def beliefs(D, tr, te):
    L = np.log(np.clip(D["P"], 1e-6, 1 - 1e-6) / np.clip(1 - D["P"], 1e-6, 1)); X0 = L[:, None]
    X1 = np.c_[L, D["d2"]]; X2 = np.c_[L, D["d2"], D["d3"]]; y, g = D["y"], D["gw"]
    out = {}
    for nm, X, t in (("y0", X0, y), ("g0", X0, g), ("d2", X0, D["d2"]), ("y1", X1, y), ("g1", X1, g), ("d3", X1, D["d3"]), ("y2", X2, y), ("g2", X2, g)):
        out[nm] = lr(X[tr], t[tr])
    def at(nm, Z):
        return out[nm](Z)
    # counterfactual features for the dynamic programme
    Lt = L[te][:, None]; B = {}
    for a in (0, 1):
        for b in (0, 1):
            B[("y2", a, b)] = at("y2", np.c_[Lt, np.full(len(Lt), a), np.full(len(Lt), b)]); B[("g2", a, b)] = at("g2", np.c_[Lt, np.full(len(Lt), a), np.full(len(Lt), b)])
        B[("y1", a)] = at("y1", np.c_[Lt, np.full(len(Lt), a)]); B[("g1", a)] = at("g1", np.c_[Lt, np.full(len(Lt), a)]); B[("d3", a)] = at("d3", np.c_[Lt, np.full(len(Lt), a)])
    B["y0"], B["g0"], B["d2"] = at("y0", Lt), at("g0", Lt), at("d2", Lt)
    return B


def run_agent(D, te, B, cg, cp, cr):
    y, g, d2, d3 = D["y"][te], D["gw"][te], D["d2"][te].astype(int), D["d3"][te].astype(int); n = len(y)
    keep = lambda p: 1 - p  # noqa: E731
    gem = lambda q: 1 - q - cg - cp  # noqa: E731
    V2 = {(a, b): np.maximum(keep(B[("y2", a, b)]), gem(B[("g2", a, b)])) for a in (0, 1) for b in (0, 1)}
    V1 = {}; R1 = {}
    for a in (0, 1):
        r = -cr + B[("d3", a)] * V2[(a, 1)] + (1 - B[("d3", a)]) * V2[(a, 0)]; R1[a] = r
        V1[a] = np.maximum(np.maximum(keep(B[("y1", a)]), gem(B[("g1", a)])), r)
    R0 = -cr + B["d2"] * V1[1] + (1 - B["d2"]) * V1[0]
    u = np.zeros(n); acc = np.zeros(n); call = np.zeros(n); nres = np.zeros(n)
    for i in range(n):
        o = [keep(B["y0"][i]), gem(B["g0"][i]), R0[i]]; c = int(np.argmax(o)); cost = 0.0
        if c == 2:
            cost += cr; nres[i] += 1; a = d2[i]
            o = [keep(B[("y1", a)][i]), gem(B[("g1", a)][i]), R1[a][i]]; c = int(np.argmax(o))
            if c == 2:
                cost += cr; nres[i] += 1; b = d3[i]
                c = 0 if keep(B[("y2", a, b)][i]) >= gem(B[("g2", a, b)][i]) else 1
        if c == 1:
            cost += cg + cp; call[i] = 1; acc[i] = 1 - g[i]
        else:
            acc[i] = 1 - y[i]
        u[i] = acc[i] - cost
    return u, acc, call, nres


def run_b1(D, te, B, cg, cp):
    y, g = D["y"][te], D["gw"][te]; call = ((1 - B["g0"] - cg - cp) > (1 - B["y0"])).astype(float)
    acc = np.where(call == 1, 1 - g, 1 - y); return acc - call * (cg + cp), acc, call, np.zeros(len(y))


def b2_rule(P, y, g, d2, a, b, cg, cp, cr):
    mid = (P >= a) & (P <= b); hi = P > b; call = hi | (mid & (d2 == 1)); acc = np.where(call, 1 - g, 1 - y)
    return acc - call * (cg + cp) - mid * cr, acc, call.astype(float), mid.astype(float)


def b3_rule(y, g, r, t, cg, cp, cr):
    call = r >= t; acc = np.where(call, 1 - g, 1 - y); return acc - call * (cg + cp) - 2 * cr, acc, call.astype(float), np.full(len(y), 2.0)


def main():
    D = data(); n = len(D["y"]); F = folds(D["grp"]); r3 = (D["d2"] + D["d3"]) / 2
    res = {c: {m: [np.zeros(n) for _ in range(4)] for m in ("agent", "B1", "B2", "B3")} for c in CELLS}
    for f in range(5):
        tr, te = np.where(F != f)[0], np.where(F == f)[0]; B = beliefs(D, tr, te)
        grid = np.quantile(D["P"][tr], np.linspace(0, 1, 41))
        for c in CELLS:
            cg, cp, cr = c
            for m, out in (("agent", run_agent(D, te, B, cg, cp, cr)), ("B1", run_b1(D, te, B, cg, cp))):
                for j in range(4):
                    res[c][m][j][te] = out[j]
            Ptr, ytr, gtr, d2tr = D["P"][tr], D["y"][tr], D["gw"][tr], D["d2"][tr]
            best = max(((a, b) for a in grid for b in grid if a <= b), key=lambda ab: b2_rule(Ptr, ytr, gtr, d2tr, ab[0], ab[1], cg, cp, cr)[0].mean())
            out = b2_rule(D["P"][te], D["y"][te], D["gw"][te], D["d2"][te], best[0], best[1], cg, cp, cr)
            for j in range(4):
                res[c]["B2"][j][te] = out[j]
            t = max((0.0, 0.5, 1.0, 1.5), key=lambda t: b3_rule(ytr, gtr, r3[tr], t, cg, cp, cr)[0].mean())
            out = b3_rule(D["y"][te], D["gw"][te], r3[te], t, cg, cp, cr)
            for j in range(4):
                res[c]["B3"][j][te] = out[j]
    g = np.unique(D["grp"], return_inverse=True)[1]; idx = [np.where(g == k)[0] for k in range(g.max() + 1)]; rng = np.random.default_rng(SEED)
    U = {m: np.stack([res[c][m][0] for c in CELLS]) for m in ("agent", "B1", "B2", "B3")}
    A = {m: np.stack([res[c][m][1] for c in CELLS]) for m in ("agent", "B1")}; C = {m: np.stack([res[c][m][2] for c in CELLS]) for m in ("agent", "B1")}
    pos = np.array([c[1] > 0 for c in CELLS])
    def stats(pick):
        u = {m: U[m][:, pick].mean(1) for m in U}
        h1 = np.mean(u["agent"] - np.maximum(u["B2"], u["B3"]))
        dc = np.mean(C["agent"][pos][:, pick].mean(1) - C["B1"][pos][:, pick].mean(1)); da = np.mean(A["agent"][pos][:, pick].mean(1) - A["B1"][pos][:, pick].mean(1))
        return h1, dc, da
    full = stats(np.arange(n)); bs = []
    for _ in range(NB):
        bs.append(stats(np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])))
    bs = np.array(bs)
    p1 = float(np.mean(bs[:, 0] <= -0.005)); p2 = float(max(np.mean(bs[:, 1] >= 0), np.mean(bs[:, 2] <= -0.005)))
    ps = sorted([("GT1", p1), ("GT2", p2)], key=lambda x: x[1]); passed = {}; ok = True
    for j, (nm, p) in enumerate(ps):
        ok = ok and p <= 0.05 / (2 - j); passed[nm] = ok
    q = lambda v, a: float(np.quantile(v, a))  # noqa: E731
    o = ["# Tác tử leo thang ưu tiên chạy tại chỗ (docs/plan_thang_22_11.md, đăng ký trước)", "",
         f"917 câu Chấm, nhãn bản 1.0, học chéo 5 phần (hạt {SEED}); bootstrap {NB} lần theo đề (VMMU) hoặc câu (EXAMS-V).", "",
         "## Giả thuyết (Holm trên hai giả thuyết)", "",
         f"- GT1 không kém: trung bình 18 ô của (tác tử − đối chứng tốt hơn trong B2, B3) = {full[0]:+.4f}, cận dưới một phía 95% {q(bs[:, 0], .05):+.4f} (ngưỡng −0,005); p = {p1:.4f}; **{'đạt' if passed['GT1'] else 'không đạt'}**",
         f"- GT2 ít lượt gọi hơn B1 (12 ô có chi phí riêng tư): hiệu tỉ lệ gọi {full[1]:+.4f}, cận trên một phía 95% {q(bs[:, 1], .95):+.4f}; hiệu độ chính xác {full[2]:+.4f}, cận dưới {q(bs[:, 2], .05):+.4f}; p = {p2:.4f}; **{'đạt' if passed['GT2'] else 'không đạt'}**", "",
         "## Từng ô", "", "| c_g | c_p | c_r | Lợi ích: tác tử / B1 / B2 / B3 | Đúng: tác tử / B1 | Gọi Gemini: tác tử / B1 / B2 / B3 | Giải lại mỗi câu: tác tử / B2 |", "|---|---|---|---|---|---|---|"]
    for k, c in enumerate(CELLS):
        r = res[c]
        o.append(f"| {c[0]} | {c[1]} | {c[2]} | " + " / ".join(f"{r[m][0].mean():.4f}" for m in ("agent", "B1", "B2", "B3")) + f" | {r['agent'][1].mean():.3f} / {r['B1'][1].mean():.3f} | "
                 + " / ".join(f"{r[m][2].mean():.1%}" for m in ("agent", "B1", "B2", "B3")) + f" | {r['agent'][3].mean():.2f} / {r['B2'][3].mean():.2f} |")
    o += ["", "## Tách bộ đề (trung bình 18 ô)", "", "| Bộ | Lợi ích: tác tử / B1 / B2 / B3 | Gọi Gemini: tác tử / B1 | Giải lại mỗi câu: tác tử |", "|---|---|---|---|"]
    for part in ("VMMU", "EXAMS-V"):
        m = D["set"] == part
        o.append(f"| {part} ({m.sum()} câu) | " + " / ".join(f"{U[x][:, m].mean():.4f}" for x in ("agent", "B1", "B2", "B3")) + f" | {C['agent'][:, m].mean():.1%} / {C['B1'][:, m].mean():.1%} | {np.stack([res[c]['agent'][3] for c in CELLS])[:, m].mean():.2f} |")
    t = "\n".join(o) + "\n"; (R / "results/thesis/tables/viega/ladder_22_11.md").write_text(t, encoding="utf-8")
    json.dump(dict(full=list(full), p=dict(GT1=p1, GT2=p2), passed=passed, cells={str(c): {m: [float(v.mean()) for v in res[c][m]] for m in res[c]} for c in CELLS}),
              open(R / "results/thesis/tables/viega/ladder_22_11.json", "w"), indent=1)
    print(t)


if __name__ == "__main__":
    main()
