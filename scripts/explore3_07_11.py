"""EXPLORATORY (07/11/2026 evening, labels of these sets open; reserve labels not read). Three ideas, CPU only:
 1. PPI audit when Gemini is called on the routed share + a random 20% of the other items (+ the audit items), two-phase estimator.
 2. Active audit (Zrnic & Candès, ICML 2024: label where the stand-in is likely wrong, inverse-probability weights) and fixed-sequence threshold scan (Learn-then-Test).
 3. Three tiers: keep / Gemini / human; human budget spent where the final answer is most likely wrong, using the 'Gemini wrong' probe on Qwen's states.
python scripts/explore3_07_11.py -> results/thesis/tables/viega/explore3_07_11.md
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta
from sklearn.linear_model import LogisticRegression as LR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore2_07_11 as E2  # noqa: E402
import score_reserve_07_11 as S  # noqa: E402

A, logit = S.A, S.logit; Z, ND = 1.645, 200


def scan(p, ucb_of, nmin_ok, fixed):
    """Thresholds in increasing p. fixed=True: stop at the first threshold that fails once enough audit rows are kept (Learn-then-Test)."""
    best = -np.inf
    for t in np.unique(np.quantile(p, np.linspace(0, 1, 121))):
        ok, u = nmin_ok(t), ucb_of(t)
        if not ok:
            continue
        if u <= ucb_of.al:
            best = t
        elif fixed:
            break
    return best


def make_cp(p, y, lab, al):
    pl, yl = p[lab], y[lab]
    def u(t):
        k = pl <= t; m, e = k.sum(), yl[k].sum(); return beta.ppf(.95, e + 1, m - e) if m else 1.
    u.al = al; return u, (lambda t: (pl <= t).sum() >= 10)


def make_ppi(p, f, has_f, lab, w, y, al):
    """Two-phase PPI: f known on has_f; items of the pool without f are represented by a random subsample with known inclusion rate.
    w: inverse inclusion probability of each audit row (1 for uniform audit). Rectifier = weighted mean of (y - f) over audit rows kept."""
    def u(t):
        K = p <= t; nK = K.sum()
        if nK == 0:
            return 1.
        parts, var = 0., 0.
        for grp in (K & has_f["all"], K & ~has_f["all"]):
            if grp.sum() == 0:
                continue
            src = grp & has_f["any"]; fv = f[src]
            if len(fv) < 2:
                return 1.
            share = grp.sum() / nK; parts += share * fv.mean(); var += share ** 2 * fv.var(ddof=1) / len(fv)
        kl = K[lab]; m = kl.sum()
        if m < 10:
            return 1.
        r = (y[lab] - f[lab])[kl]; ww = w[lab][kl]; mr = (ww * r).sum() / ww.sum(); vr = (ww ** 2 * (r - mr) ** 2).sum() / ww.sum() ** 2 * m / max(m - 1, 1)
        return parts + mr + Z * np.sqrt(var + vr)
    u.al = al; return u, (lambda t: (p[lab] <= t).sum() >= 10)


def scenario(Tr, Ev, name, rng):
    oof, ev = S.fit_tools(Tr, Ev); P1, P1o = S.head(oof, ev, Tr, ["pre", "entropy", "text", "end", "self"]); PG, _ = S.head(oof, ev, Tr, ["pre", "entropy", "text", "end", "self", "gem"]); go, ge = E2.gem_probe(Tr, Ev)
    t = np.isfinite(P1o) & np.isfinite(Tr["gw"]) & np.isfinite(Tr["gem"]); e = np.isfinite(P1) & np.isfinite(Ev["gw"]) & np.isfinite(Ev["gem"]) & np.isfinite(PG)
    y, gw, dis, p, pg, gp = Ev["y"][e], Ev["gw"][e], Ev["gem"][e], P1[e], PG[e], ge[e]; n = len(y); o = [f"## {name} ({n} câu)", ""]
    # ---- 1 + 2: audit designs
    o += ["**1–2. Cách kiểm toán.** 200 lần rút; giữ / sai / tỉ lệ vượt, đo ngoài tập kiểm toán. 'Tuần tự' = dò ngưỡng từ câu chắc nhất, dừng ở ngưỡng đầu tiên không đạt.", "",
          "| Mức | Nhãn người | Clopper–Pearson | CP tuần tự | PPI, Gemini mọi câu | PPI tuần tự | PPI tuần tự, kiểm toán chủ động | PPI tuần tự, Gemini 30% chuyển + 20% ngẫu nhiên |", "|---|---|---|---|---|---|---|---|"]
    top = np.zeros(n, bool); top[np.argsort(-p)[:int(.3 * n)]] = True
    resid = np.where(dis > 0, 1 - pg, pg); pi_act = .5 / n + .5 * np.sqrt(resid) / np.sqrt(resid).sum()
    for al in (.1, .2):
        for na in (25, 50):
            res = {k: [] for k in range(6)}
            for _ in range(ND):
                lab = rng.choice(n, na, replace=False); rest = np.ones(n, bool); rest[lab] = False; one = np.ones(n)
                full = {"all": np.ones(n, bool), "any": np.ones(n, bool)}
                rnd = rng.random(n) < .2; part = {"all": top, "any": top | rnd | np.isin(np.arange(n), lab)}
                pick = rng.choice(n, na, replace=False, p=pi_act); w_act = np.ones(n); w_act[pick] = 1 / (na * pi_act[pick]); rest_a = np.ones(n, bool); rest_a[pick] = False
                th = [scan(p, *make_cp(p, y, lab, al), False, ), scan(p, *make_cp(p, y, lab, al), True), scan(p, *make_ppi(p, dis, full, lab, one, y, al), False), scan(p, *make_ppi(p, dis, full, lab, one, y, al), True),
                      scan(p, *make_ppi(p, dis, full, pick, w_act, y, al), True), scan(p, *make_ppi(p, dis, part, lab, one, y, al), True)]
                for k, tt in enumerate(th):
                    rr = rest_a if k == 4 else rest; kk = rr & (p <= tt); res[k].append((kk.sum() / rr.sum(), y[kk].mean() if kk.any() else 0.))
            cell = lambda v: f"{np.mean([a for a, _ in v]):.2f} / {np.mean([b for _, b in v]):.3f} / {np.mean([b > al for _, b in v]):.0%}"
            o.append(f"| {al:.0%} | {na} | " + " | ".join(cell(res[k]) for k in range(6)) + " |"); print(o[-1], flush=True)
    # ---- 3: three tiers
    final_wrong = np.where(top, gw, y); Xt = np.column_stack([logit(P1o[t]), go[t], Tr["gem"][t]]); mw = make_pipeline(StandardScaler(), LR(max_iter=2000)).fit(Xt, Tr["gw"][t])
    risk_fin = np.where(top, mw.predict_proba(np.column_stack([logit(p), gp, dis]))[:, 1], p)
    o += ["", f"**3. Ba cấp: giữ / Gemini (30% câu bất định nhất) / người.** Sau Gemini: đúng {1 - final_wrong.mean():.3f}. Người sửa đúng mọi câu được giao.", "",
          "| Ngân sách người | Ngẫu nhiên | Câu Qwen bất định nhất (ngoài phần đã chuyển) | Theo rủi ro của đáp án cuối (bộ dò 'Gemini sai' + khác nhau) | Trần |", "|---|---|---|---|---|"]
    for h in (.03, .05, .1):
        k = int(h * n); fix = lambda s: 1 - np.where(np.isin(np.arange(n), np.argsort(-s)[:k]), 0, final_wrong).mean()
        rq = np.where(top, -np.inf, p); orc = 1 - max(final_wrong.sum() - k, 0) / n; rnd = np.mean([fix(rng.random(n)) for _ in range(200)])
        o.append(f"| {h:.0%} | {rnd:.3f} | {fix(rq):.3f} | {fix(risk_fin):.3f} | {orc:.3f} |")
    o.append(f"\nAUROC cho 'đáp án cuối sai': rủi ro đáp án cuối {A(final_wrong, risk_fin):.3f}; P(Qwen sai) {A(final_wrong, p):.3f}.")
    return o + [""]


def main():
    dev, mmr, te = S.rows_dev(); rng = np.random.default_rng(2026); vi = te["src"] == "test_vi"; out = ["# KHÁM PHÁ 07/11, phần 3 (nhãn các bộ này đã mở; chưa đọc nhãn dự trữ)", ""]
    out += scenario(S.cat(dev, mmr, S.take(te, ~vi)), S.take(te, vi), "VMMU phần Chấm", rng)
    out += scenario(S.cat(dev, te), mmr, "MMMU-Pro phần Chấm phụ", rng)
    t = "\n".join(out) + "\n"; (S.B.OUT / "explore3_07_11.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
