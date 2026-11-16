"""EXPLORATORY (07/11/2026, labels open). Headroom of combining the parts of the agent, before building anything:
 1. Arbitration: when Qwen and Gemini disagree, can the agent's own score pick the right one (ensemble above Gemini alone)?
 2. Gain-aware routing: route by P(Qwen wrong and Gemini right) instead of P(Qwen wrong); Gemini's misses predicted from Qwen's states.
 3. One Gemini call, three uses: PPI audit when Gemini was called only on the routed share (stand-in = disagreement there, agent probability elsewhere).
python scripts/explore2_07_11.py -> results/thesis/tables/viega/explore2_07_11.md
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression as LR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_07_11 as X  # noqa: E402
import score_reserve_07_11 as S  # noqa: E402

A, logit, T = S.A, S.logit, S.T


def gem_probe(Tr, Ev):
    """Probe on Qwen's pre-thinking and end states for 'Gemini wrong' (difficulty for the strong model); out-of-fold on training rows."""
    m = np.isfinite(Tr["gw"]); g = np.unique(Tr["group"], return_inverse=True)[1]; Xtr = np.hstack([Tr["pre"], Tr["end"]]); oof = np.full(len(g), np.nan); idx = np.where(m)[0]
    mk = lambda: make_pipeline(StandardScaler(), LR(C=.001, max_iter=3000))
    for a, b in T.groups_folds(g[idx]):
        oof[idx[b]] = mk().fit(Xtr[idx[a]], Tr["gw"][idx[a]]).decision_function(Xtr[idx[b]])
    return oof, mk().fit(Xtr[idx], Tr["gw"][idx]).decision_function(np.hstack([Ev["pre"], Ev["end"]]))


def scenario(Tr, Ev, name, rng):
    oof, ev = S.fit_tools(Tr, Ev); P1, P1o = S.head(oof, ev, Tr, ["pre", "entropy", "text", "end", "self"]); go, ge = gem_probe(Tr, Ev)
    t = np.isfinite(P1o) & np.isfinite(Tr["gw"]) & np.isfinite(Tr["gem"]); e = np.isfinite(P1) & np.isfinite(Ev["gw"]) & np.isfinite(Ev["gem"])
    y, gw, dis, p, gp = Ev["y"][e], Ev["gw"][e], Ev["gem"][e] > 0, P1[e], ge[e]; n = len(y)
    o = [f"## {name} ({n} câu)", "", f"Qwen đúng {1 - y.mean():.3f}; Gemini đúng {1 - gw.mean():.3f}; ít nhất một bên đúng {1 - (y * gw).mean():.3f}; hai bên khác nhau {dis.mean():.3f}.",
         f"Bộ dò 'Gemini sai' đọc từ trạng thái của Qwen: AUROC {A(gw, gp):.3f} (trên dữ liệu học, ngoài phần: {A(Tr['gw'][t], go[t]):.3f}).", ""]
    # 1. arbitration on disagreements
    Xt = np.column_stack([logit(P1o[t]), go[t]]); dt = Tr["gem"][t] > 0; Xe = np.column_stack([logit(p), gp])
    mq = make_pipeline(StandardScaler(), LR(max_iter=2000)).fit(Xt[dt], 1 - Tr["y"][t][dt]); mg = make_pipeline(StandardScaler(), LR(max_iter=2000)).fit(Xt[dt], 1 - Tr["gw"][t][dt])
    pick_q = dis & (mq.predict_proba(Xe)[:, 1] > mg.predict_proba(Xe)[:, 1]); acc_arb = np.where(pick_q, 1 - y, 1 - gw).mean(); acc_or = np.where(dis, np.maximum(1 - y, 1 - gw), 1 - gw).mean()
    o += [f"**1. Trọng tài khi hai bên khác nhau** ({dis.sum()} câu khác; Qwen đúng trong số đó {(1 - y[dis]).mean():.3f}, Gemini đúng {(1 - gw[dis]).mean():.3f}). Luôn theo Gemini {1 - gw.mean():.3f}; trọng tài học được {acc_arb:.3f} (chọn Qwen ở {pick_q.sum()} câu); trần (biết trước bên đúng) {acc_or:.3f}.", ""]
    # 2. gain-aware routing
    gain = lambda Xm, yq, yg: [make_pipeline(StandardScaler(), LR(max_iter=2000)).fit(Xm, c) for c in ((yq == 1) & (yg == 0), (yq == 0) & (yg == 1))]
    mgain, mloss = gain(Xt, Tr["y"][t], Tr["gw"][t]); eg = mgain.predict_proba(Xe)[:, 1] - mloss.predict_proba(Xe)[:, 1]
    o += ["**2. Chuyển câu sang Gemini: theo P(Qwen sai) so với theo lợi ích dự đoán P(Qwen sai, Gemini đúng) − P(Qwen đúng, Gemini sai)**", "", "| Ngân sách | Ngẫu nhiên | Theo tác tử (đã khóa) | Theo lợi ích | Trần | Trong câu chuyển theo tác tử: lợi / hòa / hại |", "|---|---|---|---|---|---|"]
    for b in (.1, .3, .5):
        k = int(b * n); route = lambda s: np.where(np.isin(np.arange(n), np.argsort(-s)[:k]), 1 - gw, 1 - y).mean(); top = np.argsort(-p)[:k]
        best = np.sort((y - gw))[::-1][:k]; orc = (1 - y).mean() + best.clip(0).sum() / n; rnd = np.mean([route(rng.random(n)) for _ in range(200)])
        o.append(f"| {b:.0%} | {rnd:.3f} | {route(p):.3f} | {route(eg):.3f} | {orc:.3f} | {((y[top] == 1) & (gw[top] == 0)).mean():.2f} / {(y[top] == gw[top]).mean():.2f} / {((y[top] == 0) & (gw[top] == 1)).mean():.2f} |")
    # 3. PPI audit with Gemini called only on the routed share
    f_full = dis.astype(float); o += ["", "**3. Một lần gọi Gemini, ba việc: kiểm toán PPI khi chỉ gọi Gemini ở phần được chuyển** (nhãn thay thế = Gemini khác Qwen ở câu đã gọi, xác suất của tác tử ở câu chưa gọi). 300 lần rút; giữ / sai / vượt đo ngoài tập kiểm toán.", "",
                                    "| Mức | Nhãn người | Clopper–Pearson | PPI, gọi Gemini 0% (chỉ tác tử) | PPI, gọi 30% | PPI, gọi 50% | PPI, gọi 100% |", "|---|---|---|---|---|---|---|"]
    fs = {}
    for b in (0, .3, .5, 1.):
        on = np.zeros(n, bool); on[np.argsort(-p)[:int(b * n)]] = True; fs[b] = np.where(on, f_full, p)
    for al in (.1, .2):
        for na in (25, 50):
            res = {key: [] for key in ["cp", 0, .3, .5, 1.]}
            for _ in range(X.ND):
                lab = rng.choice(n, na, replace=False); rest = np.ones(n, bool); rest[lab] = False
                for key in res:
                    th = X.cp_thr(p[lab], y[lab], al) if key == "cp" else X.ppi_thr(p, fs[key], lab, y, al); kk = rest & (p <= th); res[key].append((kk.sum() / rest.sum(), y[kk].mean() if kk.any() else 0.))
            cell = lambda v: f"{np.mean([a for a, _ in v]):.2f} / {np.mean([b_ for _, b_ in v]):.3f} / {np.mean([b_ > al for _, b_ in v]):.0%}"
            o.append(f"| {al:.0%} | {na} | " + " | ".join(cell(res[k]) for k in res) + " |")
    return o + [""]


def main():
    dev, mmr, te = S.rows_dev(); rng = np.random.default_rng(2026); vi = te["src"] == "test_vi"; out = ["# KHÁM PHÁ 07/11, phần 2 (nhãn đã mở; không phải kết quả xác nhận)", ""]
    out += scenario(S.cat(dev, mmr, S.take(te, ~vi)), S.take(te, vi), "VMMU phần Chấm", rng)
    out += scenario(S.cat(dev, te), mmr, "MMMU-Pro phần Chấm phụ", rng)
    t = "\n".join(out) + "\n"; (S.B.OUT / "explore2_07_11.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
