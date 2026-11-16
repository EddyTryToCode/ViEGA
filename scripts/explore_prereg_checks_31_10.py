"""Checks before locking docs/plan_01_11.md, development data only (31/10/2026). No held-out label is read here.
  validity  live entropy (readcheck greedy, HF) against stored re-forward entropy on the same items
  features  which features carry the signal; a last round of variants; training composition; dev -> known held-out comparators
  power     spread of the paired AUROC difference at the held-out sizes; chance of passing a non-inferiority margin
  decision  accuracy and thinking tokens when routing to Gemini, so that an AUROC margin means something
  optimism  repeated split-half: how much the best configuration chosen on one half loses on the other half
python scripts/explore_prereg_checks_31_10.py validity features power decision optimism -> results/thesis/tables/viega/prereg_checks_31_10.md
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import norm, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import analyze_gpu_tests_31_10 as A  # noqa: E402
from src.thesis import paths  # noqa: E402

warnings.filterwarnings("ignore", message="Mean of empty slice")
rows, n, y, part, subj, gem, H0, He, E, out, f3, cv, stack, logit = A.rows, A.n, A.y, A.part, A.subj, A.gem, A.H0, A.He, A.E, A.out, A.f3, A.cv, A.stack, A.logit
ap, PD = E.ap, A.PD
ln = np.array([len(r["tok"]) for r in rows], float)
log_len = np.log1p(ln)
F = np.array([E.entropy_features(r["tok"], r["piv"], len(r["tok"]), 10 ** 6) for r in rows], float)
F1 = np.array([E.entropy_features(r["tok"], r["piv"], len(r["tok"]), 1024) for r in rows], float)
NAMES = ["xong", "log số token", "entropy TB", "entropy 10% cao", "NLL TB", "entropy từ chuyển ý", "tỉ lệ từ chuyển ý", "tỉ lệ entropy > 1", "entropy cuối − đầu", "đỉnh nửa đầu − nửa sau", "NLL 10% cao"]
DC = {k: np.array([ap.deepconf(r["tok"])[k] for r in rows], float) for k in ("conf_lowest", "conf_bottom10", "conf_tail")}
ok_all = np.ones(n, bool)
rel = log_len.copy()
for k in "MHX":
    for g in set(subj[part == k]):
        m = (part == k) & (subj == g); rel[m] -= log_len[m].mean()
MH = part != "X"


def auc2(s):
    return roc_auc_score(y[part == "M"], s[part == "M"]), roc_auc_score(y[part == "H"], s[part == "H"])


def sm(S):
    return np.nanmean(S, 0)


def load_window(N=1024, layers=(2, 5)):
    tag = lambda r: "E4__thinking__C0" if r["dom"] == "M" else ("E1__thinking__C0" if r["sid"] in A.sH else "E5__thinking__C0")
    j = A.NS.index(N); W = {li: np.zeros((n, 4096), np.float32) for li in layers}
    for i, r in enumerate(rows):
        P = np.load(PD / "states_prefix" / tag(r) / f"{r['sid']}.npz")["P"]
        for li in layers:
            W[li][i] = P[j, 1, li]
    return W


def validity():
    out("## Đo trực tiếp so với đọc lại: entropy từng token"); out()
    tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking", local_files_only=True)
    pr = {k: ap.preds(k) for k in ("E4/thinking/C0", "E1/thinking/C0", "E5/thinking/C0")}
    same, a_m, b_m, a_t, b_t, Y, Pt, tok_corr, n_al = [], [], [], [], [], [], [], [], []
    for f in (PD / "readcheck").glob("*.json"):
        d = json.load(open(f)); i = A.idx.get(d["sid"])
        if i is None:
            continue
        ids = tk(pr[d["run"]][d["sid"]].get("reasoning_content") or "", add_special_tokens=False)["input_ids"]
        live = d["think"][0]; L, e = live["ids"], np.array(live["ent"], float)
        off = 0
        if L[:1] and ids[:1] and L[0] != ids[0]:  # the live stream may start with the think tag's newline
            off = next((k for k in range(1, 4) if L[k:k + 1] == ids[:1]), 0)
        k = 0
        while k + off < len(L) and k < len(ids) and L[k + off] == ids[k]:
            k += 1
        same.append(k)
        st = rows[i]["tok"][:256, 1].astype(float); le = e[off:off + 256]
        m = min(len(st), len(le))
        if m < 20:
            continue
        top = lambda x: np.sort(x)[-max(1, len(x) // 10):].mean()
        a_m.append(st[:m].mean()); b_m.append(le[:m].mean()); a_t.append(top(st[:m])); b_t.append(top(le[:m])); Y.append(y[i]); Pt.append(part[i])
        al = min(k, m)
        if al >= 20:
            tok_corr.append(np.corrcoef(st[:al], le[:al])[0, 1]); n_al.append(al)
    same, Y, Pt = np.array(same), np.array(Y), np.array(Pt)
    out(f"{len(same)} câu. Đoạn đầu trùng từng token giữa llama.cpp greedy và HF greedy: trung vị {np.median(same):.0f}, phân vị 25 {np.percentile(same, 25):.0f}, tỉ lệ trùng hết 256: {(same >= 250).mean():.2f}.")
    out(f"Trên đoạn trùng ({len(tok_corr)} câu, ≥ 20 token), tương quan Pearson từng token, trung vị {np.median(tok_corr):.3f}, phân vị 10 {np.percentile(tok_corr, 10):.3f}.")
    out(f"Giữa các câu, 256 token đầu: Spearman entropy TB {spearmanr(a_m, b_m)[0]:.3f}, entropy 10% cao {spearmanr(a_t, b_t)[0]:.3f}.")
    for name, s in (("đọc lại, 10% cao", a_t), ("trực tiếp, 10% cao", b_t)):
        s = np.array(s); out(f"AUROC {name}: M {f3(roc_auc_score(Y[Pt == 'M'], s[Pt == 'M']))}, H {f3(roc_auc_score(Y[Pt == 'H'], s[Pt == 'H']))}.")
    out()


def features():
    out("## Từng đặc trưng và các biến thể cuối (cả lời giải)"); out()
    out("Mốc đã biết trên 1.330 câu giữ riêng (bảng đăng ký trước 09/10): Dò-trước 0,703; Dò-sau 0,756; độ dài 0,637; DeepConf nhóm thấp nhất 0,701; 10% thấp nhất 0,681; entropy TB 0,522; NLL TB 0,507."); out()
    out("| Đặc trưng một mình | M | H |"); out("|---|---|---|")
    for j, k in enumerate(NAMES):
        a, b = auc2(F[:, j]); out(f"| {k} | {f3(a)} | {f3(b)} |")
    for k, v in DC.items():
        a, b = auc2(v); out(f"| DeepConf {k} | {f3(a)} | {f3(b)} |")
    out()
    pre = logit(sm(cv(H0[:, 5], .001))); end = cv(He[:, 2], .001); e = logit(sm(end)); out(A.HEAD); out(A.SEP)
    base = stack([e])
    A.row("Dò-sau", "cả lời giải + đọc lại", base)
    nll = F[:, [0, 1, 4, 10]]; mini = F[:, [0, 1, 3, 10]]
    ridge = np.zeros(n)
    for tr, va in KFold(5, shuffle=True, random_state=0).split(H0):
        ridge[va] = make_pipeline(StandardScaler(), Ridge(alpha=3000)).fit(H0[tr, 5], log_len[tr]).predict(H0[va, 5])
    surprise = log_len - ridge
    prof = np.zeros((n, 16))
    for i, r in enumerate(rows):
        e_ = r["tok"][:, 1].astype(float)
        if len(e_):
            prof[i] = [c.mean() if len(c) else 0.0 for c in np.array_split(e_, 16)]
    for name, parts in (("Dò-trước + F đủ 11 số", [pre, F]), ("Dò-trước + độ dài theo môn + F", [pre, rel, F]), ("Dò-trước + 4 số (10% cao)", [pre, mini]), ("Dò-trước + chỉ xác suất token đã sinh (NLL, số token)", [pre, nll]),
                        ("Dò-trước + DeepConf nhóm thấp nhất + số token", [pre, DC["conf_lowest"], log_len]), ("Dò-trước + độ dài lệch so với đoán từ trạng thái + F", [pre, surprise, F]),
                        ("Dò-trước + F + hình dạng entropy 16 đoạn", [pre, F, prof]), ("Không trạng thái ẩn: F", [F]), ("Không trạng thái ẩn: chỉ xác suất token đã sinh", [nll])):
        A.row(name, "cả lời giải", stack(parts), base)
    X = np.column_stack([pre, F]); S = np.full((3, n), np.nan)
    for sd in range(3):
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=sd).split(X, y.astype(int)):
            S[sd, va] = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=.05, random_state=sd).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    A.row("Dò-trước + F, cây tăng cường", "cả lời giải", S, base)
    out()
    out("Thành phần tập học, chấm trên M và H (Dò-trước + F):"); out()
    tags = {"M + H + X": ok_all, "M + H": MH}
    for name, m in tags.items():
        p = logit(sm(cv(H0[:, 5], .001, m))); S = stack([p, F], m); p2 = sm(S)
        out(f"- {name}: M {f3(roc_auc_score(y[(part == 'M') & m], p2[(part == 'M') & m]))}, H {f3(roc_auc_score(y[(part == 'H') & m], p2[(part == 'H') & m]))}.")
    out()


def scores():
    pre = logit(sm(cv(H0[:, 5], .001))); end = stack([logit(sm(cv(He[:, 2], .001)))])
    W = load_window(); w16 = logit(sm(cv(W[2], .001)))
    return {"pre": sm(stack([pre])), "end": sm(end), "c1": sm(stack([pre, F])), "c1rel": sm(stack([pre, rel, F])), "free": sm(stack([F])), "pre1024": sm(stack([pre, F1[:, :2]])), "e1024": sm(stack([pre, F1])), "w1024": sm(stack([pre, F1[:, :2], w16])), "we1024": sm(stack([pre, F1, w16]))}


def power():
    out("## Độ rộng của hiệu AUROC ghép cặp theo cỡ mẫu"); out()
    Sc = scores(); rng = np.random.default_rng(3407)
    out("Giả sử đúng là Δ thật, xác suất khoảng tin cậy 95% nằm trên −δ, tính xấp xỉ chuẩn từ độ lệch chuẩn bootstrap trên dữ liệu phát triển."); out()
    out("| So sánh | Nguồn ước | n | SE hiệu | Qua δ = 0,02, Δ = 0 | δ = 0,03, Δ = 0 | δ = 0,03, Δ = −0,01 | n cần cho 80%, δ = 0,03, Δ = 0 |"); out("|---|---|---|---|---|---|---|---|")
    for an, bn, label in (("c1", "end", "Dò-trước + F − Dò-sau"), ("free", "end", "Không trạng thái ẩn − Dò-sau"), ("w1024", "pre1024", "Cửa sổ 1.024 − mốc cùng chi phí"), ("e1024", "pre1024", "Entropy 1.024 − mốc cùng chi phí")):
        for k, sizes in (("M", (400, 1330)), ("H", (200, 400, 930))):
            ids = np.where(part == k)[0]; a, b = Sc[an], Sc[bn]; d = []
            for _ in range(2000):
                i = rng.choice(ids, len(ids)); d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
            sd0 = np.std(d) * np.sqrt(len(ids))
            for N in sizes:
                se = sd0 / np.sqrt(N); p = lambda delta, true: norm.cdf((true + delta) / se - 1.96)
                need = (sd0 * (1.96 + .84) / .03) ** 2
                out(f"| {label} | {k} | {N} | {se:.4f} | {p(.02, 0):.2f} | {p(.03, 0):.2f} | {p(.03, -.01):.2f} | {need:.0f} |")
    out()


def decision():
    out("## Cấp quyết định: chuyển sang Gemini"); out()
    Sc = scores(); use = ~np.isnan(gem)
    out("Độ chính xác khi chuyển k% rủi ro cao nhất; token là số token suy nghĩ trung bình của Qwen. Chuyển trước khi nghĩ tốn 0, ở 1.024 tốn tối đa 1.024, sau khi nghĩ tốn cả lời giải."); out()
    plans = (("pre", "Dò-trước", lambda: np.zeros(n)), ("pre1024", "Mốc 1.024", lambda: np.minimum(ln, 1024)), ("e1024", "Entropy 1.024", lambda: np.minimum(ln, 1024)), ("w1024", "Cửa sổ 1.024", lambda: np.minimum(ln, 1024)),
             ("we1024", "Entropy + cửa sổ 1.024", lambda: np.minimum(ln, 1024)), ("end", "Dò-sau", lambda: ln), ("c1", "Dò-trước + F", lambda: ln), ("free", "Không trạng thái ẩn", lambda: ln))

    def route(s, k, routed_cost, m):
        ids = np.where(m)[0]; c = int(round(k * len(ids))); o = ids[np.argsort(-s[ids])]; r, keep = o[:c], o[c:]
        return ((1 - gem[r]).sum() + (1 - y[keep]).sum()) / len(ids), (routed_cost[r].sum() + ln[keep].sum()) / len(ids)

    for p in "MH":
        m = (part == p) & use
        out(f"**{'MMMU-Pro' if p == 'M' else 'VMMU H'}**, {m.sum()} câu; chỉ Qwen {1 - y[m].mean():.3f}, chỉ Gemini {1 - gem[m].mean():.3f}, token cả lời giải {ln[m].mean():.0f}."); out()
        out("| Tín hiệu | k = 20% | 30% | 40% |"); out("|---|---|---|---|")
        for key, name, c in plans:
            out(f"| {name} | " + " | ".join("{:.3f} / {:.0f}".format(*route(Sc[key], k, c(), m)) for k in (.2, .3, .4)) + " |")
        out()
        rng = np.random.default_rng(3407); ids = np.where(m)[0]
        for k in (.2, .3):
            d, dw = [], []
            for _ in range(1000):
                i = rng.choice(ids, len(ids)); mm = np.zeros(n, int); np.add.at(mm, i, 1)
                def acc(s):
                    o = i[np.argsort(-s[i])]; c = int(round(k * len(i)))
                    return ((1 - gem[o[:c]]).sum() + (1 - y[o[c:]]).sum()) / len(i)
                d.append(acc(Sc["c1"]) - acc(Sc["end"])); dw.append(acc(Sc["w1024"]) - acc(Sc["e1024"]))
            out(f"- k = {k:.0%}: Dò-trước + F − Dò-sau {np.mean(d):+.3f} [{np.percentile(d, 2.5):+.3f}; {np.percentile(d, 97.5):+.3f}]; cửa sổ − entropy ở 1.024 {np.mean(dw):+.3f} [{np.percentile(dw, 2.5):+.3f}; {np.percentile(dw, 97.5):+.3f}].")
        out()
    a = np.array([auc2(Sc[k]) for k, _, _ in plans]); b = np.array([[route(Sc[k], .3, ln, (part == p) & use)[0] for p in "MH"] for k, _, _ in plans])
    slope = [np.polyfit(a[:, j], b[:, j], 1)[0] for j in range(2)]
    out(f"Độ dốc giữa các tín hiệu: thêm 0,01 AUROC tương ứng {slope[0] * .01:+.4f} (M) và {slope[1] * .01:+.4f} (H) độ chính xác ở k = 30%, cùng cách tính token."); out()
    out("Tầng: tổng 25% lượt gọi chia cho trước khi nghĩ, ở 1.024, sau khi nghĩ. Mỗi tầng chuyển câu rủi ro cao nhất trong các câu còn lại."); out()
    out("| Chia ở 3 mốc | M | H |"); out("|---|---|---|")

    def cascade(a0, a1, a2, s1, m):
        ids = np.where(m)[0]; N = len(ids); routed = np.zeros(n, bool); cost = np.zeros(n)
        o = ids[np.argsort(-Sc["pre"][ids])][:int(round(a0 * N))]; routed[o] = True
        left = ids[~routed[ids]]; o = left[np.argsort(-s1[left])][:int(round(a1 * N))]; routed[o] = True; cost[o] = np.minimum(ln, 1024)[o]
        left = ids[~routed[ids]]; o = left[np.argsort(-Sc["c1"][left])][:int(round(a2 * N))]; routed[o] = True; cost[o] = ln[o]
        keep = ids[~routed[ids]]; cost[keep] = ln[keep]
        return ((1 - gem[ids[routed[ids]]]).sum() + (1 - y[keep]).sum()) / N, cost[ids].mean()

    for sp in ((.25, 0, 0), (0, .25, 0), (0, 0, .25), (.1, .1, .05), (.05, .15, .05), (.1, .15, 0), (0, .15, .1)):
        vals = [cascade(*sp, Sc["e1024"], (part == p) & use) for p in "MH"]
        out(f"| {sp[0]:.0%} + {sp[1]:.0%} + {sp[2]:.0%}, entropy ở 1.024 | " + " | ".join(f"{v[0]:.3f} / {v[1]:.0f}" for v in vals) + " |")
    out()


def transfer_power():
    out("## Học chéo và quyết định: công suất"); out()
    rng = np.random.default_rng(3407)

    def fit_score(tr, te, feats, probes):
        Ztr, Zte = [feats[tr]], [feats[te]]
        for X, C in probes:
            oof = logit(sm(cv(X, C, tr))); m = A.lr(C).fit(X[tr], y[tr])
            Ztr.append(oof[tr]); Zte.append(logit(m.predict_proba(X[te])[:, 1]))
        Ztr, Zte = np.column_stack(Ztr), np.column_stack(Zte)
        return A.lr(1.0).fit(Ztr, y[tr]).predict_proba(Zte)[:, 1]

    none = np.zeros((n, 0)); pre_p, end_p = (H0[:, 5], .001), (He[:, 2], .001)
    out("| Học → chấm | Dò-trước | Dò-sau | Dò-trước + F | Chỉ F | Hiệu Dò-trước + F − Dò-sau | SE ở n đích | Khả năng KTC > 0 nếu Δ thật = hiệu × 0,5 |"); out("|---|---|---|---|---|---|---|---|")
    for name, tr, k, N in (("MMMU-Pro → H", part == "M", "H", 200), ("H → MMMU-Pro", part == "H", "M", 1330), ("H + X → MMMU-Pro", part != "M", "M", 1330), ("M + X → H (đối chiếu)", part != "H", "H", 200)):
        te = part == k; yt = y[te]
        a, b, c, d = fit_score(tr, te, none, [pre_p]), fit_score(tr, te, none, [end_p]), fit_score(tr, te, F, [pre_p]), fit_score(tr, te, F, [])
        ds = []; m = len(yt)
        for _ in range(2000):
            i = rng.integers(0, m, m); ds.append(roc_auc_score(yt[i], c[i]) - roc_auc_score(yt[i], b[i]))
        se = np.std(ds) * np.sqrt(m / N); diff = roc_auc_score(yt, c) - roc_auc_score(yt, b)
        out(f"| {name} | {f3(roc_auc_score(yt, a))} | {f3(roc_auc_score(yt, b))} | {f3(roc_auc_score(yt, c))} | {f3(roc_auc_score(yt, d))} | {diff:+.3f} | {se:.4f} (n = {N}) | {norm.cdf(diff * .5 / se - 1.96):.2f} |")
    out()
    Sc = scores(); use = ~np.isnan(gem)
    out("Chuyển 25% ở 1.024 (Dò-trước + entropy) so với chuyển 25% trước khi nghĩ (Dò-trước):"); out()
    out("| Tập | Hiệu độ chính xác [KTC] | Hiệu token | SE ở n đích | Khả năng KTC > 0 nếu Δ thật = 0,005 / 0,010 / 0,015 |"); out("|---|---|---|---|---|")

    def acc(s, ids, cost):
        o = ids[np.argsort(-s[ids])]; c = int(round(.25 * len(ids)))
        return ((1 - gem[o[:c]]).sum() + (1 - y[o[c:]]).sum()) / len(ids), (cost[o[:c]].sum() + ln[o[c:]].sum()) / len(ids)

    for k, N in (("M", 1330), ("H", 200)):
        ids = np.where((part == k) & use)[0]; c1024 = np.minimum(ln, 1024); z = np.zeros(n); D, T = [], []
        for _ in range(2000):
            i = rng.choice(ids, len(ids)); a0, t0 = acc(Sc["e1024"], i, c1024); b0, t1 = acc(Sc["pre"], i, z); D.append(a0 - b0); T.append(t0 - t1)
        se = np.std(D) * np.sqrt(len(ids) / N); pw = [norm.cdf(v / se - 1.96) for v in (.005, .01, .015)]
        out(f"| {k} | {np.mean(D):+.3f} [{np.percentile(D, 2.5):+.3f}; {np.percentile(D, 97.5):+.3f}] | {np.mean(T):+.0f} | {se:.4f} (n = {N}) | {pw[0]:.2f} / {pw[1]:.2f} / {pw[2]:.2f} |")
    out()


def optimism(reps=12):
    out("## Lạc quan do chọn cấu hình: chia đôi lặp lại"); out()
    W = load_window()
    full = {"pre+count": lambda: [F[:, :2]], "pre+F": lambda: [F], "pre+rel": lambda: [rel[:, None]], "pre+F+rel": lambda: [F, rel[:, None]], "pre+mini": lambda: [F[:, [0, 1, 3, 10]]], "pre+nll": lambda: [F[:, [0, 1, 4, 10]]], "pre+DC": lambda: [np.column_stack([DC["conf_lowest"], log_len])]}
    early = {"pre+e1024": (F1, None), "pre+w16": (F1[:, :2], 2), "pre+w28": (F1[:, :2], 5), "pre+e+w16": (F1, 2), "pre+e+w28": (F1, 5)}
    gaps = {"cả lời giải": [], "1.024": []}; heldB = {"cả lời giải": [], "1.024": [], "end": [], "pre": []}
    for rep in range(reps):
        idx = np.arange(n); rng = np.random.default_rng(rep); inA = np.zeros(n, bool)
        for p in "MHX":
            for c in (0, 1):
                g = idx[(part == p) & (y == c)]; rng.shuffle(g); inA[g[:len(g) // 2]] = True
        B = ~inA

        def probe(X):
            oof = logit(sm(cv(X, .001, inA, seeds=1))); m = A.lr(.001).fit(X[inA], y[inA]); oof[B] = logit(m.predict_proba(X[B])[:, 1])
            return oof

        def score(parts):
            Z = np.column_stack(parts); oof = sm(cv(Z, 1.0, inA, seeds=1)); m = A.lr(1.0).fit(Z[inA], y[inA]); te = np.full(n, np.nan); te[B] = m.predict_proba(Z[B])[:, 1]
            f = lambda s, M: np.mean([roc_auc_score(y[M & (part == p)], s[M & (part == p)]) for p in "MH"])
            return f(oof, inA), f(te, B)

        pp, pe, pw = probe(H0[:, 5]), probe(He[:, 2]), {li: probe(W[li]) for li in (2, 5)}
        res = {k: score([pp] + v()) for k, v in full.items()}; res_e = {k: score([pp, a] + ([pw[li]] if li is not None else [])) for k, (a, li) in early.items()}
        for name, r in (("cả lời giải", res), ("1.024", res_e)):
            best = max(r, key=lambda k: r[k][0]); gaps[name].append(r[best][0] - r[best][1]); heldB[name].append(r[best][1])
        heldB["end"].append(score([pe])[1]); heldB["pre"].append(score([pp])[1])
        print("rep", rep, {k: round(float(np.mean(v)), 3) for k, v in heldB.items()}, flush=True)
    out(f"{reps} lần chia đôi; mỗi lần chọn cấu hình tốt nhất trên nửa học, chấm trên nửa kia, trung bình M và H.")
    for k in ("cả lời giải", "1.024"):
        out(f"- {k}: mất đi do chọn {np.mean(gaps[k]):+.3f} (độ lệch chuẩn {np.std(gaps[k]):.3f}); nửa kia đạt {np.mean(heldB[k]):.3f}.")
    out(f"- Đối chứng trên nửa kia: Dò-sau {np.mean(heldB['end']):.3f}, Dò-trước {np.mean(heldB['pre']):.3f}.")
    out(f"- Hiệu trên nửa kia, cấu hình chọn được − Dò-sau: {np.mean(np.array(heldB['cả lời giải']) - np.array(heldB['end'])):+.3f}; ở 1.024: {np.mean(np.array(heldB['1.024']) - np.array(heldB['end'])):+.3f}.")
    out()


if __name__ == "__main__":
    A.L.clear()
    out("# Kiểm tra trước khi khóa kế hoạch 01/11 (thăm dò, chỉ dữ liệu phát triển)"); out()
    fn = {"validity": validity, "features": features, "power": power, "decision": decision, "optimism": optimism, "transfer_power": transfer_power}
    for k in sys.argv[1:]:
        fn[k]()
    name = "prereg_checks_31_10" + {("optimism",): "_optimism", ("transfer_power",): "_transfer"}.get(tuple(sys.argv[1:]), "") + ".md"
    (paths.TABLES_DIR / "viega" / name).write_text("\n".join(A.L) + "\n", encoding="utf-8")
