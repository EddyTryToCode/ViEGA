"""Follow-up checks on the GPU tests of docs/plan_31_10.md, development data only (31/10/2026). Written after seeing plan_31_10_prefix.md and plan_31_10_read.md, so every number here is post hoc.
  1. Does the read-then-check signal measure misreading at all? Clean copy against the human transcript of the question.
  2. Are the page-only controls sensitive to the regularisation strength?
  3. Window before N + entropy, against entropy alone. Token cost.
  4. Can anything lift the full-trace signal?
  5. The candidates against Dò-sau, and learned on one language then scored on the other.
python scripts/explore_followup_31_10.py  -> results/thesis/tables/viega/followup_31_10.md
"""
from __future__ import annotations

import difflib
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import analyze_gpu_tests_31_10 as A  # noqa: E402
from src.thesis import data, paths  # noqa: E402

warnings.filterwarnings("ignore", message="Mean of empty slice")
rows, n, y, part, subj, H0, He, idx, E, out, f3, cv, stack, logit, row = A.rows, A.n, A.y, A.part, A.subj, A.H0, A.He, A.idx, A.E, A.out, A.f3, A.cv, A.stack, A.logit, A.row
PD = A.PD
FEAT = {N: np.array([E.entropy_features(r["tok"], r["piv"], len(r["tok"]), N) for r in rows], float) for N in (1024, 2048, 10 ** 6)}
ln = np.array([len(r["tok"]) for r in rows], float)


def tag(r):
    return "E4__thinking__C0" if r["dom"] == "M" else ("E1__thinking__C0" if r["sid"] in A.sH else "E5__thinking__C0")


def gold_read():
    out("## 1. Bản chép sạch so với bản chép tay của người"); out()
    hv = data.load_human_variants(with_images=False)
    S, D, Y, K = [], [], [], []
    nums = lambda t: set(re.findall(r"\d+(?:[.,]\d+)?", t))
    for f in (PD / "readcheck").glob("*.json"):
        d = json.load(open(f))
        if d["sid"] not in hv or d["sid"] not in idx:
            continue
        i = idx[d["sid"]]; a, g = d["read"][0]["text"], hv[d["sid"]].question_text
        S.append(1 - difflib.SequenceMatcher(None, a, g, autojunk=False).ratio())
        na, ng = nums(a), nums(g)
        D.append(1 - len(na & ng) / max(1, len(na | ng))); Y.append(y[i]); K.append(part[i])
    S, D, Y, K = map(np.array, (S, D, Y, K))
    out(f"Có bản chép tay: {len(S)} câu (H {(K == 'H').sum()}, X {(K == 'X').sum()}), sai {int(Y.sum())}. Độ lệch ký tự trung vị {np.median(S):.3f}, phân vị 90 {np.percentile(S, 90):.3f}.")
    out(f"AUROC đoán sai bằng độ lệch ký tự {f3(roc_auc_score(Y, S))}, độ lệch con số {f3(roc_auc_score(Y, D))}. Mốc dùng đáp án của người, không triển khai được."); out()


def controls(arr, ok):
    out("## 2. Đối chứng chỉ nhìn trang đề theo C"); out(); out("| Tín hiệu | C = 0,0001 | 0,001 | 0,01 | 0,1 |"); out("|---|---|---|---|---|")
    sets = {"Qwen trước bộ gộp": ("V0", None), "Qwen sau bộ gộp": ("V1", None)}
    for name, (k, _) in sets.items():
        X = np.stack([arr[i][k] if i in arr else np.zeros_like(next(iter(arr.values()))[k]) for i in range(n)])
        cells = []
        for C in (1e-4, 1e-3, 1e-2, 1e-1):
            S = cv(X, C, ok); cells.append(" / ".join(f3(A.mean_auc(S, (part == p) & ok)) for p in "MH"))
        out(f"| {name} | " + " | ".join(cells) + " |")
    for name in ("siglip", "clip"):
        z = np.load(PD / f"page_{name}.npz"); X = np.zeros((n, z["emb"].shape[1]), np.float32); m = np.zeros(n, bool)
        for s, e in zip(z["ids"], z["emb"]):
            if str(s) in idx:
                X[idx[str(s)]] = e; m[idx[str(s)]] = True
        cells = []
        for C in (1e-4, 1e-3, 1e-2, 1e-1):
            S = cv(X, C, m); cells.append(" / ".join(f3(A.mean_auc(S, (part == p) & m)) for p in "MH"))
        out(f"| {name} | " + " | ".join(cells) + " |")
    out()


def windows(arr, ok, prem):
    out("## 3. Trạng thái cửa sổ ngay trước N, ghép với entropy"); out(); out(A.HEAD); out(A.SEP)
    for N in (1024, 2048):
        j = A.NS.index(N); base = stack([prem, FEAT[N][:, :2]], ok); ent = stack([prem, FEAT[N]], ok)
        row(f"Mốc so ở {N}", f"{N} token", base); row(f"Mốc so + entropy, {N}", f"{N} token", ent, base)
        for li, l in ((2, 16), (5, 28)):
            X = np.stack([arr[i]["P"][j, 1, li] if i in arr else np.zeros(4096, np.float32) for i in range(n)]); sw = logit(np.nanmean(cv(X, .001, ok), 0))
            row(f"Mốc so + cửa sổ, lớp {l}, {N}", f"{N} token + 1 lượt", stack([prem, FEAT[N][:, :2], sw], ok), base)
            row(f"Mốc so + entropy + cửa sổ, lớp {l}, {N}", f"{N} token + 1 lượt", stack([prem, FEAT[N], sw], ok), ent)
    out()
    out("| N | Token suy nghĩ trung bình M / H | Cả lời giải M / H | Xong trước N M / H |"); out("|---|---|---|---|")
    for N in (1024, 2048):
        out("| " + " | ".join([str(N), " / ".join(f"{np.minimum(ln[part == p], N).mean():.0f}" for p in "MH"), " / ".join(f"{ln[part == p].mean():.0f}" for p in "MH"), " / ".join(f"{(ln[part == p] < N).mean():.2f}" for p in "MH")]) + " |")
    out()


def full_trace(ok, prem):
    out("## 4. Có gì nâng được tín hiệu cả lời giải không"); out(); out(A.HEAD); out(A.SEP)
    end = cv(He[:, 2], .001, ok); e = logit(np.nanmean(end, 0))
    log_len = np.log(ln + 1); rel = log_len.copy()
    for g in set(subj):
        rel[subj == g] -= log_len[subj == g].mean()
    F = FEAT[10 ** 6]; base = stack([e], ok)
    row("Dò-sau (xếp chồng)", "cả lời giải + 1 lượt", base)
    row("Dò-sau + Dò-trước", "cả lời giải + 2 lượt", stack([e, prem], ok), base)
    row("Dò-sau + độ dài tương đối", "cả lời giải + 1 lượt", stack([e, rel], ok), base)
    row("Dò-sau + entropy", "cả lời giải + 1 lượt", stack([e, F], ok), base)
    row("Dò-sau + Dò-trước + độ dài + entropy", "cả lời giải + 2 lượt", stack([e, prem, rel, F], ok), base)
    row("Không đọc lại: Dò-trước + độ dài + entropy", "cả lời giải + 1 lượt", stack([prem, rel, F], ok), base)
    out()


def fit_on(X, tr, C):
    return A.lr(C).fit(X[tr], y[tr])


def transfer(extra, probes, tr, te):
    """Probes are out-of-fold inside the training set, then a stack is fitted on them; the test set never touches either."""
    Ztr, Zte = [extra[tr]], [extra[te]]
    for X, C in probes:
        Ztr.append(logit(np.nanmean(cv(X, C, tr), 0))[tr]); Zte.append(logit(fit_on(X, tr, C).predict_proba(X[te])[:, 1]))
    m = A.lr(1.0).fit(np.column_stack(Ztr), y[tr])
    return roc_auc_score(y[te], m.predict_proba(np.column_stack(Zte))[:, 1])


def candidates(arr, ok, prem):
    out("## 5. Các ứng viên so với Dò-sau, và học chéo ngôn ngữ"); out(); out(A.HEAD); out(A.SEP)
    end = cv(He[:, 2], .001, ok); e = stack([logit(np.nanmean(end, 0))], ok)
    log_len = np.log(ln + 1); rel = log_len.copy()
    for k in "MHX":
        for g in set(subj[part == k]):
            m = (part == k) & (subj == g); rel[m] -= log_len[m].mean()
    F, F1 = FEAT[10 ** 6], FEAT[1024]
    X16 = np.stack([arr[i]["P"][A.NS.index(1024), 1, 2] for i in range(n)]); w16 = logit(np.nanmean(cv(X16, .001, ok), 0))
    row("Dò-sau", "cả lời giải + 1 lượt", e)
    row("Dò-trước + độ dài theo môn + entropy", "cả lời giải", stack([prem, rel, F], ok), e)
    row("Dò-trước + entropy, không cần biết môn", "cả lời giải", stack([prem, F], ok), e)
    row("Chỉ độ dài theo môn + entropy, không trạng thái ẩn", "cả lời giải", stack([rel, F], ok), e)
    row("Chỉ entropy và số token, không trạng thái ẩn", "cả lời giải", stack([F], ok), e)
    row("1.024 token: Dò-trước + cửa sổ lớp 16", "≈ 860 token", stack([prem, F1[:, :2], w16], ok), e)
    row("1.024 token: Dò-trước + entropy + cửa sổ lớp 16", "≈ 860 token", stack([prem, F1, w16], ok), e)
    out(); out("Độ dài có phải toàn bộ câu chuyện không: chỉ số token, và chấm riêng các lời giải không chạm trần."); out()
    cap = ln >= 0.98 * ln.max(); only_len = stack([log_len], ok); only_rel = stack([rel], ok)
    S = {"Chỉ số token": only_len, "Chỉ độ dài theo môn": only_rel, "Dò-trước": stack([prem], ok), "Dò-sau": e, "Chỉ entropy và số token": stack([F], ok), "Dò-trước + entropy": stack([prem, F], ok), "Dò-trước + độ dài theo môn + entropy": stack([prem, rel, F], ok)}
    out(f"Trần {ln.max():.0f} token. Chạm trần M {cap[part == 'M'].mean():.2f}, H {cap[part == 'H'].mean():.2f}; P(sai | chạm trần) M {y[cap & (part == 'M')].mean():.2f}, H {y[cap & (part == 'H')].mean():.2f}; P(sai | không chạm) M {y[~cap & (part == 'M')].mean():.2f}, H {y[~cap & (part == 'H')].mean():.2f}."); out()
    out("| Tín hiệu | M | H | M, không chạm trần | H, không chạm trần |"); out("|---|---|---|---|---|")
    for k, v in S.items():
        out(f"| {k} | {f3(A.mean_auc(v, part == 'M'))} | {f3(A.mean_auc(v, part == 'H'))} | {f3(A.mean_auc(v, (part == 'M') & ~cap))} | {f3(A.mean_auc(v, (part == 'H') & ~cap))} |")
    out(); out("| Học → chấm | Dò-trước | Dò-sau | Dò-trước + độ dài theo môn + entropy | Dò-trước + entropy | Chỉ độ dài + entropy | 1.024: Dò-trước + cửa sổ |"); out("|---|---|---|---|---|---|---|")
    pre, none = (H0[:, 5], .001), np.zeros((n, 0))
    for a, b in ("MH", "HM"):
        tr, te = part == a, part == b
        cells = [transfer(none, [pre], tr, te), transfer(none, [(He[:, 2], .001)], tr, te), transfer(np.column_stack([rel, F]), [pre], tr, te), transfer(F, [pre], tr, te),
                 transfer(np.column_stack([rel, F]), [], tr, te), transfer(F1[:, :2], [pre, (X16, .001)], tr, te)]
        out(f"| {a} → {b} | " + " | ".join(f3(c) for c in cells) + " |")
    out()


def main():
    out("# Kiểm tra thêm sau các phép thử GPU (31/10, thăm dò, hậu nghiệm, dữ liệu phát triển)"); out()
    arr, ok = {}, np.zeros(n, bool)
    for r in rows:
        z = np.load(PD / "states_prefix" / tag(r) / f"{r['sid']}.npz"); i = idx[r["sid"]]; ok[i] = True
        arr[i] = {k: z[k].astype(np.float32) for k in ("P", "V0", "V1")}
    prem = logit(np.nanmean(cv(H0[:, 5], .001, ok), 0))
    gold_read(); controls(arr, ok); windows(arr, ok, prem); full_trace(ok, prem); candidates(arr, ok, prem)
    (paths.TABLES_DIR / "viega" / "followup_31_10.md").write_text("\n".join(A.L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
