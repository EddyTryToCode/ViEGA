"""New reliability signals that need no GPU, on development data only (MMMU-Pro pilot 400 + VMMU H 210 + X 550). Exploratory, 31/10/2026.
Every signal faces the same three checks of docs/plan_31_10.md: gain over the best signal at the same cost, holds within a subject,
specific to Qwen (predicts Qwen's error better than Gemini's).
  Published ideas : entropy at transition words and by stage (LEAD, V-STAR, RTWI, DeepConf).
  Our own ideas   : how far the thinking length departs from what the page predicts; shape of the letter distribution beyond the top answer;
                    when the forced answer settles; the vector travelled during thinking (end - pre); free stack of Dò-trước and length.
  python scripts/explore_new_signals_31_10.py  -> results/thesis/tables/viega/new_signals_31_10.md
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import analyze_probe as ap  # noqa: E402
import analyze_vmmu_pre as vp  # noqa: E402
from src.thesis import data, paths  # noqa: E402

LET = "ABCDEFGHIJ"
PIVOT = re.compile(r"^\s*(wait|but|however|hmm|actually|alternatively|because|although|maybe|perhaps|khoan|nhưng|tuy|vì|có lẽ)\b", re.I)
NS = (256, 512, 1024)
B = 1000
L = ["# Tín hiệu mới không cần GPU (thăm dò 31/10/2026, chỉ dữ liệu phát triển)", ""]


def out(s=""):
    L.append(s)
    print(s, flush=True)


def f3(x):
    return f"{x:.3f}".replace(".", ",")


def wr(pr, s):
    return float(not data.as_bool(pr[s]["is_correct"]))


def entropy_features(tok_row, is_pivot, n_done, N):
    """Prefix of at most N reasoning tokens. tok_row columns: logprob, entropy, top-k means."""
    m = min(len(tok_row), N)
    e = tok_row[:m, 1].astype(np.float64); lp = tok_row[:m, 0].astype(np.float64); piv = is_pivot[:m]
    if m == 0:
        return [0.0] * 11
    k = max(1, m // 10)
    third = max(1, m // 3)
    half = max(1, m // 2)
    top = lambda x: float(np.sort(x)[-max(1, len(x) // 10):].mean()) if len(x) else 0.0
    return [float(n_done <= N), np.log1p(min(n_done, N)), float(e.mean()), float(np.sort(e)[-k:].mean()), float(-lp.mean()),
            float(e[piv].mean()) if piv.any() else float(e.mean()), float(piv.mean() * 100), float((e > 1).mean()),
            float(e[-third:].mean() - e[:third].mean()), max(top(e[:half]) - top(e[half:]), 0.0), float(np.sort(-lp)[-k:].mean())]


def load():
    pilot = ap.ids_file("mmmu_pilot_ids.txt")
    held = set(ap.ids_file("mmmu_heldout_ids.txt")); T = {r["sample_id"] for r in data.read_set("T")}
    gm, gv = ap.preds("E4/gemini_flash/C0"), vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")
    tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking", local_files_only=True)
    rows, skew = [], []
    for dom, run, ids in (("M", "E4/thinking/C0", pilot), ("V", "E1/thinking/C0", [r["sample_id"] for r in data.read_set("H")]),
                          ("V", "E5/thinking/C0", [r["sample_id"] for r in data.read_set("X")])):
        pr = ap.preds(run); tag = run.replace("/", "__")
        for s in ids:
            f = ap.PD / "states" / tag / f"{s}.npz"
            if not f.exists() or s not in pr:
                continue
            assert s not in held and s not in T
            z = np.load(f); r = pr[s]
            tok = z["tok"].astype(np.float32); letters = json.loads(str(z["letters"]))
            ids_ = tk(r.get("reasoning_content") or "", add_special_tokens=False)["input_ids"]
            skew.append(len(ids_) - len(tok))
            piece = [tk.decode([t]) for t in ids_[:len(tok)]]
            is_p = np.array([bool(PIVOT.match(p)) for p in piece] + [False] * (len(tok) - len(piece)), bool)
            ck = ap.PD / "states_ckpt" / tag / f"{s}.npz"
            ckl = None
            if ck.exists():
                zc = np.load(ck); ckl = (json.loads(str(zc["meta"]))["ckpts"], json.loads(str(zc["letters"])))
            g = (gm if dom == "M" else gv).get(s)
            rows.append(dict(dom=dom, sid=s, H0=z["H"][0].astype(np.float32), He=z["H"][4].astype(np.float32), y=wr(pr, s), subj=f"{dom}_{r.get('subject')}",
                             toks=float(r.get("completion_tokens") or 0), tok=tok, piv=is_p, letters=letters, ckl=ckl,
                             ans=(r.get("parsed_answer") or "").strip().upper(), gem=(float(not data.as_bool(g["is_correct"])) if g else np.nan)))
    skew = np.array(skew)
    print(f"tokenizer vs stored tok rows: mean diff {skew.mean():.2f}, |diff| <= 3 in {(np.abs(skew) <= 3).mean():.3f}", flush=True)
    return rows


def main():
    rows = load()
    dom = np.array([r["dom"] for r in rows]); y = np.array([r["y"] for r in rows]); subj = np.array([r["subj"] for r in rows]); gem = np.array([r["gem"] for r in rows])
    Ms, Vs = dom == "M", dom == "V"
    n = len(y)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(n), y.astype(int)))

    def oof(X, C=1.0):
        p = np.zeros(n)
        for tr, va in folds:
            p[va] = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        return p

    def logit(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))

    def within(s, mask):
        v, w = [], []
        for k in set(subj[mask]):
            m = (subj == k) & mask
            if m.sum() >= 15 and 0 < y[m].sum() < m.sum():
                v.append(roc_auc_score(y[m], s[m])); w.append(m.sum())
        return float(np.average(v, weights=w))

    def gemini(s, mask):
        m = mask & ~np.isnan(gem)
        return roc_auc_score(gem[m], s[m])

    def boot(a, b, mask, seed=3407):
        rng = np.random.default_rng(seed); ids = np.where(mask)[0]; d = []
        for _ in range(B):
            i = rng.choice(ids, len(ids))
            if 0 < y[i].sum() < len(i):
                d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
        return np.percentile(d, [2.5, 97.5])

    head = "| Tín hiệu | Chi phí | MMMU-Pro | VMMU | Trong cùng môn | Đoán Gemini sai | Qwen − Gemini | Hiệu với mốc so, MMMU-Pro [KTC 95%] | Hiệu với mốc so, VMMU [KTC 95%] |"
    sep = "|---|---|---|---|---|---|---|---|---|"

    def row(name, cost, s, base=None):
        am, av = roc_auc_score(y[Ms], s[Ms]), roc_auc_score(y[Vs], s[Vs])
        gm, gv = gemini(s, Ms), gemini(s, Vs)
        d1 = d2 = "—"
        if base is not None:
            c = boot(s, base, Ms); e = boot(s, base, Vs)
            d1 = f"{am - roc_auc_score(y[Ms], base[Ms]):+.3f} [{c[0]:+.3f}; {c[1]:+.3f}]"
            d2 = f"{av - roc_auc_score(y[Vs], base[Vs]):+.3f} [{e[0]:+.3f}; {e[1]:+.3f}]"
        out(f"| {name} | {cost} | {f3(am)} | {f3(av)} | {f3(within(s, Ms))} / {f3(within(s, Vs))} | {f3(gm)} / {f3(gv)} | {am - gm:+.3f} / {av - gv:+.3f} | {d1} | {d2} |")

    H0 = np.stack([r["H0"] for r in rows]); He = np.stack([r["He"] for r in rows]); toks = np.array([r["toks"] for r in rows])
    pre = oof(H0[:, 5], .001); end = oof(He[:, 2], .001); lg = np.log1p(toks)
    stack = lambda *zs: oof(np.column_stack(zs))

    out(f"{n} câu. Số trong bảng là AUROC đoán Qwen sai, ngoài phần gấp; các ô hai số là MMMU-Pro / VMMU. KTC bootstrap 1.000 lần theo câu.")
    out()
    out("## Mốc so"); out(); out(head); out(sep)
    row("Dò-trước", "1 lượt đọc đề", pre); row("Dò-sau", "cả lời giải + 1 lượt đọc lại", end); row("Độ dài suy nghĩ", "cả lời giải", lg)
    pa = np.array([1 - max((r["letters"].get(c, 0.0) for c in LET), default=0) for r in rows]); row("1 − Độ tự tin", "cả lời giải + 1 lượt đọc lại", pa)
    out()

    out("## Ý của người đi trước: entropy theo giai đoạn và tại từ chuyển ý (LEAD, V-STAR, RTWI)")
    out()
    out("Mốc so: Dò-trước cộng biết câu đã xong chưa và số token đã dùng ở mốc N.")
    out()
    out(head); out(sep)
    for N in NS:
        Fx = np.array([entropy_features(r["tok"], r["piv"], len(r["tok"]), N) for r in rows], float)
        base = stack(logit(pre), Fx[:, 0], Fx[:, 1])
        row(f"Mốc so ở {N} token", f"{N} token", base)
        row(f"Thêm entropy, {N} token", f"{N} token", oof(np.column_stack([logit(pre), Fx])), base)
    Fx = np.array([entropy_features(r["tok"], r["piv"], len(r["tok"]), 10 ** 6) for r in rows], float)
    row("Entropy cả lời giải + Dò-sau", "cả lời giải + 1 lượt", oof(np.column_stack([logit(end), Fx])), end)
    out()

    out("## Ý mới của mình")
    out()
    out("### Độ lệch độ dài: lời giải dài hơn hẳn mức trang đề dự đoán")
    out()
    pl = np.zeros(n)
    for tr, va in KFold(5, shuffle=True, random_state=0).split(H0):
        pl[va] = make_pipeline(StandardScaler(), Ridge(alpha=3000.0)).fit(H0[tr, 5], lg[tr]).predict(H0[va, 5])
    res = lg - pl
    out(head); out(sep)
    row("Độ lệch độ dài (một mình)", "cả lời giải + 1 lượt đọc đề", res)
    both = stack(logit(pre), lg)
    row("Dò-trước + độ dài", "cả lời giải + 1 lượt đọc đề, không đọc lại", both, end)
    row("Dò-trước + độ dài + độ lệch", "như trên", stack(logit(pre), lg, res), end)
    out()
    out("Hiệu ở hai dòng cuối so với **Dò-sau**: nếu ngang nhau thì không cần lượt đọc lại lời giải.")
    out()

    out("### Hình dạng phân phối đáp án sau khi nghĩ, ngoài đáp án cao nhất")
    out()

    def shape(r):
        p = np.array([max(r["letters"].get(c, 0.0), 1e-12) for c in LET], float)
        o = np.sort(p)[::-1]; rest = o[1:] / o[1:].sum()
        return [np.log(o[0]), np.log(o[0]) - np.log(o[1]), np.log(o[1]), -(rest * np.log(rest)).sum(), np.log(o[1]) - np.log(o[2])]

    Sh = np.array([shape(r) for r in rows])
    out(head); out(sep)
    s_shape = oof(Sh)
    row("Biên log và phần còn lại", "cả lời giải + 1 lượt", s_shape, pa)
    row("Dò-sau + phần còn lại", "cả lời giải + 1 lượt", stack(logit(end), Sh), end)
    out()

    out("### Đáp án ổn định khi nào: ép trả lời ở các mốc 0, 256, 512, 1.024, 2.048 token (đã lưu)")
    out()

    def commit(r):
        if not r["ckl"]:
            return [0.0] * 7
        ck, lst = r["ckl"]
        tops, ents, pf = [], [], []
        for d in lst:
            p = np.array([max(d.get(c, 0.0), 1e-9) for c in LET]); p = p / p.sum()
            tops.append(int(p.argmax())); ents.append(float(-(p * np.log(p)).sum()))
            pf.append(float(p[LET.index(r["ans"])]) if len(r["ans"]) == 1 and r["ans"] in LET else 0.0)
        sw = sum(a != b for a, b in zip(tops, tops[1:]))
        ag = float(np.mean([LET[t] == r["ans"] for t in tops]))
        return [sw, len(set(tops)), ag, ents[-1], ents[0] - ents[-1], pf[-1], pf[-1] - pf[0]]

    Co = np.array([commit(r) for r in rows], float)
    have = np.array([bool(r["ckl"]) for r in rows])
    out(f"Có dữ liệu mốc cho {have.sum()}/{n} câu; câu không có giữ số 0.")
    out()
    out(head); out(sep)
    row("Quỹ đạo đáp án ép (cần đáp án cuối)", "cả lời giải + nhiều lượt", oof(Co), lg)
    row("Dò-sau + quỹ đạo", "cả lời giải + nhiều lượt", stack(logit(end), Co), end)
    out()

    out("### Quãng đường trạng thái đi trong lúc nghĩ (vector sau − trước)")
    out()
    out(head); out(sep)
    row("Vector sau − trước, lớp 16", "cả lời giải + 1 lượt", oof(He[:, 2] - H0[:, 2], .001), end)
    row("Vector sau − trước, lớp 28", "cả lời giải + 1 lượt", oof(He[:, 5] - H0[:, 5], .001), end)
    nrm = np.column_stack([np.linalg.norm(He[:, i] - H0[:, i], axis=1) for i in range(8)])
    cs = np.column_stack([(He[:, i] * H0[:, i]).sum(1) / (np.linalg.norm(He[:, i], axis=1) * np.linalg.norm(H0[:, i], axis=1) + 1e-9) for i in range(8)])
    row("Độ dài và góc của quãng đường (16 số)", "cả lời giải + 1 lượt", oof(np.column_stack([nrm, cs])), lg)
    out()

    (paths.TABLES_DIR / "viega" / "new_signals_31_10.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
