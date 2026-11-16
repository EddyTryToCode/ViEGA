"""EXPLORATORY (08/11/2026). Needs Gemini answers on the 500 old EXAMS-V items (run E19, scripts/run_gemini_exams_old_08_11.py).
 A. Answer keys of the old 500 EXAMS-V items: Qwen = Gemini != key, as on the reserve.
 B. The EXAMS-V conclusions of the 02/11 test, re-read with cleaner labels from the saved scores (no refit): tools, hypothesis 1, guarantee.
 C. Agent idea: learn the probes and the head on cleaned labels (suspect keys counted as Qwen right, or dropped). Evaluated on the reserve.
 D. Agent idea: recalibrate the head with Gemini on the audit labels of a new exam source (25 / 50 / 100 labels), then route by uncertainty.
Flag of a suspect key: Qwen and Gemini give the same answer, of the same shape as the key, and it differs from the key.
Rows other than EXAMS-V: some ids exist in several runs, so the cached Qwen answer may come from another run; there the flag uses the row's own
Gemini feature (gem == 0 and y == 1), which was computed from the same run as the label, and the answer-shape check is skipped.
python scripts/explore_clean_08_11.py <cache.pkl> -> results/thesis/tables/viega/explore_clean_08_11.md
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression as LR

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_reserve_08_11 as E  # noqa: E402

S, A, logit, bench = E.S, E.A, E.logit, E.bench; ce = E.ce
THR = {.1: .200, .15: .289, .2: .402, .3: .645}  # guarantee thresholds on the agent probability, locked on 02/11 (benchmark_test_02_11.md)


def flags(sid, y, Q, G):
    """suspect key, Gemini answered, Qwen answer of the wrong shape"""
    nz, fm = E.nz, E.form; s_, hg, bad = [], [], []
    for s, yy in zip(sid, y):
        q, g, k = nz(Q[s]), nz(G.get(s)), nz({"parsed_answer": Q[s]["ground_truth"]}); b = fm(q) != fm(k); bad.append(b); hg.append(bool(g))
        s_.append(bool(g) and not b and yy == 1 and q == g)
    return np.array(s_), np.array(hg), np.array(bad)


def versions(y, fl, bad):
    return [("Như đã chấm", np.ones(len(y), bool), y), ("Sửa đáp án nghi sai (tính là Qwen đúng)", ~bad, np.where(fl, 0., y)), ("Bỏ câu nghi ngờ", ~bad & ~fl, y)]


def main():
    dev, mmr, te, Ev, Q, G = E.load(); G19 = E.jl(R / "results/thesis/runs/E19/gemini_flash/C0/predictions.jsonl"); G = dict(G); G.update({s: {"parsed_answer": r.get("parsed_answer")} for s, r in G19.items()})
    meta = {m["id"]: m for m in json.load(open(R / "results/thesis/viega/cache_02_11/exams_v_meta.json"))}; o = ["# KHÁM PHÁ 08/11: nhãn sạch hơn cho EXAMS-V cũ, đọc lại kết quả 02/11, và hai ý cải tiến tác tử", ""]
    # ---------------- A
    en = te["src"] == "test_en"; sid_en = list(te["sid"][en]); y_en = te["y"][en]; fl_en, hg_en, bad_en = flags(sid_en, y_en, Q, G)
    gw_en = np.array([float(S.P.wr(G19[s])) if s in G19 else np.nan for s in sid_en])
    o += ["## A. Đáp án chuẩn của 500 câu EXAMS-V cũ (Gemini gọi ngày 08/11, cùng mô hình và tham số với câu dự trữ)", "",
          f"Có câu trả lời Gemini: {hg_en.sum()} / {len(sid_en)}. Qwen bị tính sai {int(y_en.sum())} câu; Gemini bị tính sai {np.nansum(gw_en):.0f} câu ({np.nanmean(gw_en):.1%}). "
          f"Qwen = Gemini ≠ đáp án chuẩn: {fl_en.sum()} câu ({fl_en.sum() / y_en.sum():.0%} số câu Qwen bị tính sai); Qwen viết sai dạng đáp án: {bad_en.sum()} câu.", "",
          "| Môn | Câu | Qwen bị tính sai | Qwen = Gemini ≠ đáp án chuẩn |", "|---|---|---|---|"]
    by = collections.defaultdict(list)
    for i, s in enumerate(sid_en):
        by[meta[s]["subject"]].append(i)
    for k in sorted(by):
        ii = np.array(by[k]); o.append(f"| {k} | {len(ii)} | {int(y_en[ii].sum())} | {int(fl_en[ii].sum())} |")
    # ---------------- B: 02/11 test, saved scores
    z = np.load(R / "results/thesis/viega/cache_02_11/scores_Test.npz"); sid_t = np.r_[te["sid"], mmr["sid"]]; part = np.r_[te["src"], mmr["src"]]; yT = z["y"]
    assert len(sid_t) == len(yT) and np.array_equal(yT, np.r_[te["y"], mmr["y"]]), "row order of scores_Test does not match"
    flT, _, badT = flags(list(sid_t), yT, Q, G); own = part != "test_en"; gT = np.r_[te["gem"], mmr["gem"]]; flT[own] = (gT[own] == 0) & (yT[own] == 1); badT[own] = False; grp = np.r_[te["group"], mmr["group"]]; gid = np.unique(grp, return_inverse=True)[1]
    tools = {"Số token": z["token"], "Entropy kiểu DeepConf": z["entropy"], "Dò-trước": z["pre"], "Chữ của lời giải": z["text"], "Tự chấm": z["self"], "Dò-sau": z["end"], "Tác tử một lượt đọc": logit(z["P1"])}
    o += ["", "## B. Đọc lại phần Chấm ngày 02/11 với nhãn sạch hơn (điểm đã lưu, không học lại)", "", f"Câu nghi đáp án chuẩn sai: VMMU {int(flT[part == 'test_vi'].sum())}, EXAMS-V {int(flT[part == 'test_en'].sum())}, MMMU-Pro {int(flT[part == 'test_mmmu'].sum())}.", "",
          "| Bộ | Nhãn | Câu | Qwen sai | " + " | ".join(tools) + " |", "|---|---|---|---|" + "---|" * len(tools)]
    for nm, pm in (("EXAMS-V", part == "test_en"), ("VMMU", part == "test_vi")):
        for vn, k, yy in versions(yT, flT, badT):
            m = pm & k; o.append(f"| {nm} | {vn} | {m.sum()} | {yy[m].mean():.3f} | " + " | ".join(f"{A(yy[m], s[m]):.3f}" for s in tools.values()) + " |")
    o += ["", "| Nhãn | Giả thuyết 1: AURC tác tử − Dò-sau, gộp VMMU + EXAMS-V [KTC 95%, lấy mẫu lại theo đề] | Dò-sau − entropy, AUROC, EXAMS-V | Bảo đảm trên EXAMS-V, mức 10 / 15 / 20 / 30%: sai thực tế |", "|---|---|---|---|"]
    for vn, k, yy in versions(yT, flT, badT):
        q = np.where(k & np.isin(part, ["test_vi", "test_en"]) & np.isfinite(z["P1"]))[0]; s1, se = logit(z["P1"]), z["end"]
        f = lambda i: bench.aurc(yy[q[i]], s1[q[i]]) - bench.aurc(yy[q[i]], se[q[i]]); c, _ = bench.boot_diff(f, gid[q], 2000)
        qe = np.where(k & (part == "test_en"))[0]; f2 = lambda i: A(yy[qe[i]], se[qe[i]]) - A(yy[qe[i]], z["entropy"][qe[i]]); c2, _ = bench.boot_diff(f2, gid[qe], 2000)
        gu = " / ".join(f"{yy[qe][z['P1'][qe] <= t].mean():.3f}" for t in THR.values())
        o.append(f"| {vn} | {f(np.arange(len(q))):+.4f} [{c[0]:+.4f}; {c[1]:+.4f}] | {f2(np.arange(len(qe))):+.3f} [{c2[0]:+.3f}; {c2[1]:+.3f}] | {gu} |"); print(o[-1], flush=True)
    # ---------------- C: learn on cleaned labels, evaluate on the reserve
    Tr = S.cat(dev, mmr, te); trs = list(Tr["sid"]); flTr, hgTr, badTr = flags(trs, Tr["y"], Q, G); own = Tr["src"] != "test_en"; flTr[own] = (Tr["gem"][own] == 0) & (Tr["y"][own] == 1); badTr[own] = False; hgTr[own] = np.isfinite(Tr["gem"][own]); fl_r, _, bad_r = flags(list(Ev["sid"]), Ev["y"], Q, G)
    o += ["", "## C. Ý cải tiến 1: học bộ dò và bộ gộp trên nhãn đã làm sạch (đánh giá trên 695 câu dự trữ)", "",
          f"Dữ liệu học {len(trs)} câu, có câu trả lời Gemini {hgTr.sum()}; câu nghi đáp án chuẩn sai {flTr.sum()} (EXAMS-V cũ {int(flTr[Tr['src'] == 'test_en'].sum())}).", "",
          "| Học trên | Dò-sau: nhãn như đã chấm / sửa / bỏ nghi ngờ | Tác tử: như đã chấm / sửa / bỏ nghi ngờ | Dò-sau học không có EXAMS-V cũ (cùng cách làm sạch): như đã chấm / sửa / bỏ |", "|---|---|---|---|"]
    ev_r = versions(Ev["y"], fl_r, bad_r)
    for nm, yy_tr, keep in (("Nhãn như đã chấm", Tr["y"], np.ones(len(trs), bool)), ("Sửa đáp án nghi sai", np.where(flTr, 0., Tr["y"]), ~badTr), ("Bỏ câu nghi ngờ", Tr["y"], ~badTr & ~flTr)):
        T2 = S.take(dict(Tr, y=yy_tr), keep); T2w = S.take(T2, T2["src"] != "test_en"); oof, ev = S.fit_tools(T2, Ev); _, evw = S.fit_tools(T2w, Ev); P1, _ = S.head(oof, ev, T2, E.COLS)
        cell = lambda s: " / ".join(f"{A(yy[k][np.isfinite(s[k])], s[k][np.isfinite(s[k])]):.3f}" for _, k, yy in ev_r)
        o.append(f"| {nm} ({keep.sum()} câu) | {cell(ev['end'])} | {cell(logit(P1))} | {cell(evw['end'])} |"); print(o[-1], flush=True)
        if nm == "Nhãn như đã chấm":
            P1_lock, PG_lock = P1, S.head(oof, ev, T2, E.COLS + ["gem"])[0]
    # ---------------- D: recalibration of the Gemini head on the audit labels
    y = Ev["y"]; q = np.where(np.isfinite(P1_lock) & np.isfinite(PG_lock) & np.isfinite(Ev["gem"]))[0]; rng = np.random.default_rng(2026); n = len(q); p1, pg, gm, yq = P1_lock[q], PG_lock[q], Ev["gem"][q], y[q]
    o += ["", "## D. Ý cải tiến 2: hiệu chỉnh lại bộ gộp có Gemini trên nhãn kiểm toán của bộ đề mới (câu dự trữ, nhãn như đã chấm)", "",
          "Mỗi lần rút: lấy ngẫu nhiên m câu có nhãn, học hồi quy logistic trên (logit P(sai), Gemini khác Qwen) và (logit P(sai)) chỉ từ m câu đó; đo trên các câu còn lại. 200 lần rút.", "",
          "| Nhãn kiểm toán | NLL tác tử + Gemini: bộ gộp đã khóa / hiệu chỉnh lại | Hiệu NLL ở 30%, bất định − ngẫu nhiên: bộ gộp đã khóa / hiệu chỉnh lại | Tỉ lệ lần rút hiệu chỉnh lại thắng ngẫu nhiên |", "|---|---|---|---|"]
    for m in (25, 50, 100):
        rows = []
        for _ in range(200):
            lab = rng.choice(n, m, replace=False); rest = np.setdiff1d(np.arange(n), lab)
            if yq[lab].sum() < 2 or yq[lab].sum() > m - 2:
                continue
            Xg = np.column_stack([logit(p1), gm]); Xp = logit(p1)[:, None]
            pgc = LR(C=1., max_iter=2000).fit(Xg[lab], yq[lab]).predict_proba(Xg[rest])[:, 1]; p1c = LR(C=1., max_iter=2000).fit(Xp[lab], yq[lab]).predict_proba(Xp[rest])[:, 1]
            yr = yq[rest]; k = int(.3 * len(rest))
            def diff(b, f):
                on = np.zeros(len(rest), bool); on[np.argsort(np.abs(b - .5))[:k]] = True; return (ce(yr, np.where(on, f, b)) - (.7 * ce(yr, b) + .3 * ce(yr, f))).mean()
            rows.append((bench.nll(yr, pg[rest]), bench.nll(yr, pgc), diff(p1[rest], pg[rest]), diff(p1c, pgc)))
        r = np.array(rows); o.append(f"| {m} | {r[:, 0].mean():.3f} / {r[:, 1].mean():.3f} | {r[:, 2].mean():+.4f} / {r[:, 3].mean():+.4f} | {(r[:, 3] < 0).mean():.0%} |"); print(o[-1], flush=True)
    t = "\n".join(o) + "\n"; (S.B.OUT / "explore_clean_08_11.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
