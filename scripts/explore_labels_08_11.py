"""EXPLORATORY (08/11/2026), after the single scoring of the reserve. EXAMS-V gold keys are often wrong: in results/thesis/viega/label_audit_exams_v_08_11.json,
20 of 24 checked reserve items where Qwen and Gemini give the same answer against the key have a wrong key (the key comes unchanged from MBZUAI/EXAMS-V answer_key).
Do the reserve conclusions hold with cleaner labels? Four versions of the reserve labels:
  as scored; without items whose Qwen answer is not a letter; key fixed (Qwen = Gemini != key counted as Qwen right); both suspect groups dropped.
Also: where the suspect keys sit, and whether learning on the old (equally noisy) EXAMS-V items teaches the probe the noisy keys (mechanism of hypothesis 3).
python scripts/explore_labels_08_11.py <cache.pkl from explore_reserve_08_11.py> -> results/thesis/tables/viega/explore_labels_08_11.md
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_reserve_08_11 as E  # noqa: E402

S, A, logit, bench = E.S, E.A, E.logit, E.bench


def ci_diff(fn, n):
    p, ci = S.p_greater(fn, n); return f"{fn(np.arange(n)):+.3f} [{ci[0]:+.3f}; {ci[1]:+.3f}]"


def main():
    dev, mmr, te, Ev, Q, G = E.load(); Tr = S.cat(dev, mmr, te); Tr_wo = S.take(Tr, Tr["src"] != "test_en"); y0 = Ev["y"]; sid = list(Ev["sid"]); n = len(sid)
    bad = np.array([E.form(E.nz(Q[s])) != E.form(E.nz({"parsed_answer": Q[s]["ground_truth"]})) for s in sid]); gm = Ev["gem"]; flag = np.isfinite(gm) & (gm == 0) & (y0 == 1) & ~bad
    aud = json.load(open(R / "results/thesis/viega/label_audit_exams_v_08_11.json")); meta = {m["id"]: m for m in json.load(open(R / "results/thesis/viega/cache_02_11/exams_v_meta.json"))}
    o = ["# KHÁM PHÁ 08/11: đáp án chuẩn của EXAMS-V và độ vững của kết quả câu dự trữ (nhãn dự trữ đã mở; không đổi bảng xác nhận)", "",
         f"Kiểm tay (trợ lý AI, cần tác giả xem lại) 24 câu rút ngẫu nhiên trong {flag.sum()} câu Qwen và Gemini cùng một đáp án khác đáp án chuẩn: đáp án chuẩn sai {aud['tong']['sai']}, đúng {aud['tong']['dung']}, có tranh cãi {aud['tong']['tranh_cai']}. "
         f"Đáp án chuẩn lấy nguyên cột answer_key của MBZUAI/EXAMS-V; hai lần tải độc lập (02/11 và 07/11) khớp nhau ở cả 1.197 câu.", "",
         f"Trên {n} câu dự trữ, Qwen bị tính sai {int(y0.sum())} câu; trong đó {flag.sum()} câu ({flag.sum() / y0.sum():.0%}) là Qwen và Gemini cùng một đáp án khác đáp án chuẩn, {int(bad.sum())} câu Qwen không ghi chữ cái.", "",
         "## Câu nghi đáp án chuẩn sai nằm ở đâu", "", "| Môn | Phần gốc của EXAMS-V | Câu | Qwen bị tính sai | Qwen = Gemini ≠ đáp án chuẩn |", "|---|---|---|---|---|"]
    grp = collections.defaultdict(list)
    for i, s in enumerate(sid):
        grp[(meta[s]["subject"], meta[s]["source"])].append(i)
    for k in sorted(grp):
        ii = np.array(grp[k]); o.append(f"| {k[0]} | {k[1]} | {len(ii)} | {int(y0[ii].sum())} | {int(flag[ii].sum())} |")
    oof, ev = S.fit_tools(Tr, Ev); _, ev_w = S.fit_tools(Tr_wo, Ev); P1, P1o = S.head(oof, ev, Tr, E.COLS); PG, _ = S.head(oof, ev, Tr, E.COLS + ["gem"])
    tools = {"Số token": ev["token"], "Entropy kiểu DeepConf": ev["entropy"], "Dò-trước": ev["pre"], "Chữ của lời giải": ev["text"], "Tự chấm": ev["self"], "Dò-sau": ev["end"], "Dò-sau, học không có EXAMS-V cũ": ev_w["end"], "Tác tử": logit(P1)}
    yfix = np.where(flag, 0., y0)
    vers = [("Như đã chấm", np.ones(n, bool), y0), ("Bỏ câu Qwen không ghi chữ cái", ~bad, y0), ("Sửa đáp án: Qwen = Gemini ≠ đáp án chuẩn tính là Qwen đúng", ~bad, yfix), ("Bỏ cả hai nhóm nghi ngờ", ~bad & ~flag, y0)]
    o += ["", "## Các kết luận với nhãn sạch hơn", "", "| Nhãn | Câu | Qwen sai | " + " | ".join(tools) + " |", "|---|---|---|" + "---|" * len(tools)]
    for nm, k, yy in vers:
        o.append(f"| {nm} | {k.sum()} | {yy[k].mean():.3f} | " + " | ".join(f"{A(yy[k], s[k]):.3f}" for s in tools.values()) + " |")
    o += ["", "| Nhãn | GT1: Dò-sau − entropy | GT2: Dò-sau − số token | GT3: Dò-sau có − không có EXAMS-V cũ | AURC tác tử − Dò-sau | Gemini, NLL ở 30%: bất định − ngẫu nhiên [KTC], p | Bảo đảm không kiểm toán, mức 10 / 20 / 30%: sai thực tế |", "|---|---|---|---|---|---|---|"]
    trp = np.isfinite(P1o); thr = {al: S.cp_threshold(P1o[trp], Tr["y"][trp], al, 30) for al in (.1, .2, .3)}
    for nm, k, yy in vers:
        ii = np.where(k)[0]; yk = yy[ii]; e, en, tk, ew = ev["end"][ii], ev["entropy"][ii], ev["token"][ii], ev_w["end"][ii]; m = len(ii)
        h = [ci_diff(lambda j, a=a, b=b: A(yk[j], a[j]) - A(yk[j], b[j]), m) for a, b in ((e, en), (e, tk), (e, ew))]
        q = np.isfinite(P1[ii]); s1 = logit(P1[ii]); ag = ci_diff(lambda j: bench.aurc(yk[q][j], s1[q][j]) - bench.aurc(yk[q][j], e[q][j]), q.sum())
        qg = q & np.isfinite(PG[ii]); d, c, pv, _ = E.nll_test(yk[qg], P1[ii][qg], PG[ii][qg])
        gu = " / ".join(f"{yk[q & (P1[ii] <= thr[al])].mean():.3f}" if thr[al] is not None else "không có ngưỡng" for al in thr)
        o.append(f"| {nm} | {h[0]} | {h[1]} | {h[2]} | {ag} | {d:+.3f} [{-c[1]:+.3f}; {-c[0]:+.3f}], p = {pv:.2f} | {gu} |"); print(o[-1], flush=True)
    o += ["", "Lưu ý: hai phiên bản dựa vào Gemini để nhận ra đáp án chuẩn sai, nên cột Gemini ở hai dòng đó có lợi cho Gemini một cách tự nhiên; chỉ dùng để biết nhãn sai giải thích được bao nhiêu."]
    # mechanism of hypothesis 3: does learning on old EXAMS-V teach the probe the noisy keys?
    ok = ~bad & np.isfinite(gm); clean_right = ok & (y0 == 0); real_wrong = ok & (y0 == 1) & ~flag
    o += ["", "## Giả thuyết 3 học được gì: tách từng nhóm câu khỏi câu Qwen đúng thật (AUROC)", "", "| Nhóm so với câu Qwen đúng thật | Câu | Dò-sau học có EXAMS-V cũ | Dò-sau học không có |", "|---|---|---|---|"]
    for nm, g in (("Câu nghi đáp án chuẩn sai (Qwen = Gemini ≠ đáp án chuẩn)", flag), ("Câu Qwen sai thật (Gemini khác Qwen, Qwen sai)", real_wrong), ("Câu Qwen không ghi chữ cái", bad)):
        m = g | clean_right; lab = g[m].astype(float); o.append(f"| {nm} | {g.sum()} | {A(lab, ev['end'][m]):.3f} | {A(lab, ev_w['end'][m]):.3f} |")
    o.append(f"\nCâu Qwen đúng thật (Gemini cùng đáp án, khớp đáp án chuẩn): {clean_right.sum()}.")
    t = "\n".join(o) + "\n"; (S.B.OUT / "explore_labels_08_11.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
