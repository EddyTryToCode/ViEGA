"""ViEGA benchmark 1.0 (08/11/2026): one composition, one label version, one main table.
Composition. Learn: Học + Chọn (split locked 02/11). Score: Vietnamese = VMMU Chấm (417 items, broken items dropped);
English = EXAMS-V 1,195 (500 Chấm 02/11 + 695 reserve); secondary English = MMMU-Pro Chấm 500 (exposed in earlier probes, keys not audited).
Labels (primary): official keys corrected only where a BLIND audit found the key wrong (results/thesis/viega/label_audit_v1_0.json):
every suspect item (Qwen and Gemini give the same answer against the key) of VMMU (Học, Chọn, Chấm) and of EXAMS-V was solved without seeing
the key or the model answers; 'key wrong' (HIGH/MEDIUM) -> Qwen counted right; 'broken item' -> dropped; 'unsure' and 'key right' -> official key.
The training labels get the same corrections. Official keys are reported as an appendix. All labels are open: descriptive, not confirmatory.
Agent-strength analyses: calls to Gemini needed to reach an accuracy target; cross-language transfer; few-label recalibration.
python scripts/final_bench_v1_0.py <cache.pkl> -> results/thesis/tables/viega/final_bench_v1_0.md (+ viega/final_bench_v1_0_scores.npz)
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression as LR

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_07_11 as X  # noqa: E402
import explore_reserve_08_11 as E  # noqa: E402

S, A, logit, bench = E.S, E.A, E.logit, E.bench; ce = E.ce
NO_READ = ["pre", "entropy", "text"]; ONE_READ = NO_READ + ["end", "self"]; NB = 2000
NAMES = {"token": "Số token", "entropy": "Entropy kiểu DeepConf", "pre": "Dò-trước", "text": "Chữ của lời giải", "self": "Tự chấm (P(True))", "end": "Dò-sau"}


def audit():
    a = json.load(open(R / "results/thesis/viega/label_audit_v1_0.json")); fix, drop = set(), set()
    for o in a["vmmu"] + a["examsv"]:
        if o["ket_luan"] == "ĐÁP ÁN CHUẨN SAI" and o["tu_tin"] in ("HIGH", "MEDIUM"):
            fix.add(o["sid"])
        if o["ket_luan"] == "CÂU HỎNG":
            drop.add(o["sid"])
    return fix, drop


def relabel(D, fix, drop):
    """Suspect rows are flagged on the row's own run (Gemini feature == 0 and y == 1), so a verified wrong key means Qwen was right."""
    sid = D["sid"].astype(str); keep = ~np.isin(sid, list(drop)); fl = np.isin(sid, list(fix)) & np.isfinite(D["gem"]) & (D["gem"] == 0) & (D["y"] == 1)
    return S.take(dict(D, y=np.where(fl, 0., D["y"])), keep), int(fl.sum()), int((~keep).sum())


def main():
    dev, mmr, te, Ev, Q, G = E.load(); G19 = E.jl(R / "results/thesis/runs/E19/gemini_flash/C0/predictions.jsonl"); nz = E.nz; fix, drop = audit()
    vi, en = te["src"] == "test_vi", te["src"] == "test_en"; old = S.take(te, en)
    old["gem"] = np.array([float(nz(Q[s]) != nz(G19[s])) if s in G19 and nz(Q[s]) and nz(G19[s]) else np.nan for s in old["sid"]]); old["gw"] = np.array([float(S.P.wr(G19[s])) if s in G19 else np.nan for s in old["sid"]])
    parts = {"VMMU": S.take(te, vi), "EXAMS-V": S.cat(old, Ev), "MMMU-Pro": mmr}
    lab = {}; rep = {}
    for k, D in parts.items():
        lab[k], nf, nd = relabel(D, fix, drop); rep[k] = (nf, nd)
        if k == "EXAMS-V":  # gw follows the fixed key: where the key was wrong and Gemini agreed with Qwen, Gemini was right too
            g = lab[k]["gw"].copy(); g[np.isin(lab[k]["sid"], list(fix))] = 0.; lab[k]["gw"] = g
        if k == "VMMU":
            g = lab[k]["gw"].copy(); g[np.isin(lab[k]["sid"], list(fix))] = 0.; lab[k]["gw"] = g
    devv, nfd, ndd = relabel(dev, fix, drop)
    EVo = S.cat(parts["VMMU"], parts["EXAMS-V"], parts["MMMU-Pro"]); EVv = S.cat(lab["VMMU"], lab["EXAMS-V"], lab["MMMU-Pro"])
    setv = np.concatenate([[k] * len(lab[k]["y"]) for k in lab]); seto = np.concatenate([[k] * len(parts[k]["y"]) for k in parts])
    # ---- one pipeline: learn on the verified training labels; the official-key appendix uses the official training labels
    def run(Tr, EV):
        oof, ev = S.fit_tools(Tr, EV); P0, _ = S.head(oof, ev, Tr, NO_READ); P1, P1o = S.head(oof, ev, Tr, ONE_READ); PG, _ = S.head(oof, ev, Tr, ONE_READ + ["gem"])
        return ev, P0, P1, P1o, PG
    ev, P0, P1, P1o, PG = run(devv, EVv); evo, P0o_, P1o_, _, PGo = run(dev, EVo)
    o = ["# Bộ chuẩn ViEGA 1.0 (08/11/2026)", "", "## Thành phần", "",
         "| Phần | Tiếng Việt | Tiếng Anh | Dùng để |", "|---|---|---|---|",
         f"| Học + Chọn | VMMU 642 | MMMU-Pro 1.230 | học bộ dò, bộ gộp, chọn cấu hình ({len(devv['y'])} lời giải) |",
         f"| Chấm chính | VMMU {len(lab['VMMU']['y'])} câu | EXAMS-V {len(lab['EXAMS-V']['y'])} câu (500 Chấm 02/11 + 695 dự trữ) | bảng chính |",
         f"| Chấm phụ | | MMMU-Pro {len(lab['MMMU-Pro']['y'])} câu | đã lộ trong thăm dò cũ, đáp án chưa kiểm |", "",
         f"Nhãn chính = đáp án gốc, sửa ở những câu kiểm mù kết luận đáp án chuẩn sai: VMMU Chấm {rep['VMMU'][0]} câu (bỏ {rep['VMMU'][1]} câu hỏng), EXAMS-V {rep['EXAMS-V'][0]} câu, dữ liệu học {nfd} câu (bỏ {ndd}). Mọi nhãn đã mở: bảng mô tả, không phải kiểm định xác nhận.", ""]
    M = {NAMES[k]: (ev[k], None) for k in ("token", "entropy", "pre", "text", "self", "end")}; M["Tác tử, không đọc lại"] = (logit(P0), P0); M["**Tác tử 1.0**"] = (logit(P1), P1)
    MX = {"Gemini khác Qwen": (EVv["gem"], None), "Tác tử + Gemini, kiểm mọi câu": (logit(PG), PG)}
    y = EVv["y"]; gid = np.unique(EVv["group"], return_inverse=True)[1]; main_m = np.isin(setv, ["VMMU", "EXAMS-V"])
    def table(M, y, setn, gid, ref, title, extra=""):
        out = [title, "", "| Phương pháp | Tiếng Việt: VMMU | Tiếng Anh: EXAMS-V | Gộp hai ngôn ngữ: AUROC [KTC 95%] | Hiệu với Dò-sau | AURC | Đúng khi giữ 70% | ECE / NLL | MMMU-Pro (phụ) |", "|---|---|---|---|---|---|---|---|---|"]
        mm = np.isin(setn, ["VMMU", "EXAMS-V"])
        for nm, (s, p) in M.items():
            fin = np.isfinite(s); q = np.where(mm & fin)[0]; c, _ = bench.boot_diff(lambda i: A(y[q[i]], s[q[i]]), gid[q], NB); r = bench.metrics(y[q], s[q], p[q] if p is not None else None)
            qq = q[np.isfinite(ref[q])]; d, _ = bench.boot_diff(lambda i: A(y[qq[i]], s[qq[i]]) - A(y[qq[i]], ref[qq[i]]), gid[qq], NB); dd = A(y[qq], s[qq]) - A(y[qq], ref[qq])
            per = [A(y[(setn == k) & fin], s[(setn == k) & fin]) for k in ("VMMU", "EXAMS-V", "MMMU-Pro")]
            out.append(f"| {nm} | {per[0]:.3f} | {per[1]:.3f} | {r['auroc']:.3f} [{c[0]:.3f}; {c[1]:.3f}] | " + ("--" if nm == "Dò-sau" else f"{dd:+.3f} [{d[0]:+.3f}; {d[1]:+.3f}]") + f" | {r['aurc']:.3f} | {r['acc@70']:.3f} | " + (f"{r['ece']:.3f} / {r['nll']:.3f}" if p is not None else "--") + f" | {per[2]:.3f} |")
            print(out[-1], flush=True)
        return out + ([extra] if extra else []) + [""]
    o += table(M, y, setv, gid, ev["end"], f"## Bảng 1. Tự đánh giá (nhãn đã kiểm; gộp hai ngôn ngữ = {int(main_m.sum())} câu, Qwen sai {y[main_m].mean():.3f})")
    o += table(MX, y, setv, gid, ev["end"], "## Bảng 1 (tham chiếu ngoài, dùng Gemini)", "Lưu ý: chỉ câu Gemini đồng ý với Qwen mới được kiểm đáp án, nên nhãn đã kiểm có lợi một phần cho tín hiệu Gemini.")
    # ---- actions: accuracy after routing and Gemini calls needed to reach a target
    gw = EVv["gw"]; rng = np.random.default_rng(2026)
    o += ["## Bảng 2. Tác tử chuyển câu rủi ro nhất sang Gemini: cần bao nhiêu % lượt gọi để đạt một mức đúng", "", "Mỗi ô: % câu phải gửi Gemini (ít là tốt). Ngẫu nhiên = trung bình 200 lần. Trần = biết trước câu nào Qwen sai mà Gemini đúng.", "",
          "| Bộ | Qwen / Gemini đúng | Mức cần đạt | Tác tử 1.0 | Dò-sau | Tự chấm | Entropy | Số token | Ngẫu nhiên | Trần |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k in ("VMMU", "EXAMS-V", "MMMU-Pro"):
        q = np.where((setv == k) & np.isfinite(gw) & np.isfinite(P1))[0]; yq, gq = y[q], gw[q]; n = len(q); acc0, accg = 1 - yq.mean(), 1 - gq.mean()
        def need(risk, target):
            o_ = np.argsort(-risk); cur = (1 - yq).astype(float).copy(); a = cur.mean()
            if a >= target:
                return 0.
            for j, i in enumerate(o_):
                cur[i] = 1 - gq[i]; a = cur.mean()
                if a >= target:
                    return (j + 1) / n
            return np.nan
        gain = np.where((yq == 1) & (gq == 0), 2, np.where((yq == 0) & (gq == 1), -1, 0)) + 1e-6 * rng.random(n)
        for frac in (.5, .75):
            tgt = acc0 + frac * (accg - acc0); cells = []
            for s in (logit(P1[q]), ev["end"][q], ev["self"][q], ev["entropy"][q], ev["token"][q]):
                s = np.where(np.isfinite(s), s, -np.inf); v = need(s, tgt); cells.append("không đạt" if np.isnan(v) else f"{v:.0%}")
            rnd = [need(rng.random(n), tgt) for _ in range(200)]; orc = need(gain, tgt)
            o.append(f"| {k} | {acc0:.3f} / {accg:.3f} | {tgt:.3f} (đi {frac:.0%} quãng tới Gemini) | " + " | ".join(cells) + f" | {np.nanmean(rnd):.0%} | {orc:.0%} |"); print(o[-1], flush=True)
    # NLL test and few-label recalibration
    o += ["", "## Bảng 3. Độ tin cậy cuối khi kiểm 30% câu bằng Gemini: hiệu NLL so với kiểm ngẫu nhiên (âm là tốt)", "", "| Bộ | Bộ gộp đã khóa | Hiệu chỉnh lại bằng 25 nhãn | bằng 50 nhãn | Tỉ lệ thắng ngẫu nhiên (50 nhãn) |", "|---|---|---|---|---|"]
    def nlltest(b_, f_, yq):
        kk = int(.3 * len(yq)); on = np.zeros(len(yq), bool); on[np.argsort(np.abs(b_ - .5))[:kk]] = True; return (ce(yq, np.where(on, f_, b_)) - (.7 * ce(yq, b_) + .3 * ce(yq, f_))).mean()
    for k in ("VMMU", "EXAMS-V", "MMMU-Pro"):
        q = np.where((setv == k) & np.isfinite(P1) & np.isfinite(PG))[0]; yq = y[q]; nq = len(q); cells = [f"{nlltest(P1[q], PG[q], yq):+.4f}"]; win = None
        for m in (25, 50):
            rec = []
            for _ in range(200):
                li = rng.choice(nq, m, replace=False); rest = np.setdiff1d(np.arange(nq), li); yl = yq[li]
                if yl.sum() < 2 or yl.sum() > m - 2:
                    continue
                Xg = np.column_stack([logit(P1[q]), EVv["gem"][q]]); Xp = logit(P1[q])[:, None]
                rec.append(nlltest(LR(max_iter=2000).fit(Xp[li], yl).predict_proba(Xp[rest])[:, 1], LR(max_iter=2000).fit(Xg[li], yl).predict_proba(Xg[rest])[:, 1], yq[rest]))
            cells.append(f"{np.mean(rec):+.4f}"); win = np.mean(np.array(rec) < 0)
        o.append(f"| {k} | " + " | ".join(cells) + f" | {win:.0%} |")
    # guarantee
    trp = np.isfinite(P1o); thr = {al: S.cp_threshold(P1o[trp], devv["y"][trp], al, 30) for al in (.1, .2, .3)}
    o += ["", "## Bảng 4. Từ chối có bảo đảm (ngưỡng Clopper–Pearson 95% từ Học + Chọn, không chấm tay): giữ / sai thực tế", "", "| Bộ | Mức 10% | 20% | 30% |", "|---|---|---|---|"]
    for k in ("VMMU", "EXAMS-V", "MMMU-Pro"):
        m = (setv == k) & np.isfinite(P1); cells = []
        for al, t in thr.items():
            kk = m & (P1 <= t) if t is not None else np.zeros(len(y), bool); e = y[kk].mean() if kk.any() else float("nan"); cells.append(f"{kk.sum() / m.sum():.2f} / {e:.3f}" + (" (vượt)" if e > al else ""))
        o.append(f"| {k} | " + " | ".join(cells) + " |")
    # cross-language transfer
    o += ["", "## Bảng 5. Chuyển ngôn ngữ: học chỉ trên một ngôn ngữ, chấm trên ngôn ngữ kia (AUROC, nhãn đã kiểm)", "", "| Học trên | Chấm trên | Dò-sau | Tác tử 1.0 | Entropy | Tự chấm |", "|---|---|---|---|---|---|"]
    dd = X.dom(devv)
    for nm, keep, tgt in (("Chỉ VMMU (tiếng Việt)", dd == "V", "EXAMS-V"), ("Chỉ MMMU-Pro (tiếng Anh)", dd == "M", "VMMU"), ("Cả hai", np.ones(len(dd), bool), "EXAMS-V"), ("Cả hai", np.ones(len(dd), bool), "VMMU")):
        Tr = S.take(devv, keep); EVt = lab[tgt]; oof_, ev_ = S.fit_tools(Tr, EVt); P1t, _ = S.head(oof_, ev_, Tr, ONE_READ); yt = EVt["y"]; f = np.isfinite(P1t)
        o.append(f"| {nm} | {tgt} | {A(yt, ev_['end']):.3f} | {A(yt[f], P1t[f]):.3f} | {A(yt, ev_['entropy']):.3f} | {A(yt[np.isfinite(ev_['self'])], ev_['self'][np.isfinite(ev_['self'])]):.3f} |"); print(o[-1], flush=True)
    # appendix: official keys
    yo = EVo["y"]; gido = np.unique(EVo["group"], return_inverse=True)[1]
    Mo = {NAMES[k]: (evo[k], None) for k in ("token", "entropy", "pre", "text", "self", "end")}; Mo["Tác tử, không đọc lại"] = (logit(P0o_), P0o_); Mo["**Tác tử 1.0**"] = (logit(P1o_), P1o_)
    o += table(Mo, yo, seto, gido, evo["end"], "## Phụ lục. Bảng 1 với đáp án gốc của bộ đề (dữ liệu học cũng dùng đáp án gốc)")
    t = "\n".join(o) + "\n"; (S.B.OUT / "final_bench_v1_0.md").write_text(t, encoding="utf-8")
    np.savez_compressed(R / "results/thesis/viega/final_bench_v1_0_scores.npz", sid=EVv["sid"], set=setv, y=y, gw=gw, gem_feat=EVv["gem"], P0=P0, P1=P1, PG=PG, **{"tool_" + k: v for k, v in ev.items()})
    t = "\n".join(o) + "\n"; (S.B.OUT / "final_bench_v1_0.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
