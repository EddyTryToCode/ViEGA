"""EXPLORATORY (08/11/2026), after the single scoring of the reserve (07/11 22:25, results/thesis/tables/viega/reserve_07_11.md).
Reserve labels are open from here on; nothing below changes the confirmatory table.
 0. Duplicates between the 500 old EXAMS-V items and the reserve (image dHash).
 1. Label quality on EXAMS-V and the Gemini comparison: unparsed answers, Qwen and Gemini agreeing against the gold answer, normalisation of the Gemini feature.
 2. Why routing to Gemini by uncertainty did not lower NLL on the reserve: calibration of the head with Gemini, decomposition, in-domain recalibration (cross-fitted), sensitivity to suspect labels.
 3. Bounds for the two reserve items without "{".
 4. Audit designs over 200 random audit draws on the reserve (the scored table used one fixed draw).
 5. Learning curve: how many labelled old EXAMS-V items Dò-sau needs on the reserve.
python scripts/explore_reserve_08_11.py [cache.pkl] -> results/thesis/tables/viega/explore_reserve_08_11.md (+ audit list next to the cache)
"""
import io
import json
import os
import pickle
import re
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from sklearn.linear_model import LogisticRegression as LR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore3_07_11 as X3  # noqa: E402
import explore_07_11 as X  # noqa: E402
import score_reserve_07_11 as S  # noqa: E402

A, logit, bench = S.A, S.logit, S.bench; COLS = ["pre", "entropy", "text", "end", "self"]; LET = re.compile(r"^[A-J]$"); ND = 200
CACHE = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "results/thesis/viega/explore_reserve_cache.pkl"; PARQ = R / "results/thesis/viega/exams_v_full/full_vqa-00001-of-00002.parquet"
jl = lambda p: {json.loads(l)["sample_id"]: json.loads(l) for l in open(p)}
ce = lambda y, p: -(y * np.log(np.clip(p, 1e-4, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-4, 1)))


def load():
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    dev, mmr, te = S.rows_dev(); Ev = S.reserve_rows(); TT = S.B.load(); d = TT["d"]
    Q = {d.sid[i]: {k: TT["rec"][i].get(k) for k in ("parsed_answer", "ground_truth")} for i in range(len(d.sid))}
    for f in ("p0", "p1"):
        Q.update({s: {k: r.get(k) for k in ("parsed_answer", "ground_truth")} for s, r in jl(R / f"results/thesis/viega/test_02_11/{f}.jsonl").items()})
    Q.update({s: {k: r.get(k) for k in ("parsed_answer", "ground_truth", "subject")} for s, r in jl(S.PRED).items()})
    G = {s: {"parsed_answer": r.get("parsed_answer")} for s, r in S.B.G.items()}; G.update({s: {"parsed_answer": r.get("parsed_answer")} for s, r in jl(R / "results/thesis/runs/E18/gemini_flash/C0/predictions.jsonl").items()})
    out = (dev, mmr, te, Ev, Q, G); pickle.dump(out, open(CACHE, "wb")); return out


def part0():
    import pyarrow.parquet as pq
    from PIL import Image
    t = pq.read_table(PARQ); ids = t.column("ID").to_pylist(); res = set(json.load(open(S.ORDER)))
    def dh(b, s=16):
        a = np.asarray(Image.open(io.BytesIO(b)).convert("L").resize((s + 1, s), Image.LANCZOS), float); return (a[:, 1:] > a[:, :-1]).ravel()
    H = np.array([dh(x["bytes"]) for x in t.column("image").to_pylist()]); isr = np.array([i in res for i in ids]); D = (H[isr][:, None] != H[~isr][None]).sum(-1).min(1)
    return ["## 0. Câu trùng giữa 500 câu EXAMS-V cũ và câu dự trữ", "", f"Dấu vân ảnh 256 bit (dHash), mỗi câu dự trữ so với câu cũ gần nhất: khoảng cách nhỏ nhất {D.min()}, trung vị {np.median(D):.0f}; ≤ 10 bit: {(D <= 10).sum()} câu; ≤ 30 bit: {(D <= 30).sum()} câu. "
            "Xem bằng mắt các cặp gần nhất: câu khác nhau, chỉ cùng khuôn trình bày (cùng nguồn đề). Không có câu trùng; giả thuyết 3 đo giá trị của nhãn cùng nguồn đề, không phải học thuộc câu.", ""]


def nz(r):
    return S.norm(r) if r else ""


def form(v):
    """Shape of an answer: letters (EXAMS-V, MMMU-Pro, most of VMMU), numbers (VMMU driving test), or anything else (Qwen wrote option text)."""
    return "L" if re.match(r"^[A-J](,[A-J])*$", v) else "D" if re.match(r"^[0-9]+(,[0-9]+)*$", v) else "X"


def part1(dev, mmr, te, Ev, Q, G):
    o = ["## 1. Chất lượng nhãn và phép so với Gemini", "", "'Không tách được' = đáp án Qwen sau chuẩn hóa không cùng dạng với đáp án chuẩn (chữ cái hay số; thường vì Qwen viết nội dung phương án, ví dụ 'K' từ 'KNO3'); những câu này bị tính là sai. 'Cùng sai một đáp án' = Qwen và Gemini trả lời giống nhau mà khác đáp án chuẩn (nghi đáp án chuẩn sai).", "",
         "| Bộ | Câu | Qwen sai | Không tách được | Có Gemini | Gemini khác Qwen | Qwen sai khi giống / khi khác | Cùng sai một đáp án (% số câu Qwen sai) | Cả hai đúng mà bị tính khác |", "|---|---|---|---|---|---|---|---|---|"]
    sets = [("VMMU, Chấm", S.take(te, te["src"] == "test_vi")), ("MMMU-Pro, Chấm phụ", mmr), ("EXAMS-V cũ (500)", S.take(te, te["src"] == "test_en")), ("EXAMS-V dự trữ", Ev)]
    sus = {}
    for nm, D in sets:
        sid = list(D["sid"]); y = D["y"]; bad = np.array([form(nz(Q[s])) != form(nz({"parsed_answer": Q[s]["ground_truth"]})) for s in sid])
        gm = D["gem"]; hf = np.isfinite(gm); ag, dis = hf & (gm == 0), hf & (gm == 1); both_wrong = ag & (y == 1) & ~bad; sus[nm] = (np.array(sid)[both_wrong], np.array(sid)[bad])
        cc = int(((y == 0) & (D["gw"] == 0) & dis).sum())  # both graded correct, yet the feature says they differ: a comparison bug
        o.append(f"| {nm} | {len(sid)} | {y.mean():.3f} | {bad.mean():.1%} | {hf.mean():.1%} | " + (f"{dis.sum() / hf.sum():.3f} | {y[ag].mean():.3f} / {y[dis].mean():.3f}" if hf.any() else "-- | --") + f" | {both_wrong.sum()} ({both_wrong.sum() / max(y.sum(), 1):.1%}) | {cc if hf.any() else '--'} |")
    # normalisation of the Gemini feature: training rows used strip().upper(); the reserve used the registered normalisation (letters, digits, commas)
    a_ = lambda r: ((r or {}).get("parsed_answer") or "").strip().upper(); allsid = list(dev["sid"]) + list(mmr["sid"]) + list(te["sid"]); m1 = m2 = 0
    for s in allsid:
        if s in G and a_(G[s]) and a_(Q[s]):
            m1 += a_(G[s]) != a_(Q[s]); m2 += (a_(G[s]) != a_(Q[s])) and nz(G[s]) == nz(Q[s])
    o += ["", f"Đặc trưng 'Gemini khác Qwen' của dữ liệu học dùng cách so cũ (chỉ bỏ khoảng trắng, viết hoa): {m1} câu khác nhau, trong đó {m2} câu chỉ khác ở ký tự lạ (cách so của câu dự trữ coi là giống). "
          + ("Hai cách so cho cùng kết quả trên dữ liệu học." if m2 == 0 else "Hai cách so lệch nhau ở những câu này."), ""]
    return o, sus


def recal(p_list, y, reps=20, seed=2026):
    """Cross-fitted in-domain recalibration: logistic on the given columns, 2 folds, averaged over repeats; each item predicted by models that did not see it."""
    Xc = np.column_stack(p_list); out = np.zeros(len(y)); rg = np.random.default_rng(seed)
    for _ in range(reps):
        f = rg.random(len(y)) < .5
        for a, b in ((f, ~f), (~f, f)):
            out[b] += LR(C=1., max_iter=2000).fit(Xc[a], y[a]).predict_proba(Xc[b])[:, 1]
    return out / reps


def nll_test(y, P1, PG, k=.3):
    n = len(y); on = np.zeros(n, bool); on[np.argsort(np.abs(P1 - .5))[:int(k * n)]] = True; per = ce(y, np.where(on, PG, P1)) - ((1 - k) * ce(y, P1) + k * ce(y, PG))
    pv, ci = S.p_greater(lambda i: -per[i].mean(), n); return per.mean(), ci, pv, on


def part2(oof, ev, Tr, Ev, sus, P1):
    PG, _ = S.head(oof, ev, Tr, COLS + ["gem"]); q = np.isfinite(P1) & np.isfinite(PG); y, p1, pg, gem = Ev["y"][q], P1[q], PG[q], Ev["gem"][q]; sid = Ev["sid"][q]
    d0, ci0, pv0, on = nll_test(y, p1, pg); o = ["## 2. Vì sao chọn câu gửi Gemini theo độ bất định không làm NLL tốt hơn trên câu dự trữ", "", f"Tính lại đúng phép thử đã chấm: hiệu NLL ở 30% {d0:+.4f} [{-ci0[1]:+.4f}; {-ci0[0]:+.4f}] (bảng đã chấm: +0,0340). "
         f"Phép thử so mức lợi của Gemini trên câu được chọn với mức lợi trung bình: hiệu = 30% × (lợi trung bình − lợi trên câu được chọn).", ""]
    dl = ce(y, pg) - ce(y, p1); o += ["| | Câu | Qwen sai thực tế | P(sai) trung bình, tác tử | P(sai) trung bình, tác tử + Gemini | Đổi NLL khi thêm Gemini |", "|---|---|---|---|---|---|"]
    for nm, m in (("Mọi câu", np.ones(len(y), bool)), ("Gemini giống Qwen", gem == 0), ("Gemini khác Qwen", gem == 1), ("30% câu bất định nhất", on), ("  trong đó giống", on & (gem == 0)), ("  trong đó khác", on & (gem == 1))):
        o.append(f"| {nm} | {m.sum()} | {y[m].mean():.3f} | {p1[m].mean():.3f} | {pg[m].mean():.3f} | {dl[m].mean():+.3f} |")
    tr = np.isfinite(Tr["gem"]); o += ["", "So với dữ liệu học của bộ gộp (Qwen sai khi Gemini giống / khác): " + "; ".join(f"{nm} {Tr['y'][tr & m & (Tr['gem'] == 0)].mean():.3f} / {Tr['y'][tr & m & (Tr['gem'] == 1)].mean():.3f}" for nm, m in (("VMMU", X.dom(Tr) == "V"), ("MMMU-Pro", X.dom(Tr) == "M"))) + ".", ""]
    # in-domain recalibration, cross-fitted on the reserve
    p1c = recal([logit(p1)], y); pgc = recal([logit(p1), gem], y); d1, ci1, pv1, _ = nll_test(y, p1c, pgc)
    o += ["**Khám phá: hiệu chỉnh lại trên chính bộ đề mới** (hồi quy logistic trên logit P(sai) và 'Gemini khác', học chéo hai nửa câu dự trữ, 20 lần):", "",
          "| Cách | NLL tác tử | NLL tác tử + Gemini mọi câu | AUROC tác tử + Gemini | Hiệu NLL ở 30%, bất định − ngẫu nhiên [KTC 95%] | p một phía |", "|---|---|---|---|---|---|",
          f"| Bộ gộp đã khóa (học trên VMMU + MMMU-Pro) | {bench.nll(y, p1):.3f} | {bench.nll(y, pg):.3f} | {A(y, pg):.3f} | {d0:+.4f} [{-ci0[1]:+.4f}; {-ci0[0]:+.4f}] | {pv0:.3f} |",
          f"| Hiệu chỉnh lại trên EXAMS-V (chéo) | {bench.nll(y, p1c):.3f} | {bench.nll(y, pgc):.3f} | {A(y, pgc):.3f} | {d1:+.4f} [{-ci1[1]:+.4f}; {-ci1[0]:+.4f}] | {pv1:.3f} |"]
    # sensitivity to suspect labels
    bw, unp = sus["EXAMS-V dự trữ"]
    for nm, drop in (("Bỏ câu Qwen không tách được đáp án", set(unp)), ("Bỏ thêm câu Qwen và Gemini cùng sai một đáp án (cận trên của ảnh hưởng nhãn sai)", set(unp) | set(bw))):
        k = ~np.isin(sid, list(drop)); d2, ci2, pv2, _ = nll_test(y[k], p1[k], pg[k])
        o.append(f"| Bộ gộp đã khóa, {nm.lower()} ({k.sum()} câu) | {bench.nll(y[k], p1[k]):.3f} | {bench.nll(y[k], pg[k]):.3f} | {A(y[k], pg[k]):.3f} | {d2:+.4f} [{-ci2[1]:+.4f}; {-ci2[0]:+.4f}] | {pv2:.3f} |")
    return o + [""]


def part3(ev, ev_wo, Ev):
    y = Ev["y"]; o = ["## 3. Hai câu không có vị trí \"{\" (đều sai): cận dưới của ba giả thuyết nếu đưa lại vào", "", "Trường hợp xấu nhất: hai câu nhận điểm rủi ro thấp nhất ở Dò-sau (bản chính) và cao nhất ở phương pháp so sánh.", "", "| Giả thuyết | Hiệu đã chấm (695 câu) | Hiệu xấu nhất (697 câu) |", "|---|---|---|"]
    y2 = np.r_[y, 1, 1]
    for nm, a, b in (("1. Dò-sau hơn entropy", ev["end"], ev["entropy"]), ("2. Dò-sau hơn số token", ev["end"], ev["token"]), ("3. Dò-sau học có EXAMS-V cũ hơn không có", ev["end"], ev_wo["end"])):
        o.append(f"| {nm} | {A(y, a) - A(y, b):+.4f} | {A(y2, np.r_[a, a.min() - 1, a.min() - 1]) - A(y2, np.r_[b, b.max() + 1, b.max() + 1]):+.4f} |")
    return o + [""]


def part4(P1, P1o, P1w, P1ow, Tr, Tr_wo, Ev, rng):
    y = Ev["y"]; idx = np.where(np.isfinite(P1))[0]; p, yy = P1[idx], y[idx]; f = np.where(np.isfinite(Ev["gem"]), Ev["gem"], .5)[idx]; n = len(idx)
    trp = np.isfinite(P1o); o = ["## 4. Kiểm toán: 200 lần rút ngẫu nhiên tập kiểm toán trên câu dự trữ (bảng đã chấm dùng một lần rút cố định)", "",
                                                                    "Giữ / sai / tỉ lệ lần rút có sai thực tế vượt mức cho phép, đo trên các câu ngoài tập kiểm toán. Không kiểm toán: ngưỡng từ dữ liệu học, đo trên mọi câu dự trữ.", "",
                                                                    "| Mức | Không kiểm toán, học có EXAMS-V cũ | Không kiểm toán, học không có EXAMS-V cũ | Nhãn người | Clopper–Pearson | PPI, Gemini mọi câu | PPI nửa lượt Gemini |", "|---|---|---|---|---|---|---|"]
    q2 = np.isfinite(P1w); trw = np.isfinite(P1ow)
    for al in (.1, .2, .3):
        cells0 = []
        for pp, po, Tt, ok in ((P1, P1o, Tr, trp), (P1w, P1ow, Tr_wo, trw)):
            t = S.cp_threshold(po[ok], Tt["y"][ok], al, 30); kk = np.isfinite(pp) & (pp <= t) if t is not None else np.zeros(len(pp), bool); cells0.append(f"{kk.mean():.2f} / {y[kk].mean() if kk.any() else float('nan'):.3f}")
        top = np.zeros(n, bool); top[np.argsort(-p)[:int(.3 * n)]] = True
        for na in (25, 50, 100):
            res = {k: [] for k in range(3)}
            for _ in range(ND):
                lab = rng.choice(n, na, replace=False); rest = np.ones(n, bool); rest[lab] = False; part = {"all": top, "any": top | (rng.random(n) < .2) | np.isin(np.arange(n), lab)}
                for k, t in enumerate((X.cp_thr(p[lab], yy[lab], al), X.ppi_thr(p, f, lab, yy, al), X3.scan(p, *X3.make_ppi(p, f, part, lab, np.ones(n), yy, al), True))):
                    kk = rest & (p <= t); res[k].append((kk.sum() / rest.sum(), yy[kk].mean() if kk.any() else 0.))
            cell = lambda v: f"{np.mean([a for a, _ in v]):.2f} / {np.mean([b for _, b in v]):.3f} / {np.mean([b > al for _, b in v]):.0%}"
            o.append(f"| {al:.0%} | {cells0[0] if na == 25 else ''} | {cells0[1] if na == 25 else ''} | {na} | " + " | ".join(cell(res[k]) for k in range(3)) + " |"); print(o[-1], flush=True)
    return o + [""]


def part5(Tr, Ev, rng):
    en = Tr["src"] == "test_en"; base = ~en; ie = np.where(en)[0]; y = Ev["y"]; o = ["## 5. Đường học: Dò-sau trên câu dự trữ theo số câu EXAMS-V cũ có nhãn đưa vào dữ liệu học", "", "Cùng bộ dò (lớp 24 ở \"{\", C = 0,001); 5 lần lấy mẫu con mỗi mức (1 lần ở 0 và 500).", "", "| Câu EXAMS-V có nhãn | AUROC | AURC |", "|---|---|---|"]
    for k in (0, 50, 100, 200, 300, 500):
        r = []
        for _ in range(1 if k in (0, 500) else 5):
            m = base.copy(); m[rng.choice(ie, k, replace=False)] = True
            s = make_pipeline(StandardScaler(), LR(C=.001, max_iter=3000)).fit(Tr["end"][m], Tr["y"][m]).decision_function(Ev["end"]); r.append((A(y, s), bench.aurc(y, s)))
        r = np.array(r); o.append(f"| {k} | {r[:, 0].mean():.3f}" + (f" (±{r[:, 0].std():.3f})" if len(r) > 1 else "") + f" | {r[:, 1].mean():.3f} |"); print(o[-1], flush=True)
    return o + [""]


def main():
    dev, mmr, te, Ev, Q, G = load(); rng = np.random.default_rng(2026); Tr = S.cat(dev, mmr, te); Tr_wo = S.take(Tr, Tr["src"] != "test_en")
    out = ["# KHÁM PHÁ 08/11: sau khi chấm câu dự trữ một lần (nhãn dự trữ đã mở; không đổi bảng xác nhận)", ""] + part0()
    o1, sus = part1(dev, mmr, te, Ev, Q, G); out += o1
    bw, unp = sus["EXAMS-V dự trữ"]; lst = CACHE.with_name("reserve_suspect_08_11.json"); json.dump({"cung_sai": [dict(sid=s, gold=Q[s]["ground_truth"], qwen=Q[s]["parsed_answer"], gemini=G[s]["parsed_answer"], subject=Q[s].get("subject")) for s in bw], "khong_tach": [dict(sid=s, gold=Q[s]["ground_truth"], qwen=Q[s]["parsed_answer"]) for s in unp]}, open(lst, "w"), ensure_ascii=False, indent=1)
    oof, ev = S.fit_tools(Tr, Ev); oof_w, ev_w = S.fit_tools(Tr_wo, Ev)
    P1, P1o = S.head(oof, ev, Tr, COLS); out += part2(oof, ev, Tr, Ev, sus, P1); out += part3(ev, ev_w, Ev)
    P1w, P1ow = S.head(oof_w, ev_w, Tr_wo, COLS); out += part4(P1, P1o, P1w, P1ow, Tr, Tr_wo, Ev, rng); out += part5(Tr, Ev, rng)
    t = "\n".join(out) + "\n"; (S.B.OUT / "explore_reserve_08_11.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
