"""Benchmark 1.0 (08/11/2026): every method that passed its test, one pipeline, one set of tables.
Learn: Học + Chọn, the split locked on 02/11 (train, train_x, train_extra, val; the head stacks on train + val).
Score: every labelled item never used for learning, one pipeline for all:
  VMMU 417 (Vietnamese); EXAMS-V 1,195 = 500 of the 02/11 test + 695 reserve (English); MMMU-Pro 500 (English, secondary: exposed in earlier probes).
Two label versions: the official keys, and fixed keys (suspect key = Qwen and Gemini give the same answer, of the key's shape, against the key:
counted as Qwen right, Gemini right; answers written in the wrong shape dropped). Labels of every set are open, so this is a descriptive summary;
the confirmatory results stay in benchmark_test_02_11.md and reserve_07_11.md.
python scripts/final_v1_08_11.py <cache.pkl from explore_reserve_08_11.py> -> results/thesis/tables/viega/final_v1_08_11.md (+ final_v1_scores.npz)
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression as LR

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_reserve_08_11 as E  # noqa: E402

S, A, logit, bench = E.S, E.A, E.logit, E.bench; ce = E.ce
NO_READ = ["pre", "entropy", "text"]; ONE_READ = NO_READ + ["end", "self"]; NB = 2000


def main():
    dev, mmr, te, Ev, Q, G = E.load(); G19 = E.jl(R / "results/thesis/runs/E19/gemini_flash/C0/predictions.jsonl"); nz, form = E.nz, E.form
    vi, en = te["src"] == "test_vi", te["src"] == "test_en"; old = S.take(te, en)
    old["gem"] = np.array([float(nz(Q[s]) != nz(G19[s])) if s in G19 and nz(Q[s]) and nz(G19[s]) else np.nan for s in old["sid"]]); old["gw"] = np.array([float(S.P.wr(G19[s])) if s in G19 else np.nan for s in old["sid"]])
    parts = [("VMMU", S.take(te, vi), "02/11"), ("EXAMS-V", old, "02/11"), ("EXAMS-V", Ev, "dự trữ"), ("MMMU-Pro", mmr, "02/11")]
    EV = S.cat(*[p for _, p, _ in parts]); setn = np.concatenate([[n] * len(p["y"]) for n, p, _ in parts]); sub = np.concatenate([[f"{n} {t}"] * len(p["y"]) for n, p, t in parts])
    y, gem, gw = EV["y"], EV["gem"], EV["gw"]; gid = np.unique(EV["group"], return_inverse=True)[1]; n = len(y)
    # ---------------- labels
    own = setn != "EXAMS-V"; flag = np.isfinite(gem) & (gem == 0) & (y == 1)
    bad = np.array([form(nz(Q[s])) != form(nz({"parsed_answer": Q[s]["ground_truth"]})) for s in EV["sid"]]); bad[setn == "MMMU-Pro"] = False; flag &= ~bad
    yfix, gwfix, keepfix = np.where(flag, 0., y), np.where(flag, 0., gw), ~bad
    LAB = {"Đáp án chuẩn": (np.ones(n, bool), y, gw), "Đáp án đã sửa": (keepfix, yfix, gwfix)}
    # ---------------- scores, one pipeline
    oof, ev = S.fit_tools(dev, EV); P0, _ = S.head(oof, ev, dev, NO_READ); P1, P1o = S.head(oof, ev, dev, ONE_READ); PG, _ = S.head(oof, ev, dev, ONE_READ + ["gem"])
    dflag = np.isfinite(dev["gem"]) & (dev["gem"] == 0) & (dev["y"] == 1); devc = dict(dev, y=np.where(dflag, 0., dev["y"])); oofc, evc = S.fit_tools(devc, EV); P1c, _ = S.head(oofc, evc, devc, ONE_READ)
    M = {"Số token": (ev["token"], None), "Entropy kiểu DeepConf": (ev["entropy"], None), "Dò-trước, lớp 24": (ev["pre"], None), "Chữ của lời giải": (ev["text"], None),
         "Tự chấm kèm lời giải": (ev["self"], None), "Dò-sau, lớp 24": (ev["end"], None), "Tác tử, không đọc lại": (logit(P0), P0), "**Tác tử 1.0, một lượt đọc**": (logit(P1), P1),
         "Dò-sau, học trên nhãn đã sửa (khám phá)": (evc["end"], None), "Tác tử, học trên nhãn đã sửa (khám phá)": (logit(P1c), P1c),
         "Tham chiếu ngoài: Gemini khác Qwen": (gem, None), "Tham chiếu ngoài: tác tử + Gemini, kiểm mọi câu": (logit(PG), PG)}
    np.savez_compressed(R / "results/thesis/viega/final_v1_scores.npz", sid=EV["sid"], set=setn, sub=sub, y=y, yfix=yfix, keepfix=keepfix, flag=flag, gw=gw, **{k: v for k, v in ev.items()}, P0=P0, P1=P1, PG=PG, P1c=P1c, end_clean=evc["end"])
    o = ["# Bộ chuẩn 1.0: mọi phương pháp, một đường chạy (08/11/2026)", "", "Học trên \\PhanHoc{} + \\PhanChon{} (bảng chia khóa 02/11). Chấm trên mọi câu chưa dùng để học: VMMU 417 câu (tiếng Việt), EXAMS-V 1.195 câu (500 câu \\PhanCham{} 02/11 + 695 câu dự trữ, tiếng Anh), MMMU-Pro 500 câu (tiếng Anh, phụ). Nhãn mọi bộ đã mở: bảng này là tổng hợp mô tả; kết quả xác nhận vẫn là benchmark_test_02_11.md và reserve_07_11.md.".replace("\\PhanHoc{}", "Học").replace("\\PhanChon{}", "Chọn").replace("\\PhanCham{}", "Chấm"), "",
         f"Câu nghi đáp án sai (Qwen và Gemini cùng một đáp án khác đáp án chuẩn): " + ", ".join(f"{k} {int(flag[sub == k].sum())}/{int(y[sub == k].sum())}" for k in dict.fromkeys(sub)) + f"; câu Qwen viết sai dạng đáp án: {int(bad.sum())}.", ""]
    # sanity: same pipeline as the locked 02/11 scoring?
    z = np.load(R / "results/thesis/viega/cache_02_11/scores_Test.npz"); zs = np.r_[te["sid"], mmr["sid"]]; pos = {s: i for i, s in enumerate(EV["sid"])}; ix = np.array([pos[s] for s in zs])
    o += ["Kiểm tra tái lập trên 1.417 câu của lần chấm 02/11 (tương quan Pearson giữa điểm chạy lại và điểm đã lưu): " + ", ".join(f"{k} {np.corrcoef(ev[k][ix], z[k])[0, 1]:.4f}" for k in ("token", "entropy", "pre", "text", "self", "end") if np.isfinite(z[k]).all() and np.isfinite(ev[k][ix]).all()) + f", tác tử {np.corrcoef(P1[ix][np.isfinite(z['P1'])], z['P1'][np.isfinite(z['P1'])])[0, 1]:.4f}.", ""]
    main_m = np.isin(setn, ["VMMU", "EXAMS-V"])
    for lab, (keep, yy, _) in LAB.items():
        o += [f"## Bảng 1{'a' if lab == 'Đáp án chuẩn' else 'b'}. Tự đánh giá, nhãn: {lab}", "", f"Gộp chính = VMMU + EXAMS-V ({int((main_m & keep).sum())} câu, Qwen sai {yy[main_m & keep].mean():.3f}). KTC 95% lấy mẫu lại theo đề (VMMU) hoặc theo câu, {NB} lần.", "",
              "| Phương pháp | VMMU | EXAMS-V 02/11 | EXAMS-V dự trữ | MMMU-Pro (phụ) | Gộp chính: AUROC [KTC 95%] | Hiệu với Dò-sau [KTC 95%] | AURC | Đúng khi giữ 50 / 70 / 90% | ECE / NLL |", "|---|---|---|---|---|---|---|---|---|---|"]
        q0 = np.where(main_m & keep)[0]; ref = M["Dò-sau, lớp 24"][0]
        for nm, (s, p) in M.items():
            fin = np.isfinite(s); q = q0[fin[q0]]; cells = []
            for k in ("VMMU 02/11", "EXAMS-V 02/11", "EXAMS-V dự trữ", "MMMU-Pro 02/11"):
                m = (sub == k) & keep & fin; cells.append(f"{A(yy[m], s[m]):.3f}" if m.sum() > 30 and len(np.unique(yy[m])) > 1 else "--")
            c, _ = bench.boot_diff(lambda i: A(yy[q[i]], s[q[i]]), gid[q], NB); r = bench.metrics(yy[q], s[q], p[q] if p is not None else None)
            if nm.startswith("Dò-sau, lớp 24"):
                dcell = "0"
            else:
                qq = q[np.isfinite(ref[q])]; cd, _ = bench.boot_diff(lambda i: A(yy[qq[i]], s[qq[i]]) - A(yy[qq[i]], ref[qq[i]]), gid[qq], NB); dcell = f"{A(yy[qq], s[qq]) - A(yy[qq], ref[qq]):+.3f} [{cd[0]:+.3f}; {cd[1]:+.3f}]"
            o.append(f"| {nm} | " + " | ".join(cells) + f" | {r['auroc']:.3f} [{c[0]:.3f}; {c[1]:.3f}] | {dcell} | {r['aurc']:.3f} | {r['acc@50']:.3f} / {r['acc@70']:.3f} / {r['acc@90']:.3f} | " + (f"{r['ece']:.3f} / {r['nll']:.3f}" if p is not None else "--") + " |")
            print(o[-1], flush=True)
        o.append("")
    # ---------------- actions
    rng = np.random.default_rng(2026)
    o += ["## Bảng 2. Hành động của tác tử 1.0: chuyển k% câu rủi ro nhất sang Gemini (độ chính xác cuối; ngẫu nhiên = trung bình 200 lần chọn)", "",
          "| Nhãn | Bộ | Câu | Qwen | Gemini | Chuyển 10%: tác tử / ngẫu nhiên | 30% | 50% | Kiểm 30% theo độ bất định, hiệu NLL so với ngẫu nhiên: bộ gộp khóa / hiệu chỉnh lại bằng 50 nhãn |", "|---|---|---|---|---|---|---|---|---|"]
    for lab, (keep, yy, gg) in LAB.items():
        for k in ("VMMU", "EXAMS-V", "MMMU-Pro"):
            q = np.where((setn == k) & keep & np.isfinite(gg) & np.isfinite(P1) & np.isfinite(PG))[0]; nq = len(q); cells = []
            for b in (.1, .3, .5):
                kk = int(b * nq); route = lambda risk: 1 - np.where(np.isin(np.arange(nq), np.argsort(-risk)[:kk]), gg[q], yy[q]).mean(); rnd = np.mean([route(rng.random(nq)) for _ in range(200)]); cells.append(f"{route(P1[q]):.3f} / {rnd:.3f}")
            def nlltest(b_, f_, yq):
                kk = int(.3 * len(yq)); on = np.zeros(len(yq), bool); on[np.argsort(np.abs(b_ - .5))[:kk]] = True; return (ce(yq, np.where(on, f_, b_)) - (.7 * ce(yq, b_) + .3 * ce(yq, f_))).mean()
            locked = nlltest(P1[q], PG[q], yy[q]); rec = []
            for _ in range(200):
                lab_i = rng.choice(nq, 50, replace=False); rest = np.setdiff1d(np.arange(nq), lab_i); yl = yy[q][lab_i]
                if yl.sum() < 2 or yl.sum() > 48:
                    continue
                Xg = np.column_stack([logit(P1[q]), gem[q]]); Xp = logit(P1[q])[:, None]
                pg_ = LR(max_iter=2000).fit(Xg[lab_i], yl).predict_proba(Xg[rest])[:, 1]; p1_ = LR(max_iter=2000).fit(Xp[lab_i], yl).predict_proba(Xp[rest])[:, 1]; rec.append(nlltest(p1_, pg_, yy[q][rest]))
            o.append(f"| {lab} | {k} | {nq} | {1 - yy[q].mean():.3f} | {1 - gg[q].mean():.3f} | " + " | ".join(cells) + f" | {locked:+.4f} / {np.mean(rec):+.4f} (thắng ngẫu nhiên {np.mean(np.array(rec) < 0):.0%} lần) |"); print(o[-1], flush=True)
    # ---------------- guarantee
    trp = np.isfinite(P1o); thr = {al: S.cp_threshold(P1o[trp], dev["y"][trp], al, 30) for al in (.1, .2, .3)}
    o += ["", "## Bảng 3. Từ chối có bảo đảm (ngưỡng Clopper–Pearson 95% từ điểm chéo của Học + Chọn, không chấm tay): giữ / sai thực tế", "", "| Nhãn | Bộ | Mức 10% | 20% | 30% |", "|---|---|---|---|---|"]
    for lab, (keep, yy, _) in LAB.items():
        for k in ("VMMU 02/11", "EXAMS-V 02/11", "EXAMS-V dự trữ", "MMMU-Pro 02/11"):
            m = (sub == k) & keep & np.isfinite(P1); cells = []
            for al, t in thr.items():
                kk = m & (P1 <= t) if t is not None else np.zeros(n, bool); cells.append(f"{kk.sum() / m.sum():.2f} / {yy[kk].mean() if kk.any() else float('nan'):.3f}" + (" ⚠" if kk.any() and yy[kk].mean() > al else ""))
            o.append(f"| {lab} | {k} | " + " | ".join(cells) + " |")
    t = "\n".join(o) + "\n"; (S.B.OUT / "final_v1_08_11.md").write_text(t, encoding="utf-8"); print(t)


if __name__ == "__main__":
    main()
