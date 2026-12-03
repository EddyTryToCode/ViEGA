"""Đối chiếu số liệu khóa luận ngày 26/11: tính lại từ dữ liệu gốc những con số chưa có bảng nguồn riêng.
Chỉ đọc kết quả đã lưu, không học lại mô hình nào ngoài phép so chia theo câu và theo đề (tùy chọn --states).
python scripts/audit_26_11.py [--states] -> results/thesis/tables/viega/audit_26_11.md
"""
import argparse
import glob
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import roc_auc_score as A

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R), str(R / "src")]
from thesis import bench  # noqa: E402

V = R / "results/thesis/viega"


def jl(p):
    return {json.loads(x)["sample_id"]: json.loads(x) for x in open(p)}


def ok(r):
    return bool(r.get("is_correct"))


def main():
    ag = argparse.ArgumentParser(); ag.add_argument("--states", action="store_true"); a = ag.parse_args()
    o = ["# Đối chiếu số liệu khóa luận (26/11), tính lại từ dữ liệu gốc", ""]

    # A. full VMMU baseline run
    b = jl(R / "results/w3_qwen3vl_baseline_thinking/predictions.jsonl"); n = len(b)
    c = np.array([ok(r) for r in b.values()]); t = np.array([r.get("completion_tokens") or 0 for r in b.values()]); ex = t >= 12000
    o += ["## A. Lần chạy đủ 2.548 câu VMMU (results/w3_qwen3vl_baseline_thinking)", "",
          f"- {n} câu, đúng {c.sum()} = {c.mean():.4f}; sai {(~c).sum()}.",
          f"- Dùng hết 12.000 token: {ex.sum()} lời giải = {ex.mean():.1%}; đúng {c[ex].mean():.1%} so với {c[~ex].mean():.1%} ở {(~ex).sum()} lời giải còn lại.",
          f"- Chiếm {(~c & ex).sum()} trong {(~c).sum()} câu sai = {(~c & ex).sum() / (~c).sum():.1%}; chiếm {t[ex].sum() / t.sum():.1%} tổng token.", ""]

    # B. input-variant ladder and interventions on the 210 development items
    L = lambda p: {s: ok(r) for s, r in jl(p).items()}  # noqa: E731
    c0 = L(R / "results/thesis/runs/E1/thinking/C0/predictions.jsonl"); w3 = {s: ok(b[s]) for s in c0 if s in b}
    o += ["## B. Khảo sát lỗi ban đầu, 210 câu tập phát triển (results/thesis/runs/E1)", "",
          f"- Chạy gốc {np.mean(list(w3.values())):.1%}, chạy lại cùng cấu hình nhiệt độ 0 {np.mean([c0[s] for s in w3]):.1%}; đổi kết quả {sum(w3[s] != c0[s] for s in w3)}/{len(w3)} câu.", "",
          "| Biến thể | Câu | Đúng | Hơn / kém lần chạy lại | McNemar p | Hiệu, điểm |", "|---|---|---|---|---|---|"]
    names = {"C1__human": "Ảnh + chữ của đề do người gõ", "C2__human": "Ảnh + chữ + mô tả hình", "C3__human": "Chữ + mô tả hình, không ảnh", "C4__human": "Chỉ chữ, không ảnh"}
    for k, nm in names.items():
        x = L(R / f"results/thesis/runs/E1/thinking/{k}/predictions.jsonl"); ids = [s for s in c0 if s in x]
        u = sum(x[s] and not c0[s] for s in ids); d = sum(c0[s] and not x[s] for s in ids)
        o.append(f"| {nm} | {len(ids)} | {np.mean([x[s] for s in ids]):.1%} | +{u}/−{d} | {binomtest(u, u + d).pvalue:.3f} | {100 * (np.mean([x[s] for s in ids]) - np.mean([c0[s] for s in ids])):+.1f} |")
    ps = {"I1": (6, 5), "I2": (12, 5), "I3": (15, 5), "I4": (14, 5), "I5": (16, 7)}  # interventions_i134.md, so với chạy lại
    p = {k: binomtest(u, u + d).pvalue for k, (u, d) in ps.items()}; srt = sorted(p.items(), key=lambda z: z[1]); hp, prev = {}, 0
    for i, (k, v) in enumerate(srt):
        prev = max(prev, min(1, (len(srt) - i) * v)); hp[k] = prev
    o += ["", "Holm trên năm cách sửa so với chạy lại (số +/− lấy từ interventions_i134.md): " + ", ".join(f"{k} p = {p[k]:.3f}, p Holm = {hp[k]:.3f}" for k in ps), ""]

    import csv
    rows = list(csv.DictReader(open(R / "results/thesis/labels/annotation_final_v2.csv", encoding="utf-8-sig")))
    prim = [r for r in rows if r["in_primary"] == "True"]; exc = [r for r in rows if r["in_primary"] != "True"]
    cnt = lambda rs, k: {v: sum(r[k] == v for r in rs) for v in sorted({r[k] for r in rs})}  # noqa: E731
    o += [f"Nhãn loại lỗi (results/thesis/labels/annotation_final_v2.csv): {len(rows)} câu, {len(prim)} vào phân tích chính, {len(exc)} bị loại.",
          f"- Họ lỗi trong phân tích chính: {cnt(prim, 'family')}; nhãn chính: {cnt(prim, 'primary_failure')}.",
          f"- Bị loại theo nhãn chính: {cnt(exc, 'primary_failure')}; theo trạng thái đáp án: {cnt(exc, 'gt_status')}; theo người duyệt: {cnt(exc, 'review_item')}.", ""]

    # C. benchmark 1.0 scores
    z = np.load(V / "final_bench_v1_0_scores.npz", allow_pickle=True); sid, st, y = z["sid"], z["set"], z["y"]
    order = json.load(open(V / "mm_order_08_11.json")); m917 = np.isin(sid, order)
    T = ["tool_pre", "tool_entropy", "tool_text", "tool_end", "tool_self"]; X = {k: z[k][m917] for k in T}; fin = np.all([np.isfinite(X[k]) for k in T], 0)
    rs = {(i[5:], j[5:]): spearmanr(X[i][fin], X[j][fin])[0] for i, j in itertools.combinations(T, 2)}
    o += ["## C. Bộ chuẩn 1.0 (final_bench_v1_0_scores.npz)", "",
          f"- Tương quan hạng giữa điểm năm công cụ trên {fin.sum()} câu Chấm: từ {min(rs.values()):.2f} đến {max(rs.values()):.2f}. " + "; ".join(f"{a_}–{b_} {v:.2f}" for (a_, b_), v in rs.items()) + "."]
    m2 = np.isin(st, ["VMMU", "EXAMS-V"]) & np.isfinite(z["P1"]); yy = y[m2]
    cap = lambda s: yy[np.argsort(-s, kind="mergesort")[: int(.3 * len(yy))]].sum() / yy.sum()  # noqa: E731
    o.append(f"- Ngân sách kiểm 30% trên {m2.sum()} câu, tỉ lệ câu sai nằm trong 30% rủi ro nhất: tác tử 1.0 {cap(z['P1'][m2]):.1%}, Dò-sau {cap(z['tool_end'][m2]):.1%}, entropy {cap(z['tool_entropy'][m2]):.1%}, ngẫu nhiên 30%.")
    dt = (st == "VMMU") & np.array([s.startswith("DrivingTest") for s in sid]); sp = bench.load_split()
    o.append(f"- Lái xe: {dt.sum()} câu trong phần Chấm, Dò-sau AUROC {A(y[dt], z['tool_end'][dt]):.3f}; số câu Lái xe ở Học/Chọn: {sum(1 for k, v in sp.items() if k.startswith('DrivingTest') and v in ('train', 'val'))}.")
    ex_ = [s for s, v in sp.items() if v == "test_vi"]
    o.append(f"- VMMU Chấm: {len(ex_)} câu thuộc {len({bench.exam(s) for s in ex_})} đề; Lái xe chiếm {dt.sum() / (st == 'VMMU').sum():.1%}.")

    # D. random errors via the second solution
    import score_sc_10_11 as O
    d2 = {}
    for f in sorted(glob.glob(str(R / "results/thesis/runs/E22/thinking/SC2/predictions*.jsonl"))):
        d2.update(O.load(f))
    mv = np.where(st == "VMMU")[0]; thr = np.quantile(z["P1"][mv], .7); w = [i for i in mv if y[i] == 1]
    fx = [i for i in w if d2[sid[i]].get("is_correct")]; sy = [i for i in w if not d2[sid[i]].get("is_correct")]
    top = lambda q: np.mean([z["P1"][i] > thr for i in q])  # noqa: E731
    o += [f"- VMMU Chấm, sai thật theo nhãn 1.0: {len(w)} câu; lời giải thứ hai đúng ở {len(fx)} câu ({len(fx) / len(w):.0%}). Tỉ lệ nằm trong 30% rủi ro nhất: {top(fx):.0%} (giải lại đúng) so với {top(sy):.0%} (giải lại vẫn sai).", ""]

    # E. EXAMS-V keys and chemistry
    import pyarrow.parquet as pq
    a1 = {m["id"]: m["key"] for m in json.load(open(V / "cache_02_11/exams_v_meta.json"))}
    tb = pq.read_table(V / "exams_v_full/full_vqa-00001-of-00002.parquet", columns=["ID", "ground_truth"]).to_pydict(); a2 = dict(zip(tb["ID"], tb["ground_truth"]))
    com = set(a1) & set(a2)
    o += ["## D. Đáp án chuẩn EXAMS-V", "", f"- Hai lần tải (cache_02_11/exams_v_meta.json và exams_v_full, ngày 07/11): {len(a1)} và {len(a2)} câu, chung {len(com)}, trùng đáp án {sum(a1[k] == a2[k] for k in com)}."]
    v1 = np.load(V / "final_v1_scores.npz", allow_pickle=True); res = set(json.load(open(V / "reserve_order_07_11.json")))
    y0 = dict(zip(v1["sid"], v1["y"])); yf = dict(zip(v1["sid"], v1["yfix"])); kf = dict(zip(v1["sid"], v1["keepfix"]))
    y1 = dict(zip(sid, y)); ch = [s for s in res if "Chemistry" in s]; rr = [s for s in res if s in y1]
    o += [f"- Môn Hóa của tập dự trữ, {len(ch)} câu: Qwen bị tính sai {np.mean([y0[s] for s in ch]):.1%} theo đáp án gốc, {np.mean([y1[s] for s in ch]):.1%} theo nhãn sau kiểm mù (bản 1.0), {np.mean([yf[s] for s in ch]):.1%} theo quy tắc thay thế.",
          f"- Cả tập dự trữ, {len(rr)} câu: {np.mean([y0[s] for s in rr]):.1%} theo đáp án gốc, {np.mean([y1[s] for s in rr]):.1%} theo nhãn 1.0; quy tắc thay thế trên {sum(bool(kf[s]) for s in rr)} câu giữ lại {np.mean([yf[s] for s in rr if kf[s]]):.1%}."]
    au = json.load(open(V / "label_audit_mmmu_12_11.json")); Lm = au if isinstance(au, list) else next(v for v in au.values() if isinstance(v, list))
    fix = {x["sid"] for x in Lm if x.get("ket_luan") == "ĐÁP ÁN CHUẨN SAI" and x.get("tu_tin") in ("HIGH", "MEDIUM")}; drop = {x["sid"] for x in Lm if "HỎNG" in x.get("ket_luan", "")}
    P = z["P1"]; ms = {k: (st == k) & np.isfinite(P) for k in ("VMMU", "EXAMS-V", "MMMU-Pro")}
    tg = {.1: ((.45, .037), (.67, .050), (.24, .076)), .2: ((.72, .127), (.89, .105), (.48, .208)), .3: ((.88, .179), (.98, .147), (.71, .347))}  # final_bench_v1_0.md, Bảng 4
    keep = ms["MMMU-Pro"] & ~np.isin(sid, list(drop)); yc = y.copy(); yc[np.isin(sid, list(fix))] = 0; cells = []
    for al, g in tg.items():
        hit = set()
        for t_ in np.unique(P[np.isfinite(P)]):
            if all(round((ms[k] & (P <= t_)).sum() / ms[k].sum(), 2) == kf_ and round(y[ms[k] & (P <= t_)].mean(), 3) == e_ for k, (kf_, e_) in zip(ms, g)):
                hit.add(round(float(yc[keep & (P <= t_)].mean()), 3))
        cells.append(f"mức {al:.0%}: " + ", ".join(f"{h:.3f}" for h in sorted(hit)))
    o += [f"- Kiểm mù 24 câu MMMU-Pro: sửa {len(fix)}, bỏ {len(drop)}. Sai thực tế sau khi sửa, ở ngưỡng tái tạo đúng Bảng 4: " + "; ".join(cells) + ".", ""]

    # F. Gemma vs Gemini on the same items
    G = jl(V / "test_02_11/gemma_first200.jsonl"); GM = jl(R / "results/frontier/gemini-3.8-flash/predictions.jsonl")
    an = lambda r: (r.get("parsed_answer") or "").strip()  # noqa: E731
    gv = [s for s in G if sp.get(s) == "test_vi"]; gc = [s for s in gv if an(G[s])]
    o += ["## E. Gemma 4 trên các câu VMMU bất định nhất (test_02_11/gemma_first200.jsonl)", "",
          f"- {len(gv)} câu VMMU, Gemma chốt được {len(gc)}; trên đúng {len(gc)} câu này Gemma đúng {np.mean([ok(G[s]) for s in gc]):.1%}, Gemini {np.mean([ok(GM[s]) for s in gc]):.1%}; Gemini trên cả {len(gv)} câu {np.mean([ok(GM[s]) for s in gv]):.1%}.", ""]

    # G. optional: item vs exam split for Dò-sau, layer 24, on the training part
    if a.states:
        import score_prereg_01_11 as Pp
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GroupKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        Xs, Ys, Ss, Rs = [], [], [], []
        for f in sorted(x for x in (Pp.ap.PD / "states_g").glob("*/*.npz") if not x.name.endswith(".tmp.npz")):
            q = np.load(f); mt = json.loads(str(q["meta"]))
            if sp.get(mt["sid"]) == "train":
                Xs.append(np.asarray(q["H"][4, 23], np.float32)); Ys.append(0 if mt["correct"] else 1); Ss.append(mt["sid"]); Rs.append(mt["run"].split("/")[0])
        Xs, Ys, Ss = np.array(Xs), np.array(Ys), np.array(Ss); vm = np.isin(np.array(Rs), ["E1", "E3", "E12", "H", "T"])

        def cv(gr):
            sc = np.zeros(len(Ys)); gi = np.unique(gr, return_inverse=True)[1]; gi = np.random.default_rng(3407).permutation(gi.max() + 1)[gi]
            for tr, te in GroupKFold(5).split(Xs, Ys, gi):
                sc[te] = make_pipeline(StandardScaler(), LogisticRegression(C=.001, max_iter=3000)).fit(Xs[tr], Ys[tr]).decision_function(Xs[te])
            return A(Ys[vm], sc[vm])
        o += ["## F. Chia theo câu so với chia theo đề, Dò-sau lớp 24, phần Học", "", f"- {len(Ys)} lời giải, VMMU {vm.sum()}: AUROC VMMU {cv(np.array([bench.exam(s) for s in Ss])):.3f} khi chia theo đề, {cv(Ss):.3f} khi chia theo câu.", ""]

    t_ = "\n".join(o) + "\n"; (R / "results/thesis/tables/viega/audit_26_11.md").write_text(t_, encoding="utf-8"); print(t_)


if __name__ == "__main__":
    main()
