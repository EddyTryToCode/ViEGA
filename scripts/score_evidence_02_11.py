"""Experiment 3 of docs/plan_02_11.md: does the probed token hold the figure and the text, and does the answer rest on them? Development data only.
  1. Distance between real and variant states, per layer, against the distance between two questions.
  2. Probes refitted on each variant (5 folds by exam or question). Labels: MMMU-Pro standard uses the error of the vision run; the VMMU ladder uses each condition's own run; masked pages use the page run.
  3. Sensitivity as a tool: how far the state moves when the figure goes, and how far the answer distribution moves when the figure is masked under the same trace. Decision, fixed before the data: at least +0.02 AUROC on top of the free signals on MMMU-Pro with the interval above 0, and not below +0.02 in point estimate on VMMU where the sample is small.
  4. Human difficulty labels of MMMU-Pro against the probes.
  python scripts/score_evidence_02_11.py --difficulty-only   # part 4, no GPU data needed
  python scripts/score_evidence_02_11.py --run               # states_h, states_g -> results/thesis/tables/viega/evidence_02_11.md
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as A
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_prereg_01_11 as P  # noqa: E402
from src.thesis import paths  # noqa: E402

SD = P.ap.PD / "states_h"; SG = P.ap.PD / "states_g"; OUT = paths.TABLES_DIR / "viega" / "evidence_02_11.md"; SHOW = [1, 6, 12, 16, 20, 24, 28, 32, 36]


def difficulty():
    import explore_light_model_01_11 as M
    d = M.D(); Z = np.load(M.C / "layers.npz"); L = np.load(M.C / "linear.npz"); meta = {}
    for i in range(2):
        for r in pq.read_table(hf_hub_download("MMMU/MMMU_Pro", f"standard (10 options)/test-0000{i}-of-00002.parquet", repo_type="dataset"), columns=["id", "topic_difficulty", "img_type"]).to_pylist():
            meta[f"MMMUPro_{r['id']}"] = r
    m = d.ev_m & np.array([s in meta for s in d.sid]); ids = d.sid[m]; y = d.y[m]; diff = np.array([meta[s]["topic_difficulty"] for s in ids]); lv = {x: i for i, x in enumerate(["easy", "medium", "hard"])}; num = np.array([lv.get(str(x).lower(), 1) for x in diff], float)
    img = np.array([str(meta[s]["img_type"])[:60] for s in ids]); fold = d.fold[m]; subj = d.subj[m]
    def oneh(a):
        u = np.unique(a); return np.stack([a == x for x in u], 1).astype(float)
    def cv(X):
        o = np.zeros(len(y))
        for f in range(5):
            o[fold == f] = LogisticRegression(C=1., max_iter=2000).fit(X[fold != f], y[fold != f]).decision_function(X[fold == f])
        return o
    def within(s):
        v, w = [], []
        for x in np.unique(subj):
            i = subj == x
            if 5 <= y[i].sum() <= i.sum() - 5:
                v.append(A(y[i], s[i])); w.append(i.sum())
        return np.average(v, weights=w)
    pre, end, free = Z["0_5"][m], Z["4_2"][m], L["free|1|None|0|0"][m]; o = ["## Nhãn độ khó của người soạn MMMU-Pro", "", "Mức độ: " + ", ".join(f"{k}: {(num == v).sum()} câu, sai {y[num == v].mean():.3f}" for k, v in lv.items()) + ".", "", "| Tín hiệu | AUROC | Trong cùng môn |", "|---|---|---|"]
    for nm, s in (("Nhãn độ khó", cv(num[:, None])), ("Môn", cv(oneh(subj))), ("Loại hình", cv(oneh(img))), ("Độ khó + môn + loại hình", cv(np.column_stack([num, oneh(subj), oneh(img)]))), ("Dò-trước", pre), ("Dò-trước + độ khó + môn + loại hình", cv(np.column_stack([pre, num, oneh(subj), oneh(img)]))), ("Dò-trước + entropy + Dò-sau", cv(np.column_stack([pre, free, end]))), ("Dò-trước + entropy + Dò-sau + độ khó + môn + loại hình", cv(np.column_stack([pre, free, end, num, oneh(subj), oneh(img)])))):
        o.append(f"| {nm} | {A(y, s):.3f} | {within(s):.3f} |")
    return o


def group_fold(sid):
    g = np.unique([P.exam(s) for s in sid], return_inverse=True)[1]; f = np.zeros(len(sid), int)
    for k, (_, va) in enumerate(GroupKFold(5).split(sid, groups=np.random.default_rng(3407).permutation(g.max() + 1)[g])):
        f[va] = k
    return f, g


def read(tag, root=None):
    out = {}
    for p in sorted(((root or SD) / tag).glob("*.npz")):
        z = np.load(p); q = json.loads(str(z["meta"])); out[q["sid"]] = (z["H"][0].astype(np.float32), z["H"][4].astype(np.float32) if z["H"].shape[0] == 5 else None, q["correct"], json.loads(str(z["letters"])), z["H"].shape[0])
    return out


def cvauc(X, y, fold):
    s = np.zeros(len(y))
    for f in range(5):
        s[fold == f] = make_pipeline(StandardScaler(), LogisticRegression(C=.001, max_iter=3000)).fit(X[fold != f], y[fold != f]).decision_function(X[fold == f])
    return A(y, s), s


def effect(a, b, ref):
    mu, sd = ref.mean(0), ref.std(0) + 1e-6; x, w = (a - mu) / sd, (b - mu) / sd; return np.linalg.norm(x - w, axis=1).mean() / np.linalg.norm(((ref - mu) / sd) - np.roll((ref - mu) / sd, 1, 0), axis=1).mean()


def main():
    ag = argparse.ArgumentParser(); m = ag.add_mutually_exclusive_group(required=True); m.add_argument("--difficulty-only", action="store_true"); m.add_argument("--run", action="store_true"); a = ag.parse_args()
    if a.difficulty_only:
        print("\n".join(difficulty())); return
    o = ["# Token có đủ hình và chữ không? (phát triển, không phải kết quả giữ riêng)", ""]
    TF, TO, FO = read("std_TF"), read("std_T"), read("std_F"); ids = sorted(set(TF) & set(TO) & set(FO)); y = np.array([float(not TF[s][2]) for s in ids]); fold, g = group_fold(ids)
    o += [f"## MMMU-Pro bản tách chữ và hình ({len(ids)} câu)", "", "Nhãn: lỗi của lần chạy bản in trong ảnh. Khoảng cách tính theo khoảng cách giữa hai câu.", "", "| Lớp | Bỏ hình: khoảng cách | Bỏ chữ: khoảng cách | AUROC chữ + hình | Chỉ chữ | Chỉ hình |", "|---|---|---|---|---|---|"]; sc = {}
    for L in SHOW:
        li = L - 1; A_, B_, C_ = [np.stack([d[s][0][li] for s in ids]) for d in (TF, TO, FO)]; ra, sa = cvauc(A_, y, fold); rb, sb = cvauc(B_, y, fold); rc, sb2 = cvauc(C_, y, fold); sc[L] = (sa, sb, sb2)
        o.append(f"| {L} | {effect(A_, B_, A_):.2f} | {effect(A_, C_, A_):.2f} | {ra:.3f} | {rb:.3f} | {rc:.3f} |")
    meta = {}
    for i in range(2):
        for r in pq.read_table(hf_hub_download("MMMU/MMMU_Pro", f"standard (10 options)/test-0000{i}-of-00002.parquet", repo_type="dataset"), columns=["id", "img_type"]).to_pylist():
            meta[f"MMMUPro_{r['id']}"] = str(r["img_type"])[:60]
    def decode(Xd, lab, f_):
        hit = np.zeros(len(lab), bool); u_, c_ = np.unique(lab, return_counts=True); keep = np.isin(lab, u_[c_ >= 10])
        for k in range(5):
            t, e = (f_ != k) & keep, (f_ == k) & keep; hit[e] = make_pipeline(StandardScaler(), LogisticRegression(C=.001, max_iter=2000)).fit(Xd[t], lab[t]).predict(Xd[e]) == lab[e]
        return hit[keep].mean(), c_[c_ >= 10].max() / c_[c_ >= 10].sum()
    lab = np.array([meta.get(s, "?") for s in ids]); o += ["", "Đối chứng dương: giải mã loại hình từ trạng thái (độ chính xác).", "", "| Lớp | Chữ + hình | Chữ + hình trắng | Hình + câu lệnh chung | Đoán lớp đông nhất |", "|---|---|---|---|---|"]
    for L in SHOW:
        li = L - 1; v = [decode(np.stack([d[s][0][li] for s in ids]), lab, fold) for d in (TF, TO, FO)]; o.append(f"| {L} | {v[0][0]:.3f} | {v[1][0]:.3f} | {v[2][0]:.3f} | {v[0][1]:.3f} |")
    H_ = {c: read(f"H_{c}") for c in ("C1", "C2", "C3", "C4")}; o += ["", "## Thang biến thể VMMU Phát triển, nhãn của chính điều kiện đó", "", "| Lớp | Chữ + hình cắt | + mô tả | Chữ + mô tả | Chỉ chữ | Bỏ hình: khoảng cách |", "|---|---|---|---|---|---|"]
    for L in SHOW:
        li = L - 1; cell = []; common = sorted(set.intersection(*[set(H_[c]) for c in H_]))
        for c in H_:
            s_ = common; f_, _ = group_fold(s_); cell.append(f"{cvauc(np.stack([H_[c][x][0][li] for x in s_]), np.array([float(not H_[c][x][2]) for x in s_]), f_)[0]:.3f}")
        Ax, Bx = np.stack([H_["C1"][x][0][li] for x in common]), np.stack([H_["C4"][x][0][li] for x in common]); o.append(f"| {L} | {' | '.join(cell)} | {effect(Ax, Bx, Ax):.2f} |")
    vt = {r["sample_id"]: str(r.get("visual_type")) for r in P.data.read_set("H")}; lv = np.array([vt.get(s, "?") for s in common]); fv, _ = group_fold(common); o += ["", "Đối chứng dương: giải mã loại hình VMMU từ trạng thái (độ chính xác).", "", "| Lớp | Chữ + hình cắt | Chỉ chữ | Đoán lớp đông nhất |", "|---|---|---|---|"]
    for L in SHOW:
        li = L - 1; v = [decode(np.stack([H_[c][x][0][li] for x in common]), lv, fv) for c in ("C1", "C4")]; o.append(f"| {L} | {v[0][0]:.3f} | {v[1][0]:.3f} | {v[0][1]:.3f} |")
    if not (SG / "E1__thinking__C0").exists():
        print("\n".join(o + ["", "Trang đề thật: chờ notebook quét lớp."])); return
    C0 = read("E1__thinking__C0", SG); MF, OF, TR = read("H_maskfig"), read("H_onlyfig"), read("H_maskfig_trace"); ci = sorted(set(C0) & set(MF) & set(OF)); y0 = np.array([float(not C0[s][2]) for s in ci]); f0, _ = group_fold(ci)
    o += ["", f"## Trang đề thật, che riêng hình hoặc chỉ giữ hình ({len(ci)} câu VMMU, nhãn của trang thật)", "", "| Lớp | Che hình: khoảng cách | Chỉ giữ hình: khoảng cách | AUROC trang thật | Che hình | Chỉ giữ hình |", "|---|---|---|---|---|---|"]
    for L in SHOW:
        li = L - 1; Ax, Bx, Cx = [np.stack([d[s][0][li] for s in ci]) for d in (C0, MF, OF)]; o.append(f"| {L} | {effect(Ax, Bx, Ax):.2f} | {effect(Ax, Cx, Ax):.2f} | {cvauc(Ax, y0, f0)[0]:.3f} | {cvauc(Bx, y0, f0)[0]:.3f} | {cvauc(Cx, y0, f0)[0]:.3f} |")
    def bootd(s, base, y_, gr, B=2000):
        u = np.unique(gr); pos = {x: np.where(gr == x)[0] for x in u}; r = np.random.default_rng(3407); v = []
        for _ in range(B):
            i = np.concatenate([pos[x] for x in r.choice(u, len(u))])
            if 0 < y_[i].sum() < len(i):
                v.append(A(y_[i], s[i]) - A(y_[i], base[i]))
        return np.percentile(v, [2.5, 97.5])
    def stack(X, y_, f_):
        s = np.zeros(len(y_))
        for k in range(5):
            s[f_ == k] = LogisticRegression(C=1., max_iter=2000).fit(X[f_ != k], y_[f_ != k]).decision_function(X[f_ == k])
        return s
    li = 27; A_, B_ = [np.stack([d[s][0][li] for s in ids]) for d in (TF, TO)]; dist = np.linalg.norm((A_ - A_.mean(0)) / (A_.std(0) + 1e-6) - (B_ - A_.mean(0)) / (A_.std(0) + 1e-6), axis=1); sa = sc[28][0]; base = stack(sa[:, None], y, fold); added = stack(np.column_stack([sa, dist]), y, fold); c = bootd(added, base, y, g)
    o += ["", "## Độ nhạy với hình như một công cụ", "", f"MMMU-Pro, lớp 28, thêm khoảng cách khi bỏ hình vào bộ dò: {A(y, base):.3f} → {A(y, added):.3f}, hiệu {A(y, added) - A(y, base):+.3f} [{c[0]:+.3f}; {c[1]:+.3f}]; một mình {A(y, dist):.3f}."]
    tr = sorted(set(C0) & set(TR)); yt = np.array([float(not C0[s][2]) for s in tr]); ft, gt = group_fold(tr)
    if len(tr) > 40:
        tv = np.array([.5 * sum(abs(C0[s][3].get(k, 0) - TR[s][3].get(k, 0)) for k in C0[s][3]) for s in tr]); ed = np.linalg.norm(np.stack([C0[s][1][15] for s in tr]) - np.stack([TR[s][1][15] for s in tr]), axis=1); be = cvauc(np.stack([C0[s][1][15] for s in tr]), yt, ft)[1]; fx = stack(np.column_stack([be, tv, ed]), yt, ft); bb = stack(be[:, None], yt, ft); c = bootd(fx, bb, yt, gt); same = np.array([max(C0[s][3], key=C0[s][3].get) == max(TR[s][3], key=TR[s][3].get) for s in tr])
        o += [f"VMMU, cùng lời giải, che hình ({len(tr)} câu): đáp án giữ nguyên ở {same.mean():.3f}; sai khi giữ nguyên {yt[same].mean():.3f}, sai khi đổi {yt[~same].mean() if (~same).any() else float('nan'):.3f}. Thay đổi phân phối đáp án một mình {A(yt, tv):.3f}; cộng vào Dò-sau {A(yt, bb):.3f} → {A(yt, fx):.3f}, hiệu {A(yt, fx) - A(yt, bb):+.3f} [{c[0]:+.3f}; {c[1]:+.3f}]."]
    o += [""] + difficulty(); OUT.write_text("\n".join(o) + "\n", encoding="utf-8"); print("\n".join(o))


if __name__ == "__main__":
    main()
