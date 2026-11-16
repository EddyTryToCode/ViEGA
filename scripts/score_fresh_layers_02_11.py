"""Experiment 4 of docs/plan_02_11.md: is the chosen pre-thinking layer also fine on VMMU items that chose nothing? Scored once. Written before the layer is chosen.
Data: the 748 unused VMMU items with even sha256(ID); pre-thinking states already stored at 8 layers; labels of the baseline run. Earlier these items were only read with a frozen probe (plan_d_relope_eval.md); no model was fitted on them and nothing was chosen from them.
Fit: 5 folds by exam; each fold is scored by probes fitted on all development questions minus every item of that fold's exams.
Check: for every stored layer in the joint set, the 90% interval of AUROC(layer) - AUROC(chosen), resampling exams, lies inside +-0.02.
Controls: subject base rate, thinking-free shuffled labels 5 times.
  python scripts/score_fresh_layers_02_11.py --dry-run   # odd-sha items as pseudo test, code path only
  python scripts/score_fresh_layers_02_11.py --run       # ONCE -> results/thesis/tables/viega/prereg_02_11_layers.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as A
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_light_model_01_11 as M  # noqa: E402
from src.thesis import data, paths  # noqa: E402

P = M.P; OUT = paths.TABLES_DIR / "viega" / "prereg_02_11_layers.md"; CHOICE = OUT.with_name("layer_choice_02_11.json"); LAY = [6, 12, 16, 20, 24, 28, 32, 36]; d = M.D(); te = None; FOLD = None; Xte = None


def job(a):
    li, f, shuf = a; hide = set(te["exam"][FOLD == f]); tr = np.where((d.src != "E11") & ~np.isin(d.group, list(hide)))[0]; y = d.y[tr].copy()
    if shuf is not None:
        y = np.random.default_rng(shuf * 10 + f).permutation(y)
    return li, f, shuf, make_pipeline(StandardScaler(), LogisticRegression(C=.001, max_iter=3000)).fit(np.asarray(d.H[tr, 0, li], np.float32), y).decision_function(Xte[FOLD == f, li])


def main():
    global te, FOLD, Xte
    ag = argparse.ArgumentParser(); m = ag.add_mutually_exclusive_group(required=True); m.add_argument("--dry-run", action="store_true"); m.add_argument("--run", action="store_true"); a = ag.parse_args()
    if a.run:
        assert not OUT.exists(), "scored already"; choice = json.load(open(CHOICE))["trước khi nghĩ"]; chosen, joint = choice["chosen"], [x for x in choice["joint"] if x in LAY]; assert chosen in LAY, f"layer {chosen} is not stored; read it first (plan section 9)"
    else:
        chosen, joint = 28, [24, 28, 32, 36]
    rows = [json.loads(l) for l in open(paths.BASELINE_THINKING_PREDICTIONS)]; used = {r["sample_id"] for k in "HXTF" for r in data.read_set(k)}; want = 0 if a.run else 1
    ids = [(r["sample_id"], r) for r in rows if r["sample_id"] not in used and int(hashlib.sha256(r["sample_id"].encode()).hexdigest(), 16) % 2 == want]
    Xte = np.zeros((len(ids), 8, 4096), np.float32)
    for i, (s, _) in enumerate(ids):
        Xte[i] = np.load(P.ap.PD / "states_vmmu_pre/BASE__thinking__C0" / f"{s}.npz")["H"][0].astype(np.float32)
    y = np.array([float(not data.as_bool(r["is_correct"])) for _, r in ids]); ex = np.array([P.exam(s) for s, _ in ids]); subj = np.array([str(r.get("subject")) for _, r in ids]); te = dict(exam=ex); gid = np.unique(ex, return_inverse=True)[1]; FOLD = np.zeros(len(y), int)
    for f, (_, va) in enumerate(GroupKFold(5).split(y, groups=np.random.default_rng(3407).permutation(gid.max() + 1)[gid])):
        FOLD[va] = f
    S = {li: np.zeros(len(y)) for li in range(8)}; Sh = {k: np.zeros(len(y)) for k in range(5)}
    with mp.get_context("fork").Pool(7) as pool:
        for li, f, shuf, s in pool.imap_unordered(job, [(li, f, None) for li in range(8) for f in range(5)] + [(LAY.index(chosen), f, k) for k in range(5) for f in range(5)]):
            (S[li] if shuf is None else Sh[shuf])[FOLD == f] = s
    base = S[LAY.index(chosen)]; u = np.unique(gid); pos = {x: np.where(gid == x)[0] for x in u}; r = np.random.default_rng(3407); idx = [np.concatenate([pos[x] for x in r.choice(u, len(u))]) for _ in range(3000)]
    o = ["# Lớp đã chọn trên câu VMMU chưa dùng để chọn gì (chấm một lần)" if a.run else "# CHẠY THỬ MÃ: câu sha256 lẻ giả làm tập kiểm tra. Không phải kết quả.", "", f"{len(y)} câu, {len(u)} đề, sai {y.mean():.3f}. Lớp đã chọn {chosen}. Mỗi phần học loại mọi câu cùng đề.", "", "| Lớp | AUROC | Hiệu với lớp đã chọn [KTC 90%] | Trong ±0,02 |", "|---|---|---|---|"]
    ok = True
    for li, L in enumerate(LAY):
        v = np.array([A(y[i], S[li][i]) - A(y[i], base[i]) for i in idx]); c = np.percentile(v, [5, 95]); inside = -0.02 < c[0] and c[1] < 0.02
        o.append(f"| {L} | {A(y, S[li]):.3f} | {A(y, S[li]) - A(y, base):+.3f} [{c[0]:+.3f}; {c[1]:+.3f}] | {'' if L == chosen else ('có' if inside else 'không')}{' (ngoài tập)' if L not in joint and L != chosen else ''} |")
        ok = ok and (L not in joint or L == chosen or inside)
    sb = np.zeros(len(y))
    for f in range(5):
        for x in np.unique(subj):
            q = (FOLD == f) & (subj == x); t = (FOLD != f) & (subj == x); sb[q] = y[t].mean() if t.any() else y[FOLD != f].mean()
    o += ["", f"Kết luận theo tiêu chí: {'ĐẠT' if ok else 'KHÔNG ĐẠT'}: mọi lớp trong tập chung {'nằm' if ok else 'không đều nằm'} trong ±0,02 so với lớp đã chọn.", "", f"Đối chứng: tỉ lệ sai theo môn {A(y, sb):.3f}; xáo nhãn phần học 5 lần {np.mean([A(y, s) for s in Sh.values()]):.3f}."]
    print("\n".join(o))
    if a.run:
        OUT.write_text("\n".join(o) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
