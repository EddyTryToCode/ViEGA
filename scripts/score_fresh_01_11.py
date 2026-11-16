"""Fresh Vietnamese test of docs/plan_01_11_phuluc.md. Written before the traces exist. Traces: E12/thinking/SC1 on unused VMMU items; states: probe/states_e12/E12__thinking__SC1/.
Exam-safe cross-fitting: fresh items are split by exam into 5 folds; each fold is scored by models fitted on MMMU-Pro pilot + VMMU H + X minus every item of that fold's exams. Fresh labels are never used for fitting.
Single hypothesis, one-sided, alpha 0.05: AUROC(Dò-trước + entropy) - AUROC(Dò-sau) > -0.03.
  python scripts/score_fresh_01_11.py --dry-run   # VMMU H as pseudo fresh items, code path only
  python scripts/score_fresh_01_11.py --run       # ONCE -> results/thesis/tables/viega/prereg_01_11_fresh.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from transformers import AutoTokenizer

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_prereg_01_11 as P  # noqa: E402
from src.thesis import data, paths  # noqa: E402

OUT = paths.TABLES_DIR / "viega" / "prereg_01_11_fresh.md"
RUN, TAG = "E12/thinking/SC1", "E12__thinking__SC1"
out = P.out


def load_fresh(gv, tk):
    pr = P.ap.preds(RUN); rows = []
    for s, r in pr.items():
        f = P.ap.PD / "states_e12" / TAG / f"{s}.npz"
        if not f.exists():
            continue
        z = np.load(f); tok = z["tok"].astype(np.float32)
        piece = [tk.decode([t]) for t in tk(r.get("reasoning_content") or "", add_special_tokens=False)["input_ids"][:len(tok)]]
        piv = np.array([bool(P.E.PIVOT.match(p)) for p in piece] + [False] * (len(tok) - len(piece)), bool); g = gv.get(s)
        rows.append(dict(sid=s, group="N", H0=z["H"][0, 5].astype(np.float32), He=z["H"][4, 2].astype(np.float32), tok=tok, piv=piv, y=P.wr(r), subj=f"N_{r.get('subject')}", gem=P.wr(g) if g else np.nan, ans=(r.get("parsed_answer") or "").strip().upper()))
    return rows


def main():
    ag = argparse.ArgumentParser(); m = ag.add_mutually_exclusive_group(required=True); m.add_argument("--dry-run", action="store_true"); m.add_argument("--run", action="store_true"); a = ag.parse_args()
    tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking", local_files_only=True)
    gm, gv = P.ap.preds("E4/gemini_flash/C0"), P.vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")
    pilot = P.ap.ids_file("mmmu_pilot_ids.txt"); H = [r["sample_id"] for r in data.read_set("H")]; X = [r["sample_id"] for r in data.read_set("X")]
    rm, rh, rx = P.load_rows("E4/thinking/C0", pilot, gm, tk, "M"), P.load_rows("E1/thinking/C0", H, gv, tk, "H"), P.load_rows("E5/thinking/C0", X, gv, tk, "X")
    if a.dry_run:
        out("# CHẠY THỬ MÃ: VMMU Phát triển giả làm câu mới. Không phải kết quả."); out()
        fresh, pool = rh, rm + rx
    else:
        assert not OUT.exists(), "scored already"
        out("# Kiểm tra tiếng Việt trên câu mới (chấm một lần)"); out()
        fresh, pool = load_fresh(gv, tk), rm + rh + rx
    te = P.arrays(fresh); ex = np.array([P.exam(s) for s in te["sid"]]); keys = ["pre", "end", "c1", "free", "len", "pre1024", "c1024"]
    S = {k: np.zeros(len(ex)) for k in keys}; sh = np.zeros(len(ex)); dropped = []
    gid = np.unique(ex, return_inverse=True)[1]
    for f, (_, va) in enumerate(GroupKFold(5).split(ex, groups=np.random.default_rng(3407).permutation(gid.max() + 1)[gid])):
        hide = set(ex[va]); tr_rows = [r for r in pool if P.exam(r["sid"]) not in hide]; dropped.append(len(pool) - len(tr_rows))
        sub = {k: (v[va] if isinstance(v, np.ndarray) else v) for k, v in te.items()}; Sf = P.frozen(P.arrays(tr_rows), sub)
        for k in keys:
            S[k][va] = Sf[k]
        t2 = P.arrays(tr_rows); t2["y"] = np.random.default_rng(f).permutation(t2["y"]); sh[va] = P.frozen(t2, sub)["c1"]
    y = te["y"]; d = P.auc(y, S["c1"]) - P.auc(y, S["end"])
    v = P.ci(lambda i: (lambda p, q: None if p is None or q is None else p - q)(P.auc(y, S["c1"], i), P.auc(y, S["end"], i)), len(y)); p = float((v <= -P.DELTA).mean())
    out(f"{len(y)} câu từ {gid.max() + 1} đề; Qwen đúng {1 - y.mean():.3f}; mỗi phần học bỏ trung bình {np.mean(dropped):.0f} câu cùng đề."); out()
    out(f"**Không kém, biên {P.DELTA}:** Dò-trước + entropy {P.auc(y, S['c1']):.3f}, Dò-sau {P.auc(y, S['end']):.3f}; hiệu {d:+.3f} [{np.percentile(v, 2.5):+.3f}; {np.percentile(v, 97.5):+.3f}]; p = {p:.4f}: {'ĐẠT' if p < .05 else 'KHÔNG ĐẠT'}."); out()
    P.table(te, S, "Câu mới, học loại trừ cùng đề"); P.route(te, S)
    out(f"Đối chứng âm, xáo nhãn phần học: {P.auc(y, sh):.3f}."); out()
    if a.run:
        OUT.write_text("\n".join(P.L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
