"""Scores on public benchmarks for docs/plan_01_11.md. Written before the full traces exist.
  python scripts/score_bench_01_11.py <bench dir under probe/> [--final]   # e.g. bench_e/aokvqa ; --final writes results/thesis/tables/viega/prereg_01_11_<bench>.md
Within the benchmark: repeated 5-fold, models fitted on the benchmark itself (how papers report it).
Frozen: models fitted on development data (MMMU-Pro pilot + VMMU H + X) applied unchanged. MMMU items whose question is in the pilot are dropped from scoring there.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_prereg_01_11 as P  # noqa: E402
from src.thesis import data, paths  # noqa: E402

out = P.out


def load(d, tk):
    rows = []
    for f in sorted(Path(d).glob("*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"])); tok = z["tok"].astype(np.float32); text = str(z["reasoning"])
        piece = [tk.decode([t]) for t in tk(text, add_special_tokens=False)["input_ids"][:len(tok)]]
        piv = np.array([bool(P.E.PIVOT.match(p)) for p in piece] + [False] * (len(tok) - len(piece)), bool)
        rows.append(dict(sid=m["id"], group=m["bench"], H0=z["H"][0, 5].astype(np.float32), He=z["H"][4, 2].astype(np.float32), tok=tok, piv=piv, y=float(m["wrong"]), subj=f"{m['bench']}_{m['group']}", gem=np.nan, ans=m["parsed"], m=m, live=z["live_ent"].astype(np.float32)))
    return rows


def line(y, s, base, name):
    a = P.ci(lambda i: P.auc(y, s, i), len(y)); d = P.ci(lambda i: (lambda p, q: None if p is None or q is None else p - q)(P.auc(y, s, i), P.auc(y, base, i)), len(y))
    out(f"| {name} | {P.auc(y, s):.3f} [{np.percentile(a, 2.5):.3f}; {np.percentile(a, 97.5):.3f}] | {P.auc(y, s) - P.auc(y, base):+.3f} [{np.percentile(d, 2.5):+.3f}; {np.percentile(d, 97.5):+.3f}] |")


def main():
    ag = argparse.ArgumentParser(); ag.add_argument("dir"); ag.add_argument("--final", action="store_true"); a = ag.parse_args()
    tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking", local_files_only=True)
    rows = load(P.ap.PD / a.dir, tk); name = Path(a.dir).name; te = P.arrays(rows); y = te["y"]; n = len(y)
    gen = np.array([r["m"]["n_gen"] for r in rows]); sec = np.array([r["m"]["seconds"] for r in rows]); fin = np.array([r["m"]["finished"] for r in rows]); blank = np.array([r["m"]["parsed"] == "" for r in rows])
    out(f"# {name}: {n} câu"); out()
    out(f"Qwen đúng {1 - y.mean():.3f}; không tách được đáp án {blank.mean():.3f}; chưa xong trong trần {(~fin).mean():.3f}. Token sinh trung bình {gen.mean():.0f}, trung vị {np.median(gen):.0f}, phân vị 90 {np.percentile(gen, 90):.0f}; tốc độ {gen.sum() / sec.sum():.1f} token/giây.")
    agree = [np.corrcoef(r["tok"][:, 1], r["live"][:len(r["tok"])])[0, 1] for r in rows if len(r["tok"]) >= 20 and len(r["live"]) >= len(r["tok"]) - 2 and np.std(r["tok"][:, 1]) > 0]
    if agree:
        trim = [np.corrcoef(r["tok"][:min(len(r["tok"]), len(r["live"])), 1], r["live"][:min(len(r["tok"]), len(r["live"]))])[0, 1] for r in rows if min(len(r["tok"]), len(r["live"])) >= 20]
        out(f"Entropy trực tiếp so với đọc lại, tương quan từng token: trung vị {np.median(trim):.3f}, phân vị 10 {np.percentile(trim, 10):.3f}.")
    out()
    if n < 200 or not 20 <= y.sum() <= n - 20:
        out("Quá ít câu để chấm AUROC."); return
    oof_pre = P.logit(P.oof(te["H0"], y, .001)); oof_end = P.oof(te["He"], y, .001)
    oof_c1 = P.oof(np.column_stack([oof_pre, te["F"]]), y, 1.0); oof_free = P.oof(te["F"], y, 1.0); oof_len = P.oof(te["F"][:, :2], y, 1.0)
    out("## Học ngay trên bộ chuẩn, 5 phần lặp 5 lần"); out(); out("| Tín hiệu | AUROC [KTC 95%] | Hiệu với Dò-sau [KTC 95%] |"); out("|---|---|---|")
    for s, lb in ((P.logit(oof_pre) if False else oof_pre, "Dò-trước"), (oof_end, "Dò-sau"), (oof_c1, "Dò-trước + entropy"), (oof_free, "Chỉ entropy và số token"), (oof_len, "Chỉ số token")):
        line(y, s, oof_end, lb)
    groups = sorted(set(te["subj"])); surf = np.column_stack([np.log1p([r["m"]["n_pre"] for r in rows])] + [(te["subj"] == g).astype(float) for g in groups])
    line(y, P.oof(surf, y, 1.0), oof_end, "Đối chứng: độ dài đề, môn")
    line(y, P.oof(te["F"], np.random.default_rng(3407).permutation(y), 1.0), oof_end, "Đối chứng âm: xáo nhãn")
    out()
    tk2 = tk
    gm, gv = P.ap.preds("E4/gemini_flash/C0"), P.vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")
    pilot = P.ap.ids_file("mmmu_pilot_ids.txt"); H = [r["sample_id"] for r in data.read_set("H")]; X = [r["sample_id"] for r in data.read_set("X")]
    tr = P.arrays(P.load_rows("E4/thinking/C0", pilot, gm, tk2, "M") + P.load_rows("E1/thinking/C0", H, gv, tk2, "H") + P.load_rows("E5/thinking/C0", X, gv, tk2, "X"))
    S = P.frozen(tr, te)
    keep = np.array([f"MMMUPro_{s}" not in set(pilot) for s in te["sid"]]); yk = y[keep]
    out(f"## Học trên dữ liệu phát triển, áp nguyên ({keep.sum()} câu, bỏ câu trùng phần học)"); out(); out("| Tín hiệu | AUROC [KTC 95%] | Hiệu với Dò-sau [KTC 95%] |"); out("|---|---|---|")
    for k, lb in (("pre", "Dò-trước"), ("end", "Dò-sau"), ("c1", "Dò-trước + entropy"), ("free", "Chỉ entropy và số token"), ("len", "Chỉ số token")):
        line(yk, S[k][keep], S["end"][keep], lb)
    out()
    if a.final:
        (paths.TABLES_DIR / "viega" / f"prereg_01_11_{name}.md").write_text("\n".join(P.L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
