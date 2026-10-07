"""ViEGA V2 evaluation: experience-learning router without ground truth.

(1) prequential stream over VMMU minus T (5 random orders): decide-then-learn; GT used ONLY to score.
(2) router at the end of stream seed 0, frozen -> held-out T;  (3) same frozen router -> MMMU-Pro M (cross-benchmark).
Writes results/thesis/viega/experience_v2_seed0.jsonl, router_v2_history.json, results/thesis/tables/viega/v2.md
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths, viega  # noqa: E402

OUT = paths.RESULTS_DIR / "viega"


def gt_errors() -> set:
    return {r["sample_id"] for r in csv.DictReader(open(paths.RESULTS_DIR / "tables" / "benchmark_audit" / "human_verify_high_confidence.csv",
                                                        encoding="utf-8-sig")) if r["human_agrees"].strip().upper() == "Y"}


def frame(a0: dict, strong: dict, ids: list):
    items = data.load_items(ids, with_images=False)
    X = np.array([viega.signals(a0[i], items[i].instruction, items[i].subject) for i in ids])
    q = np.array([bool(data.is_correct(a0[i])) for i in ids])
    g = np.array([bool(data.is_correct(strong[i])) for i in ids])
    return X, q, g


def topk_acc(score, q, g, b):
    k = int(round(b * len(q)))
    esc = np.zeros(len(q), bool)
    esc[np.argsort(-score, kind="stable")[:k]] = True
    return np.where(esc, g, q).mean()


def main() -> None:
    bad, test = gt_errors(), {r["sample_id"] for r in data.read_set("T")}
    base, gem = data.load_predictions(paths.BASELINE_THINKING_PREDICTIONS), data.load_predictions(paths.GEMINI_FLASH_PREDICTIONS)
    ids = sorted(i for i in base if i not in bad and i not in test and i in gem)
    X, q, g = frame(base, gem, ids)
    lines = ["# ViEGA V2 — experience-learning router, no ground truth", "",
             f"Stream: VMMU minus T minus GT errors (n={len(ids)}). Qwen alone {q.mean():.3f}; Gemini alone {g.mean():.3f}.", "",
             "## (1) Prequential (decide on each item before learning from it), 5 random orders", "",
             "| budget | accuracy (mean ± sd) | answered by Gemini | Gemini consulted incl. 5% exploration | V0 rule | random at same rate |",
             "|---|---|---|---|---|---|"]
    ex = X[:, viega.FEATURES.index("exhausted")] == 1
    final = None
    for b in (0.20, 0.25, 0.30):
        accs, esc_r, con_r = [], [], []
        for seed in range(5):
            order = np.random.default_rng(seed).permutation(len(ids))
            mem = viega.ExperienceMemory(OUT / "experience_v2_seed0.jsonl" if (seed == 0 and b == 0.25) else None)
            agent = viega.OnlineRouter(budget=b, seed=seed, memory=mem)
            esc = np.zeros(len(ids), bool); con = 0
            for k in order:
                d = agent.step(ids[k], X[k], base[ids[k]].get("parsed_answer"), lambda k=k: gem[ids[k]].get("parsed_answer"))
                esc[k] = d["escalate"]; con += d["consulted"]
            accs.append(np.where(esc, g, q).mean()); esc_r.append(esc.mean()); con_r.append(con / len(ids))
            if seed == 0 and b == 0.25:
                final = agent
                (OUT / "router_v2_history.json").write_text(json.dumps(agent.history, indent=1), encoding="utf-8")
        rnd = q.mean() + np.mean(esc_r) * (g.mean() - q.mean())
        lines.append(f"| {b:.0%} | {np.mean(accs):.3f} ± {np.std(accs):.3f} | {np.mean(esc_r):.1%} | {np.mean(con_r):.1%} | "
                     f"{np.where(ex, g, q).mean():.3f} (at {ex.mean():.0%}) | {rnd:.3f} |")
    v2 = final.frozen()
    v1 = viega.load(OUT / "router_v1.json")
    lines += ["", f"Router v2 after the seed-0 stream: version {final.version}, memory {len(final.memory.y)} experiences "
                  f"(file experience_v2_seed0.jsonl; history router_v2_history.json).", ""]
    sets = [("T — held-out VMMU", data.load_predictions(paths.RUNS_DIR / "E3/thinking/C0/predictions.jsonl"), gem),
            ("M — MMMU-Pro (cross-benchmark)", data.load_predictions(paths.RUNS_DIR / "E4/thinking/C0/predictions.jsonl"),
             data.load_predictions(paths.RUNS_DIR / "E4/gemini_flash/C0/predictions.jsonl"))]
    for name, a0, strong in sets:
        tid = sorted(i for i in a0 if i not in bad and i in strong)
        Xt, qt, gt_ = frame(a0, strong, tid)
        lines += [f"## {name} (n={len(tid)}): Qwen {qt.mean():.3f}, strong model {gt_.mean():.3f}", "",
                  "| escalate | V2 frozen (no GT) | V1 (trained with GT) | reasoning length only | random |", "|---|---|---|---|---|"]
        for b in (0.2, 0.3, 0.4):
            lines.append(f"| {b:.0%} | {topk_acc(viega.risk(v2, Xt), qt, gt_, b):.3f} | {topk_acc(viega.risk(v1, Xt), qt, gt_, b):.3f} | "
                         f"{topk_acc(Xt[:, 0], qt, gt_, b):.3f} | {qt.mean() + b * (gt_.mean() - qt.mean()):.3f} |")
        lines.append("")
    dst = paths.RESULTS_DIR / "tables" / "viega" / "v2.md"
    dst.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
