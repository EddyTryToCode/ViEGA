"""Offline demo of the ViEGA gate on the unused VMMU items (no GPU): Qwen answers locally, Dò-trước reads the prompt state,
the riskiest share goes to Gemini. Uses the stored states of the pre-registered test (docs/vmmu_pre_routing_prereg.md).

python scripts/demo_viega.py                    # summary at 20% + three example items
python scripts/demo_viega.py --budget 0.3       # another budget
python scripts/demo_viega.py <sample_id> [--save-image out.png]   # one item, step by step
The threshold is the (1 - budget) quantile of the risks of the 1.455 items, as in the pre-registered analysis.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_vmmu_pre as pre  # noqa: E402
from src.thesis import data, paths  # noqa: E402
from src.thesis.probe_api import RiskProbe  # noqa: E402

STATES = paths.RESULTS_DIR / "viega" / "probe" / "states_vmmu_pre" / "BASE__thinking__C0"
VI = {"Biology": "Sinh học", "Chemistry": "Hóa học", "DrivingTest": "Thi bằng lái", "Geography": "Địa lý",
      "IQTest": "IQ", "Math": "Toán", "Physics": "Vật lý"}


def load_pool():
    base = pre.jl(paths.BASELINE_THINKING_PREDICTIONS)
    gem = pre.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")
    used = set()
    for s in "HXTF":
        used |= {r["sample_id"] for r in data.read_set(s)}
    excl = pre.gt_excluded()
    ids = [s for s in base if s not in used and base[s].get("backend") == "llama.cpp" and s not in excl]
    probe = RiskProbe.load("do_truoc")
    risk = {}
    for s in ids:
        z = np.load(STATES / f"{s}.npz")
        meta = json.loads(str(z["meta"]))
        risk[s] = float(probe.risk(z["H"][0, meta["layers"].index(probe.layer)].astype(np.float32)))
    return ids, base, gem, risk, probe


def n(x) -> str:
    return f"{x:,}".replace(",", ".")


def card(s, base, gem, risk, thr, probe):
    q, g = base[s], gem[s]
    route = probe.decide(risk[s], thr) == "route"
    final = g if route else q
    print(f"\nCâu: {s}\n  Môn: {VI.get(q['subject'], q['subject'])} | đáp án chuẩn: {q['ground_truth']}")
    print(f"  1. Đọc đề (một lượt, chưa suy nghĩ) -> rủi ro Dò-trước = {risk[s]:.2f} (ngưỡng {thr:.2f})")
    if route:
        print(f"  2. CHUYỂN sang Gemini ngay -> Gemini trả lời {g['parsed_answer']} ({'đúng' if g['is_correct'] else 'sai'});"
              f" Qwen không phải nghĩ {n(q['completion_tokens'])} token")
        print(f"     (nếu để Qwen tự làm: trả lời {q['parsed_answer']}, {'đúng' if q['is_correct'] else 'sai'})")
    else:
        print(f"  2. GIỮ: Qwen nghĩ {n(q['completion_tokens'])} token, trả lời {q['parsed_answer']}"
              f" ({'đúng' if q['is_correct'] else 'sai'}); không tốn lượt gọi Gemini")
    print(f"  => Kết quả cuối: {final['parsed_answer']} ({'ĐÚNG' if final['is_correct'] else 'SAI'})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sid", nargs="?")
    ap.add_argument("--budget", type=float, default=0.2)
    ap.add_argument("--save-image")
    a = ap.parse_args()
    ids, base, gem, risk, probe = load_pool()
    r = np.array([risk[s] for s in ids])
    thr = RiskProbe.threshold_for_budget(r, a.budget)
    if a.sid:
        if a.sid not in risk:
            sys.exit("câu này không thuộc 1.455 câu của kiểm định")
        card(a.sid, base, gem, risk, thr, probe)
        if a.save_image:
            Path(a.save_image).write_bytes(data.load_items([a.sid])[a.sid].page_image)
            print(f"  ảnh đề: {a.save_image}")
        return

    q = np.array([base[s]["is_correct"] for s in ids], float)
    g = np.array([gem[s]["is_correct"] for s in ids], float)
    tok = np.array([base[s]["completion_tokens"] for s in ids], float)
    cost = np.array([float(gem[s].get("total_cost_usd") or 0) for s in ids])
    sel = r > thr
    acc = np.where(sel, g, q).mean()
    rnd_budget = (acc - q.mean()) / (g.mean() - q.mean())
    print(f"ViEGA trên {len(ids)} câu VMMU chưa dùng, ngân sách {a.budget:.0%}")
    print(f"  Qwen một mình        : {q.mean():.1%}")
    print(f"  Gemini một mình      : {g.mean():.1%}  (chi phí API ${cost.sum():.2f})")
    print(f"  ViEGA (Dò-trước)     : {acc:.1%}  (gọi Gemini {sel.mean():.1%} số câu, chi phí ${cost[sel].sum():.2f};"
          f" Qwen bớt {tok[sel].sum() / tok.sum():.1%} token suy nghĩ)")
    print(f"  Chuyển ngẫu nhiên    : {(1 - sel.mean()) * q.mean() + sel.mean() * g.mean():.1%};"
          f" muốn bằng ViEGA phải chuyển {rnd_budget:.0%} số câu")
    print(f"  Trong số câu bị chuyển, Qwen sai {1 - q[sel].mean():.0%} (mặt bằng {1 - q.mean():.0%})")
    order = np.argsort(-r)
    fixed = next(ids[i] for i in order if sel[i] and not q[i] and g[i])
    kept = next(ids[i] for i in order[::-1] if q[i])
    miss = next(ids[i] for i in order[::-1] if not sel[i] and not q[i] and len(base[ids[i]]["ground_truth"]) == 1)
    for s in (fixed, kept, miss):
        card(s, base, gem, risk, thr, probe)


if __name__ == "__main__":
    main()
