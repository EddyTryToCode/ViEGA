"""Build the final ViEGA agent (src/thesis/agent.py): probes before thinking + episodic memory + prices calibrated on memory.

Probes: same training as scripts/analyze_fresh.py (1,251 learning items, greedy labels, state before thinking, layer by
5-fold CV, C = 1e-3), exported as linear maps. Memory: every graded SAMPLED episode we have (E9, E10, E11 MMMU-Pro and E11
VMMU Kiểm tra; same decoding as deployment), with out-of-sample probe scores. Prices (V, R): chosen on memory alone by
agent.calibrate (leave-one-out; 25% external calls; at least as accurate as the token cap with as many calls; fewest tokens).
Sensor calibration (for the live 4-bit perception): mean/SD of probe logits on the E11 questions read both in fp16 and in
NF4 (states_q4, docs/quant_prereg.md); no labels used.
Output: results/thesis/viega/agent/ (probe_loop.npz, probe_wrong.npz, memory.npz, agent.json) and
results/thesis/tables/viega/agent_calibration.md.
python scripts/build_agent.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyze_early_stop as ae  # noqa: E402
import analyze_sampling as asm  # noqa: E402
from src.thesis import agent, paths  # noqa: E402

OUT = paths.RESULTS_DIR / "viega" / "agent"
TABLE = paths.TABLES_DIR / "viega" / "agent_calibration.md"


def fit(train, target):
    y = np.array([it[target] for it in train], float)
    li = ae.pick_layer([np.stack([ae.state(it, 0, l) for it in train]) for l in range(train[0]["H"].shape[1])], y)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=5000)).fit(np.stack([ae.state(it, 0, li) for it in train]), y)
    return agent.LinearProbe.from_pipeline(pipe, li), pipe, li


def episodes():
    ae._PRED = {r: ae.ap.preds(r) for r in ("E4/thinking/C0", "E1/thinking/C0", "E5/thinking/C0", "E3/thinking/C0", "E1F/thinking/C0")}
    ae.STATES = paths.RESULTS_DIR / "viega" / "probe" / "states_ckpt"
    base = ae.load_items()
    pilot = set(ae.ids_file("mmmu_pilot_ids.txt"))
    train = [it for it in base if (it["run"] == "E4/thinking/C0" and it["sid"] in pilot) or it["run"] in ("E1/thinking/C0", "E5/thinking/C0", "E1F/thinking/C0")]
    e4 = {it["sid"]: it for it in base if it["run"] == "E4/thinking/C0" and it["sid"] not in pilot}
    e3 = {it["sid"]: it for it in base if it["run"] == "E3/thinking/C0"}
    sets = {"E9": asm.sampled("E9/thinking/SC1", e4), "E10": asm.sampled("E10/thinking/SC1", e4)}
    old = {it["sid"] for it in sets["E9"]} | {it["sid"] for it in sets["E10"]}
    sets["E11-MMMU"] = [it for it in asm.sampled("E11/thinking/SC1", e4) if it["sid"] not in old]
    sets["E11-VMMU"] = asm.sampled("E11/thinking/SC1", e3)
    return train, sets


def main() -> None:
    train, sets = episodes()
    p_loop, pipe_l, li = fit(train, "loop"); p_wrong, pipe_w, lw = fit(train, "wrong")
    rows = [(name, it) for name, T in sets.items() for it in T]
    its = [it for _, it in rows]
    rl = np.array([p_loop(it["H"][it["ckpts"].index(0)]) for it in its]); rw = np.array([p_wrong(it["H"][it["ckpts"].index(0)]) for it in its])
    ref = pipe_l.predict_proba(np.stack([ae.state(it, 0, li) for it in its]))[:, 1]
    assert np.allclose(rl, ref, atol=1e-6), "folded probe differs from the sklearn pipeline"
    mem = agent.Memory([it["sid"] for it in its], [it["tokens"] for it in its], [not it["wrong"] for it in its],
                       [bool(it["gem"]) for it in its], rl, rw, [name for name, _ in rows])
    # sensor calibration for the live 4-bit perception: NF4 states of the same questions (docs/quant_prereg.md), no labels
    sens = {}
    for name, pr in (("loop", p_loop), ("wrong", p_wrong)):
        a, b = [], []
        for (src, it), r16 in zip(rows, rl if name == "loop" else rw):
            tag = "E4__thinking__C0" if it["sid"].startswith("MMMUPro_") else "E3__thinking__C0"
            f = paths.RESULTS_DIR / "viega/probe/states_q4" / tag / f"{it['sid']}.npz"
            if src.startswith("E11") and f.exists():
                a.append(agent.logit(pr(np.load(f)["H"][0].astype(np.float32)))); b.append(agent.logit(r16))
        a, b = np.array(a), np.array(b)
        sens[name] = {"mu_src": float(a.mean()), "sd_src": float(a.std()), "mu_ref": float(b.mean()), "sd_ref": float(b.std()),
                      "n": len(a), "corr": float(np.corrcoef(a, b)[0, 1])}
    cal = agent.calibrate(mem)
    best = cal["best"]
    assert best is not None, "no price pair meets the calibration rule"
    agent.save_agent(OUT, {"loop": p_loop, "wrong": p_wrong}, mem, {"V": best["V"], "R": best["R"], "k": cal["k"]},
                     {"layers": {"loop": agent.STATE_LAYERS[li], "wrong": agent.STATE_LAYERS[lw]}, "train_items": len(train),
                      "memory": {k: len(v) for k, v in sets.items()}, "calibration": best, "grid": list(agent.GRID),
                      "sensor_calibration_nf4": sens})
    L = ["# Hiệu chỉnh giá của tác tử ViEGA trên bộ nhớ (bỏ-một-ra, chỉ dùng bộ nhớ)", "",
         f"Bộ nhớ: {len(mem)} lời giải lấy mẫu đã chấm ({', '.join(f'{k} {len(v)}' for k, v in sets.items())}). "
         f"Bộ dò học trên {len(train)} câu tập học (lớp {agent.STATE_LAYERS[li]} / {agent.STATE_LAYERS[lw]}). k = {cal['k']}.", "",
         f"Luật chọn (viết trước): tỉ lệ gọi Gemini trong ±2 điểm quanh {cal['target_call']:.0%}, độ chính xác không thấp hơn hạn token "
         "cùng số lượt gọi, ít token nhất.", "",
         f"**Chọn: V = {best['V']}, R = {best['R']}** (lượt gọi {best['call']:.1%}, độ chính xác {best['acc']:.3f} so với hạn token {best['cap_acc']:.3f}, "
         f"token {best['tokens']:.1%} so với {best['cap_tokens']:.1%}).", "",
         "| V | R | Lượt gọi | Độ chính xác | Token | Hạn token cùng lượt gọi: độ chính xác | token |", "|---|---|---|---|---|---|---|"]
    for r in sorted(cal["rows"], key=lambda r: r["call"]):
        L.append(f"| {r['V']} | {r['R']} | {r['call']:.1%} | {r['acc']:.3f} | {r['tokens']:.1%} | {r['cap_acc']:.3f} | {r['cap_tokens']:.1%} |")
    TABLE.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:8])); print("sensor calibration", json.dumps(sens))


if __name__ == "__main__":
    main()
