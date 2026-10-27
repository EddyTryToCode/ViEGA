"""Second live run (docs/agent_live2_prereg.md), step 2: the ViEGA agent rebuilt on NATIVE llama.cpp states, cross-fitted.

Same recipe as scripts/build_agent.py (1,251 learning items, greedy labels, layer by 5-fold CV, C = 1e-3; memory = the
1,496 graded sampled episodes of E9, E10, E11; prices by agent.calibrate), with two changes:
  1. states come from the patched llama-server itself (results/thesis/viega/probe/states_native, extract_native.py), so
     the live agent senses from the prefill that thinks and needs no NF4 sensor calibration;
  2. the 1,126 E11 questions (the live test set) are split into two folds (seed 2031, within benchmark). The agent that
     answers fold A has a memory WITHOUT any fold-A episode and prices chosen on that memory (and vice versa), so neither
     the memory nor the prices have seen the questions they answer. Probes never saw any E11 question (learning items only).
Prices: agent.calibrate(fallback=True) (rule written in the prereg before any run).
Output: results/thesis/viega/agent_native/{fold0,fold1,full}/ + folds.json, table results/thesis/tables/viega/agent_native.md
python scripts/build_agent_native.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import build_agent as ba  # noqa: E402
from src.thesis import agent, paths  # noqa: E402

DRY = os.environ.get("AGENT_NATIVE_DRY")   # dry run: <dir>/states_native = fp16 HF states standing in; outputs under <dir>
NATIVE = Path(DRY) / "states_native" if DRY else paths.RESULTS_DIR / "viega" / "probe" / "states_native"
NATIVE_LAYERS = (6, 12, 16, 20, 24, 28, 32)
OUT = Path(DRY) / "agent_native" if DRY else paths.RESULTS_DIR / "viega" / "agent_native"
TABLE = Path(DRY) / "agent_native_DRYRUN.md" if DRY else paths.TABLES_DIR / "viega" / "agent_native.md"
FOLD_SEED = 2031


def use_native(items, cache):
    out = []
    for it in items:
        s = it["sid"]
        if s not in cache:
            cache[s] = np.load(NATIVE / f"{s}.npz")["H"].astype(np.float32)
        it = dict(it); it["H_fp16"] = it["H"][it["ckpts"].index(0)]
        it["H"], it["ckpts"] = cache[s][None], [0]
        out.append(it)
    return out


def folds(e11_sids):
    rng = np.random.default_rng(FOLD_SEED); f = {}
    for bench in ("MMMUPro_", ""):
        ss = sorted(s for s in e11_sids if s.startswith("MMMUPro_") == (bench == "MMMUPro_"))
        perm = rng.permutation(len(ss))
        for j, i in enumerate(perm):
            f[ss[i]] = j % 2
    return f


def main() -> None:
    train16, sets16 = ba.episodes()
    cache = {}
    train = use_native(train16, cache)
    sets = {k: use_native(v, cache) for k, v in sets16.items()}
    p_loop, _, li = ba.fit(train, "loop"); p_wrong, _, lw = ba.fit(train, "wrong")
    p16_loop, _, li16 = ba.fit(train16, "loop"); p16_wrong, _, lw16 = ba.fit(train16, "wrong")
    rows = [(name, it) for name, T in sets.items() for it in T]
    its = [it for _, it in rows]
    H0 = [it["H"][0] for it in its]
    rl = np.array([p_loop(h) for h in H0]); rw = np.array([p_wrong(h) for h in H0])
    rl16 = np.array([p16_loop(it["H_fp16"]) for it in its]); rw16 = np.array([p16_wrong(it["H_fp16"]) for it in its])
    yl = np.array([it["loop"] for it in its], float); yw = np.array([it["wrong"] for it in its], float)
    auc = {"loop": (roc_auc_score(yl, rl), roc_auc_score(yl, rl16)), "wrong": (roc_auc_score(yw, rw), roc_auc_score(yw, rw16))}
    corr = {"loop": float(np.corrcoef(agent.logit(rl), agent.logit(rl16))[0, 1]), "wrong": float(np.corrcoef(agent.logit(rw), agent.logit(rw16))[0, 1])}

    sid = [it["sid"] for it in its]; src = [name for name, _ in rows]
    T = [it["tokens"] for it in its]; q = [not it["wrong"] for it in its]; g = [bool(it["gem"]) for it in its]
    e11 = [s for s, n in zip(sid, src) if n.startswith("E11")]
    fold = folds(e11)
    probes = {"loop": p_loop, "wrong": p_wrong}
    meta0 = {"layers": {"loop": NATIVE_LAYERS[li], "wrong": NATIVE_LAYERS[lw]}, "state_layers": list(NATIVE_LAYERS),
             "states": "native llama.cpp b11053 Q4_K_M (patched server)", "train_items": len(train), "grid": list(agent.GRID)}
    L = ["# Tác tử ViEGA trên trạng thái llama.cpp gốc, chia đôi chéo (docs/agent_live2_prereg.md, bước 2)", "",
         f"Bộ dò học trên {len(train)} câu tập học, trạng thái đọc từ chính llama-server (Q4_K_M). Lớp chọn: r_loop lớp "
         f"{NATIVE_LAYERS[li]} (fp16: {agent.STATE_LAYERS[li16]}), r_wrong lớp {NATIVE_LAYERS[lw]} (fp16: {agent.STATE_LAYERS[lw16]}).", "",
         "| Bộ dò | AUROC trên 1.496 lời giải bộ nhớ: trạng thái gốc llama.cpp | fp16 (HF) | Tương quan logit gốc–fp16 |", "|---|---|---|---|",
         f"| r_loop (không hội tụ) | {auc['loop'][0]:.3f} | {auc['loop'][1]:.3f} | {corr['loop']:.3f} |",
         f"| r_wrong (sai) | {auc['wrong'][0]:.3f} | {auc['wrong'][1]:.3f} | {corr['wrong']:.3f} |", "",
         "| Tác tử | Bộ nhớ | Giá V / R | Luật (bước) | Lượt gọi | Độ chính xác | Hạn token cùng lượt gọi | Token (so với nghĩ hết) | Hạn token: token |",
         "|---|---|---|---|---|---|---|---|---|"]
    folds_out = {}
    for name, keep in (("fold0", lambda s: fold.get(s) != 0), ("fold1", lambda s: fold.get(s) != 1), ("full", lambda s: True)):
        ix = [i for i, s in enumerate(sid) if keep(s)]
        mem = agent.Memory([sid[i] for i in ix], [T[i] for i in ix], [q[i] for i in ix], [g[i] for i in ix], rl[ix], rw[ix], [src[i] for i in ix])
        cal = agent.calibrate(mem, fallback=True)
        b = cal["best"]
        assert b is not None, f"{name}: no price pair even with the fallback"
        agent.save_agent(OUT / name, probes, mem, {"V": b["V"], "R": b["R"], "k": cal["k"]},
                         {**meta0, "memory_size": len(mem), "calibration": b, "rule_stage": cal["stage"],
                          "answers_fold": None if name == "full" else int(name[-1])})
        L.append(f"| {name} | {len(mem)} | {b['V']} / {b['R']} | {cal['stage']} | {b['call']:.1%} | {b['acc']:.3f} | {b['cap_acc']:.3f} | "
                 f"{b['tokens']:.1%} | {b['cap_tokens']:.1%} |")
        folds_out[name] = {"V": b["V"], "R": b["R"], "stage": cal["stage"], "memory": len(mem)}
    (OUT / "folds.json").write_text(json.dumps({"seed": FOLD_SEED, "fold": fold, "agents": folds_out}, indent=1), encoding="utf-8")
    L += ["", f"Chia đôi 1.126 câu E11: {sum(1 for v in fold.values() if v == 0)} / {sum(1 for v in fold.values() if v == 1)} câu "
          f"(seed {FOLD_SEED}, chia trong từng bộ đề). fold0 = tác tử trả lời các câu nhóm 0 (bộ nhớ không có câu nhóm 0)."]
    TABLE.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
