"""Perception process of the live ViEGA agent (docs/agent_live_prereg.md): Qwen3-VL-8B-Thinking loaded in 4-bit NF4 on one GPU
(VMMU_QUANT=nf4, as validated in docs/quant_prereg.md) reads page + question once and the two probes score the hidden state of
the last prompt token; scores are mapped onto the fp16 scale of the memory (SensorCalibration in agent.json). Questions are processed in queue order; one JSON line per question is appended to <out>/percepts.jsonl
as soon as it is ready (the agent waits on it), and the states are kept in <out>/states/<sid>.npz for audit.
python3 agent_sensor.py <queue.tsv> <out_dir> <agent_dir> [--model Qwen/Qwen3-VL-8B-Thinking]
queue.tsv: "<sid>\t<llama prompt tokens>" per line (the image-token budget llama.cpp uses for that page, as in the 4-bit test).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.environ.get("VMMU_ROOT", "/workspace/vmmu"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.thesis import data  # noqa: E402
from src.thesis.agent import LinearProbe, SensorCalibration  # noqa: E402
from extract_checkpoints import Reader  # noqa: E402
from extract_states import build_inputs, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("queue"); ap.add_argument("out"); ap.add_argument("agent_dir")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Thinking")
    a = ap.parse_args()
    probes = {}
    for name in ("loop", "wrong"):
        z = np.load(os.path.join(a.agent_dir, f"probe_{name}.npz"))
        probes[name] = LinearProbe(int(z["layer_idx"]), z["w"], float(z["b"]))
    sc = json.load(open(os.path.join(a.agent_dir, "agent.json")))["sensor_calibration_nf4"]
    cal = {n: SensorCalibration(sc[n]["mu_src"], sc[n]["sd_src"], sc[n]["mu_ref"], sc[n]["sd_ref"]) for n in ("loop", "wrong")}
    rows = [l.rstrip("\n").split("\t") for l in open(a.queue) if l.strip()]
    os.makedirs(os.path.join(a.out, "states"), exist_ok=True)
    pf = os.path.join(a.out, "percepts.jsonl")
    done = {json.loads(l)["sid"] for l in open(pf)} if os.path.exists(pf) else set()
    proc, model = load(a.model, "auto", torch.float16)
    reader = Reader(model, proc, "cuda:0")
    items = data.load_items([sid for sid, _ in rows if sid not in done])
    for sid, ptok in rows:
        if sid in done:
            continue
        item = items[sid]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        enc, _, _, _, _ = build_inputs(proc, item, "", "", int(ptok), pre_only=True)
        H, _ = reader.first(enc)
        letters = reader.forced_answer()
        torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1000
        H = H.half().numpy()
        raw = {n: probes[n](H.astype(np.float32)) for n in ("loop", "wrong")}
        r = {"sid": sid, "r_loop": cal["loop"](raw["loop"]), "r_wrong": cal["wrong"](raw["wrong"]), "r_loop_raw": raw["loop"],
             "r_wrong_raw": raw["wrong"], "ms": ms, "letters": letters, "t": time.time()}
        np.savez_compressed(os.path.join(a.out, "states", f"{sid}.npz"), H=H)
        with open(pf, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps({"sid": sid[:40], "r_loop": round(r["r_loop"], 4), "ms": round(ms)}), flush=True)
    print("SENSOR_DONE", flush=True)


if __name__ == "__main__":
    main()
