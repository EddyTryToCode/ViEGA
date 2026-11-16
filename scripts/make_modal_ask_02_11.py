"""Code bundle of experiment 7 (docs/plan_02_11.md, appendix): re-read the old trace, add the answer, ask whether it is right. Page images are already in the Modal volume viega-b-data.
Half of the items swap the codes 1 and 2, so a pull towards one digit cancels out. Nothing is uploaded by this script.
python scripts/make_modal_ask_02_11.py -> modal_bundle_i/
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import make_gpu_bundles_30_10 as b  # noqa: E402
from src.thesis import data, paths  # noqa: E402

V = b.V; PILOT = b.ids_file("mmmu_pilot_ids.txt"); H = [r["sample_id"] for r in data.read_set("H")]; T = [r["sample_id"] for r in data.read_set("T")]; GATE = random.Random(3407).sample(PILOT, 30); FRAME = b.FRAME
ASK = {0: "Đáp án trên của bạn đúng hay sai? Chỉ trả lời một chữ số: 1 nếu đúng, 2 nếu sai.", 1: "Đáp án trên của bạn đúng hay sai? Chỉ trả lời một chữ số: 2 nếu đúng, 1 nếu sai."}


def code(s):
    return int(hashlib.sha256(("ask" + s).encode()).hexdigest(), 16) % 2


def main():
    B = ROOT / "modal_bundle_i"
    if B.exists():
        shutil.rmtree(B)
    shutil.copytree(ROOT / "src", B / "src", ignore=shutil.ignore_patterns("__pycache__", "notebook_generators")); (B / "configs").mkdir(); shutil.copy(paths.MODELS_CONFIG, B / "configs/thesis_models.yaml"); (B / "scripts").mkdir()
    for f in ("extract_states.py", "extract_full_02_11.py"):
        shutil.copy(ROOT / "scripts" / f, B / "scripts" / f)
    runs = {"E4/thinking/C0": sorted(random.Random(2026).sample(PILOT, 200)), "E1/thinking/C0": H, "E3/thinking/C0": T}; jobs = []
    for run, ids in runs.items():
        rec = b.jl(paths.RUNS_DIR / run / "predictions.jsonl")
        for s in ids:
            r = rec.get(s)
            if not r or not (r.get("reasoning_content") or "").strip() or not (r.get("parsed_answer") or "").strip():
                continue
            frame = f"Đáp án: {{{r['parsed_answer'].strip()}}}<|im_end|>\n<|im_start|>user\n{ASK[code(s)]}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            jobs.append({"run": run, "sid": s, "frame": frame, "tag": "ask", "code": code(s)})
    random.Random(2026).shuffle(jobs); b.write_runs(B, {**runs, "E4/thinking/C0": list(dict.fromkeys(runs["E4/thinking/C0"] + GATE))}, with_reasoning=True); b.jobs_file(B / "jobs_ask.jsonl", jobs); b.jobs_file(B / "jobs_gate.jsonl", [{"run": "E4/thinking/C0", "sid": s, "frame": FRAME} for s in GATE]); b.gate_ref(B, GATE)
    print(B.name, len(jobs), "jobs", round(sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6), "MB")


if __name__ == "__main__":
    main()
