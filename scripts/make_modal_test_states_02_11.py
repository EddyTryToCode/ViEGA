"""Bundle for reading the test traces of docs/benchmark_02_11.md. One forward per trace gives the pre-thinking state, the state at "{", the token entropies and the self-grade. Labels are not read here.
A gate of 30 MMMU-Pro pilot items must reproduce the stored Dò-trước risk and the stored state at "{", which checks the moved position.
python scripts/make_modal_test_states_02_11.py <predictions.jsonl> ... -> modal_bundle_u/
"""
from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import make_modal_ask_02_11 as K  # noqa: E402
import numpy as np  # noqa: E402
from src.thesis import paths  # noqa: E402

b = K.b


def main(files):
    B = ROOT / "modal_bundle_u"
    if B.exists():
        shutil.rmtree(B)
    shutil.copytree(ROOT / "src", B / "src", ignore=shutil.ignore_patterns("__pycache__", "notebook_generators")); (B / "configs").mkdir(); shutil.copy(paths.MODELS_CONFIG, B / "configs/thesis_models.yaml"); (B / "scripts").mkdir()
    for f in ("extract_states.py", "extract_full_02_11.py"):
        shutil.copy(ROOT / "scripts" / f, B / "scripts" / f)
    d = B / "results/thesis/runs/E13/thinking/SC1"; d.mkdir(parents=True); recs = {}
    for f in files:
        for l in open(f):
            r = json.loads(l); recs[r["sample_id"]] = r
    with open(d / "predictions.jsonl", "w") as w:
        for r in recs.values():
            w.write(json.dumps({k: r.get(k) for k in ("sample_id", "reasoning_content", "parsed_answer", "prompt_tokens", "completion_tokens", "is_correct", "subject")}, ensure_ascii=False) + "\n")
    frame = lambda ans: f"Đáp án: {{{ans}}}<|im_end|>\n<|im_start|>user\n{K.ASK[0]}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"; jobs = [{"run": "E13/thinking/SC1", "sid": s, "frame": frame((r.get("parsed_answer") or "?").strip() or "?"), "tag": "test", "ans_pos": True} for s, r in recs.items() if (r.get("reasoning_content") or "").strip()]; random.Random(2026).shuffle(jobs); b.jobs_file(B / "jobs_test.jsonl", jobs)
    e4 = b.jl(paths.RUNS_DIR / "E4/thinking/C0/predictions.jsonl"); b.write_runs(B, {"E4/thinking/C0": K.GATE}, with_reasoning=True); b.jobs_file(B / "jobs_gate.jsonl", [{"run": "E4/thinking/C0", "sid": s, "frame": frame((e4[s].get("parsed_answer") or "?").strip() or "?"), "tag": "gate", "ans_pos": True} for s in K.GATE]); b.gate_ref(B, K.GATE); np.save(B / "gate/ref_end_l16.npy", np.stack([np.load(b.V / "probe/states/E4__thinking__C0" / f"{s}.npz")["H"][4, 2] for s in K.GATE])); print(B.name, len(jobs), "jobs of", len(recs), "traces")


if __name__ == "__main__":
    main(sys.argv[1:])
