"""Bundle of experiments 8 and 9 (docs/plan_02_11_phuluc.md, section 2). Page images for experiment 8 are already in the Modal volume viega-b-data. Even-sha VMMU items are refused.
python scripts/make_modal_light_02_11.py -> modal_bundle_j/
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import make_gpu_bundles_30_10 as b  # noqa: E402
from src.thesis import data, paths  # noqa: E402

FRAME = b.FRAME; RUNS = {"E4/thinking/C0": None, "E1/thinking/C0": None, "E5/thinking/C0": None, "E3/thinking/C0": None, "E12/thinking/SC1": None, "E11/thinking/SC1": None}


def untouched():
    rows = [json.loads(l) for l in open(paths.BASELINE_THINKING_PREDICTIONS)]; used = {r["sample_id"] for k in "HXTF" for r in data.read_set(k)}
    return {r["sample_id"] for r in rows if r["sample_id"] not in used and int(hashlib.sha256(r["sample_id"].encode()).hexdigest(), 16) % 2 == 0}


def main():
    B = ROOT / "modal_bundle_j"
    if B.exists():
        shutil.rmtree(B)
    shutil.copytree(ROOT / "src", B / "src", ignore=shutil.ignore_patterns("__pycache__", "notebook_generators")); (B / "configs").mkdir(); shutil.copy(paths.MODELS_CONFIG, B / "configs/thesis_models.yaml"); (B / "scripts").mkdir()
    for f in ("extract_states.py", "extract_full_02_11.py", "judge_traces_02_11.py"):
        shutil.copy(ROOT / "scripts" / f, B / "scripts" / f)
    rec = {r: b.jl(paths.RUNS_DIR / r / "predictions.jsonl") for r in RUNS}; bad = untouched(); assert not bad & {s for v in rec.values() for s in v}
    b.write_runs(B, {r: list(v) for r, v in rec.items()}, with_reasoning=True)
    pre = [{"run": r, "sid": s, "frame": FRAME, "pre_only": True} for r in ("E4/thinking/C0", "E1/thinking/C0", "E5/thinking/C0", "E3/thinking/C0") for s in rec[r]]; random.Random(2026).shuffle(pre); b.jobs_file(B / "jobs_pre.jsonl", pre)
    judge = [{"run": r, "sid": s} for r, v in rec.items() for s, x in v.items() if (x.get("reasoning_content") or "").strip()]; random.Random(2026).shuffle(judge); b.jobs_file(B / "jobs_judge.jsonl", judge)
    print(B.name, len(pre), "pre jobs,", len(judge), "judge jobs,", round(sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6), "MB")


if __name__ == "__main__":
    main()
