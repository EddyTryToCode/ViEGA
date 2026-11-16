"""Jobs of experiment 12 (docs/plan_02_11_phuluc.md, section 3), added to modal_bundle_i.
  tag E11: second traces of pairs of one question with one right and one wrong answer; tag first: their first traces when not asked yet. Each pair uses one code.
  tag swap: the 608 items of experiment 7 with the opposite code. tag err: the same items asked whether the trace contains an error.
python scripts/make_modal_ask2_02_11.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import make_modal_ask_02_11 as K  # noqa: E402
from src.thesis import paths  # noqa: E402

b = K.b; ERR = {0: "Trong lời giải trên có lỗi nào không: đọc sai đề, sai kiến thức hoặc tính sai? Chỉ trả lời một chữ số: 1 nếu không có lỗi, 2 nếu có lỗi.", 1: "Trong lời giải trên có lỗi nào không: đọc sai đề, sai kiến thức hoặc tính sai? Chỉ trả lời một chữ số: 2 nếu không có lỗi, 1 nếu có lỗi."}


def frame(r, text):
    return f"Đáp án: {{{r['parsed_answer'].strip()}}}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def main():
    K.main(); B = ROOT / "modal_bundle_i"; rec = {r: b.jl(paths.RUNS_DIR / r / "predictions.jsonl") for r in ("E4/thinking/C0", "E3/thinking/C0", "E1/thinking/C0", "E11/thinking/SC1")}; done = [json.loads(l) for l in open(B / "jobs_ask.jsonl")]; asked = {j["sid"] for j in done}; held = set(b.ids_file("mmmu_heldout_ids.txt")); jobs = []
    for s, r in rec["E11/thinking/SC1"].items():
        run = "E4/thinking/C0" if s in rec["E4/thinking/C0"] else "E3/thinking/C0"; f = rec[run].get(s)
        if not f or bool(f["is_correct"]) == bool(r["is_correct"]) or not (r.get("parsed_answer") or "").strip() or not (f.get("parsed_answer") or "").strip():
            continue
        c = K.code(s); jobs.append({"run": "E11/thinking/SC1", "sid": s, "frame": frame(r, K.ASK[c]), "tag": "E11", "code": c})
        if s not in asked:
            jobs.append({"run": run, "sid": s, "frame": frame(f, K.ASK[c]), "tag": "first", "code": c})
    n_pairs = sum(j["tag"] == "E11" for j in jobs)
    for j in done:
        r = rec[j["run"]][j["sid"]]; c = j["code"]; jobs.append({"run": j["run"], "sid": j["sid"], "frame": frame(r, K.ASK[1 - c]), "tag": "swap", "code": 1 - c}); jobs.append({"run": j["run"], "sid": j["sid"], "frame": frame(r, ERR[c]), "tag": "err", "code": c})
    random.Random(2026).shuffle(jobs); b.write_runs(B, {"E11/thinking/SC1": [j["sid"] for j in jobs if j["tag"] == "E11"], "E4/thinking/C0": list(dict.fromkeys([j["sid"] for j in jobs if j["run"].startswith("E4")] + K.GATE)), "E3/thinking/C0": [j["sid"] for j in jobs if j["run"].startswith("E3")], "E1/thinking/C0": [j["sid"] for j in jobs if j["run"].startswith("E1/")]}, with_reasoning=True); b.jobs_file(B / "jobs_ask2.jsonl", jobs); print(n_pairs, "pairs;", len(jobs), "jobs", {t: sum(j["tag"] == t for j in jobs) for t in ("E11", "first", "swap", "err")})


if __name__ == "__main__":
    main()
