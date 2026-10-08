"""Integrity checks for run outputs (guards against "phantom" results). Exit code 1 if any hard check fails.

Run: python scripts/validate_runs.py            (all runs under results/thesis/runs)
Hard checks (FAIL): mock/empty records, duplicate ids, score mismatch vs re-scoring, GT mismatch vs VMMU,
wrong #images for the condition, answer-leaking IDs in outputs, missing tokens/latency.
Soft checks (WARN): degenerate answer distribution, identical reasoning across conditions, missing reasoning,
mixed server configs inside one experiment, unparsed answers.
"""
from __future__ import annotations

import collections
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluation.scorer import check_answer_correctness, extract_answer_from_text  # noqa: E402
from src.thesis import data, paths  # noqa: E402

EXPECTED_IMAGES = {"C0": 1, "C1": 1, "C2": 1, "C3": 0, "C4": 0, "C5": 0, "I1": 1, "I2": 1, "I3": 1, "I4": 2, "I5": 0, "I7": 1, "I8": 1, "I9": 1, "SC1": 1, "SC2": 1, "SC3": 1, "SC4": 1, "SC5": 1, "EN": 1}


def main() -> int:
    gt = {r["ID"]: (str(r["ground_truth"]).strip(), data.as_bool(r["multiple_question"]))
          for split in ("full_vqa", data.MMMU_PRO_SPLIT) if any(paths.DATA_DIR.glob(f"{split}-*.parquet"))
          for r in data.read_rows(split, columns=["ID", "ground_truth", "multiple_question"])}
    fails, warns = [], []
    reasoning_hash = collections.defaultdict(dict)   # (exp, model) -> {sample_id: {cond: hash}}
    tags_by_exp = collections.defaultdict(set)
    for f in sorted(paths.RUNS_DIR.glob("**/predictions.jsonl")):
        rel = f.parent.relative_to(paths.RUNS_DIR)
        rows = data.load_jsonl(f)
        name = str(rel)
        cond = rel.name.split("__")[0]
        exp, model = rel.parts[0], rel.parts[1] if len(rel.parts) > 2 else ""
        ids = [r["sample_id"] for r in rows]
        n = len(rows)
        line = f"{name:40s} n={n:4d}"
        # hard checks
        dup = n - len(set(ids))
        if dup:
            fails.append(f"{name}: {dup} duplicate sample_ids")
        mock = sum(1 for r in rows if r.get("backend") == "mock" or r.get("provider") == "mock" or r.get("model") == "mock")
        if mock and exp != "SMOKE":
            fails.append(f"{name}: {mock} mock records")
        empty = [r for r in rows if not (r.get("raw_output") or "").strip()]
        real_trunc = [r for r in empty if r.get("finish_reason") == "length" and len(r.get("reasoning_content") or "") > 1000]
        if len(empty) - len(real_trunc):
            fails.append(f"{name}: {len(empty) - len(real_trunc)} empty outputs without evidence of a real generation")
        if real_trunc:
            warns.append(f"{name}: {len(real_trunc)} genuine truncations (finish=length, long reasoning, no answer -> counted wrong)")
        no_tok = sum(1 for r in rows if not r.get("completion_tokens") or not r.get("latency_ms"))
        if no_tok:
            fails.append(f"{name}: {no_tok} records without tokens/latency")
        rescore_bad = gt_bad = leak = img_bad = unparsed = 0
        for r in rows:
            g, multi = gt[r["sample_id"]]
            if str(r.get("ground_truth")).strip() != g:
                gt_bad += 1
            parsed = extract_answer_from_text(r.get("raw_output"))
            if parsed != r.get("parsed_answer") or check_answer_correctness(parsed, g, is_multiple_choice=multi) != bool(r.get("is_correct")):
                rescore_bad += 1
            if parsed is None:
                unparsed += 1
            if "_key_" in (r.get("raw_output") or "") or "_key_" in (r.get("reasoning_content") or ""):
                leak += 1
            exp_img = EXPECTED_IMAGES.get(cond)
            if exp_img is not None and r.get("n_images") is not None and r["n_images"] != exp_img and r.get("condition") != "I4-fallback":
                img_bad += 1
            rc = r.get("reasoning_content") or ""
            if rc:
                reasoning_hash[(exp, model)].setdefault(r["sample_id"], {})[name] = hashlib.md5(rc.encode()).hexdigest()
            tags_by_exp[exp].add(r.get("server_tag") or "untagged(pre-tag run)")
        for cnt, msg in ((gt_bad, "GT differs from VMMU"), (rescore_bad, "score/parse differs on re-scoring"),
                         (leak, "outputs contain answer-leaking IDs"), (img_bad, "wrong #images for condition")):
            if cnt:
                fails.append(f"{name}: {cnt} {msg}")
        # soft checks
        dist = collections.Counter(r.get("parsed_answer") for r in rows)
        top, top_n = dist.most_common(1)[0]
        if n >= 30 and top_n / n > 0.6:
            warns.append(f"{name}: degenerate answers ({top!r} = {top_n}/{n})")
        no_rc = sum(1 for r in rows if len(r.get("reasoning_content") or "") < 50)
        if no_rc and model == "thinking":
            warns.append(f"{name}: {no_rc} records without a reasoning trace")
        if unparsed:
            warns.append(f"{name}: {unparsed} unparsed answers (counted wrong)")
        acc = sum(bool(r.get("is_correct")) for r in rows) / n if n else 0
        med_tok = sorted(r.get("completion_tokens", 0) for r in rows)[n // 2] if n else 0
        print(f"{line} acc={acc:.3f} median_tokens={med_tok:5d} answers={dict(dist.most_common(4))}")
    for (exp, model), per_item in reasoning_hash.items():
        same = sum(1 for conds in per_item.values() if len(conds) > 1 and len(set(conds.values())) < len(conds))
        if same:
            warns.append(f"{exp}/{model}: {same} items with byte-identical reasoning across conditions")
    for exp, tags in tags_by_exp.items():
        if len(tags) > 1:
            warns.append(f"{exp}: mixed server configs {sorted(tags)}")
    print("\nFAIL:" if fails else "\nFAIL: none")
    for m in fails:
        print("  -", m)
    print("WARN:" if warns else "WARN: none")
    for m in warns:
        print("  -", m)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
