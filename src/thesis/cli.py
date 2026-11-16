"""Command-line entry point.

Examples:
    python -m src.thesis.cli build-sets
    python -m src.thesis.cli run-condition --exp E1 --set H --condition C1 --source human --model thinking --limit 5
    python -m src.thesis.cli run-intervention --exp E2 --set H --name I3 --model thinking --tool-model instruct
    python -m src.thesis.cli gen-variants --set H+F --limit 5
    python -m src.thesis.cli status
"""
from __future__ import annotations

import argparse
import hashlib
import asyncio
import json
import os
from typing import Dict, List

from src.thesis import data, paths
from src.thesis.client import ChatClient, CostTracker, load_model_specs
from src.thesis.runner import run_condition, run_intervention


def _ids_for(set_name: str, failures_only: bool, limit: int | None, budget_exhausted_only: bool = False,
             correct_only: bool = False, ref_run: str | None = None) -> List[str]:
    """Select item ids. Correctness and budget exhaustion come from the old baseline run, or from
    ``ref_run`` (a runs/ subdir such as E3/thinking/C0) - required for set M, which has no baseline."""
    rows = []
    for name in set_name.split("+"):
        rows.extend(data.read_set(name))
    ref = data.load_predictions(paths.RUNS_DIR / ref_run / "predictions.jsonl") if ref_run else None
    if ref is not None:
        rows = [dict(r, baseline_correct=data.is_correct(ref[r["sample_id"]])) for r in rows if r["sample_id"] in ref]
    if failures_only:
        rows = [r for r in rows if not r["baseline_correct"]]
    if correct_only:  # harm-control sample: fixed pseudo-random order so --limit is not biased by set order
        rows = sorted((r for r in rows if r["baseline_correct"]),
                      key=lambda r: hashlib.md5(r["sample_id"].encode()).hexdigest())
    ids = [r["sample_id"] for r in rows]
    if budget_exhausted_only:
        exhausted = set(data.budget_exhausted_ids(predictions=paths.RUNS_DIR / ref_run / "predictions.jsonl" if ref_run else None))
        ids = [i for i in ids if i in exhausted]
    return ids[:limit] if limit else ids


def cmd_build_sets(args: argparse.Namespace) -> None:
    h = data.build_set_h()
    data.write_set(h, paths.SETS_DIR / "H.csv")
    f = data.build_set_f(n=args.f_size, seed=args.seed, iq_floor=args.iq_floor, exclude=[r["sample_id"] for r in h])
    data.write_set(f, paths.SETS_DIR / "F.csv")
    summary = {"H": data.summarize_set(h), "F": data.summarize_set(f), "seed": args.seed}
    (paths.SETS_DIR / "sets_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


SPEND_LEDGER = paths.RESULTS_DIR / "spend_ledger.jsonl"


async def _with_clients(keys: List[str], cap: float):
    """Clients share one tracker. Google-billed models use the persistent 'google' budget
    (cap: GOOGLE_CAP_USD, default $4 of the ~$5 credit) so repeated runs cannot overspend."""
    specs = load_model_specs()
    if any(specs[k].backend == "gemini_openai" for k in keys):
        tracker = CostTracker(cap_usd=float(os.getenv("GOOGLE_CAP_USD", "4.0")), ledger=SPEND_LEDGER, budget="google")
    else:
        tracker = CostTracker(cap_usd=cap, ledger=SPEND_LEDGER, budget="other")
    return {k: ChatClient(specs[k], tracker) for k in keys}, tracker


def _variants(source: str | None, items: Dict[str, data.Item]) -> Dict[str, data.Variant]:
    if source == "human":
        return data.load_human_variants()
    if source == "auto":
        return data.load_auto_variants(items)
    return {}


async def cmd_run_condition(args: argparse.Namespace) -> None:
    ids = _ids_for(args.set, args.failures_only, args.limit, correct_only=args.correct_only, ref_run=args.ref_run)
    items = data.load_items(ids)
    variants = _variants(args.source, items)
    if args.condition != "C0":
        ids = [i for i in ids if i in variants]
    clients, tracker = await _with_clients([args.model], args.cap_usd)
    try:
        path = await run_condition(clients[args.model], args.exp, args.condition, items, variants, args.source, ids, args.set)
    finally:
        await clients[args.model].aclose()
    print(f"wrote {path}  spent=${tracker.spent_usd:.4f}")


async def cmd_run_intervention(args: argparse.Namespace) -> None:
    ids = _ids_for(args.set, args.failures_only, args.limit, args.budget_exhausted_only, args.correct_only, args.ref_run)
    items = data.load_items(ids)
    keys = [args.model] + ([args.tool_model] if args.tool_model else [])
    clients, tracker = await _with_clients(list(dict.fromkeys(keys)), args.cap_usd)
    try:
        path = await run_intervention(clients[args.model], args.exp, args.name, items, ids, clients.get(args.tool_model), args.set)
    finally:
        for c in clients.values():
            await c.aclose()
    print(f"wrote {path}  spent=${tracker.spent_usd:.4f}")


async def cmd_gen_variants(args: argparse.Namespace) -> None:
    from src.thesis.variants_gen import generate

    ids = _ids_for(args.set, False, args.limit)
    items = data.load_items(ids)
    clients, tracker = await _with_clients([args.model], args.cap_usd)
    try:
        await generate(clients[args.model], items, ids)
    finally:
        await clients[args.model].aclose()
    print(f"spent=${tracker.spent_usd:.4f}")


async def cmd_tag_visual(args: argparse.Namespace) -> None:
    from src.thesis.labeling import tag_visual

    rows = []
    for name in args.set.split("+"):
        rows.extend(data.read_set(name))
    ids = [r["sample_id"] for r in rows if not r["visual_type"]][: args.limit or None]
    items = data.load_items(ids)
    clients, tracker = await _with_clients([args.model], args.cap_usd)
    try:
        n = await tag_visual(clients[args.model], items, ids)
    finally:
        await clients[args.model].aclose()
    print(f"tagged {n}/{len(ids)}  budget spent so far=${tracker.spent_usd:.4f}")


async def cmd_judge(args: argparse.Namespace) -> None:
    from src.thesis.labeling import run_judge

    clients, tracker = await _with_clients([args.model], args.cap_usd)
    try:
        out = await run_judge(clients[args.model], args.source, args.limit)
    finally:
        await clients[args.model].aclose()
    print(f"wrote {out}  budget spent so far=${tracker.spent_usd:.4f}")


def cmd_status(args: argparse.Namespace) -> None:
    for pred in sorted(paths.RUNS_DIR.glob("**/predictions.jsonl")) + sorted(paths.RUNS_DIR.glob("tools/**/outputs.jsonl")):
        rows = data.load_jsonl(pred)
        errs = pred.parent / "errors.jsonl"
        n_err = len(data.load_jsonl(errs)) if errs.exists() else 0
        acc = sum(bool(r.get("is_correct")) for r in rows) / len(rows) if rows and "is_correct" in rows[0] else float("nan")
        cost = sum(float(r.get("cost_usd") or 0) for r in rows)
        print(f"{str(pred.parent.relative_to(paths.RUNS_DIR)):55s} n={len(rows):5d} acc={acc:.3f} errors_logged={n_err:4d} cost=${cost:.3f}")


def main() -> None:
    p = argparse.ArgumentParser(prog="thesis")
    sub = p.add_subparsers(dest="cmd", required=True)
    cap_default = float(os.getenv("THESIS_CAP_USD", "10"))

    b = sub.add_parser("build-sets")
    b.add_argument("--f-size", type=int, default=200)
    b.add_argument("--iq-floor", type=int, default=40)
    b.add_argument("--seed", type=int, default=3407)

    for name in ("run-condition", "run-intervention"):
        r = sub.add_parser(name)
        r.add_argument("--exp", required=True)
        r.add_argument("--set", required=True, help="H, F or H+F")
        r.add_argument("--model", required=True)
        r.add_argument("--failures-only", action="store_true")
        r.add_argument("--correct-only", action="store_true", help="baseline-correct items only (harm control)")
        r.add_argument("--ref-run", default=None, help="runs/ subdir whose outcomes define failures/budget exhaustion (default: old baseline)")
        r.add_argument("--limit", type=int)
        r.add_argument("--cap-usd", type=float, default=cap_default)
        if name == "run-condition":
            r.add_argument("--condition", required=True, choices=["C0", "C1", "C2", "C3", "C4", "C5"])
            r.add_argument("--source", choices=["human", "auto"])
        else:
            r.add_argument("--name", required=True, choices=["I1", "I2", "I3", "I4", "I5", "I7", "I8", "I9", "SC1", "SC2", "SC3", "SC4", "SC5", "EN", "VW"])
            r.add_argument("--tool-model")
            r.add_argument("--budget-exhausted-only", action="store_true", help="baseline used >= 12,000 output tokens (I7)")

    g = sub.add_parser("gen-variants")
    g.add_argument("--set", required=True)
    g.add_argument("--model", default="gemini_flash_lite")
    g.add_argument("--limit", type=int)
    g.add_argument("--cap-usd", type=float, default=cap_default)

    t = sub.add_parser("tag-visual", help="tag untagged items of a set (v1 prompt)")
    t.add_argument("--set", required=True)
    t.add_argument("--model", default="gemini_flash")
    t.add_argument("--limit", type=int)
    t.add_argument("--cap-usd", type=float, default=cap_default)

    j = sub.add_parser("judge", help="LLM-judge with codebook v2")
    j.add_argument("--source", required=True, choices=["v2", "gold"])
    j.add_argument("--model", default="gemini_flash")
    j.add_argument("--limit", type=int)
    j.add_argument("--cap-usd", type=float, default=cap_default)

    sub.add_parser("status")
    args = p.parse_args()
    if args.cmd == "build-sets":
        cmd_build_sets(args)
    elif args.cmd == "run-condition":
        asyncio.run(cmd_run_condition(args))
    elif args.cmd == "run-intervention":
        asyncio.run(cmd_run_intervention(args))
    elif args.cmd == "gen-variants":
        asyncio.run(cmd_gen_variants(args))
    elif args.cmd == "tag-visual":
        asyncio.run(cmd_tag_visual(args))
    elif args.cmd == "judge":
        asyncio.run(cmd_judge(args))
    else:
        cmd_status(args)


if __name__ == "__main__":
    main()
