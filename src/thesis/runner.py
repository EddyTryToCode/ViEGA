"""Run diagnostic conditions / interventions and write resumable prediction JSONL with provenance.

Output layout (never overwrites existing artifacts):
    results/thesis/runs/<exp>/<model_key>/<condition>[__<variant_source>]/
        predictions.jsonl   one record per sample (resume key: sample_id)
        errors.jsonl        failed calls (retried on the next invocation)
        run_config.yaml     model spec (no secrets), prompt version, code hash
Tool steps (OCR / bbox for I3-I5) are cached under runs/tools/<model_key>/<tool>/ and reused.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import yaml
from tqdm.asyncio import tqdm_asyncio

from src.benchmark.vmmu_adapter import VMMUAdapter
from src.evaluation.scorer import check_answer_correctness, extract_answer_from_text
from src.thesis import paths
from src.thesis.client import ChatClient, ChatResult
from src.thesis.data import Item, Variant, crop_image, load_jsonl
from src.thesis.prompts import PROMPT_VERSION, Prompt, build_condition, build_intervention, tool_prompt


# I7: same prompt as C0 with a doubled thinking budget (tests whether budget-exhausted failures are compute-bound).
I7_OVERRIDES = {"thinking_budget_tokens": 24000, "max_tokens": 28672}
# Self-consistency (Wang et al., ICLR 2023): k independent samples with stochastic decoding, then majority vote (offline).
SC_OVERRIDES = {"temperature": 0.6, "top_p": 0.95}


def code_hash() -> str:
    h = hashlib.sha256()
    for f in sorted((paths.BASE_DIR / "src" / "thesis").glob("*.py")) + [paths.BASE_DIR / "src" / "evaluation" / "scorer.py"]:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def run_dir(exp: str, model_key: str, condition: str, source: Optional[str] = None) -> Path:
    name = condition if not source else f"{condition}__{source}"
    return paths.RUNS_DIR / exp / model_key / name


def completed_ids(path: Path) -> set:
    return {r["sample_id"] for r in load_jsonl(path)} if path.exists() else set()


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_run_config(out: Path, client: ChatClient, extra: Dict[str, Any]) -> None:
    cfg_path = out / "run_config.yaml"
    if cfg_path.exists():
        return
    spec = asdict(client.spec)
    spec.pop("api_key", None)
    spec.pop("extra_headers", None)
    cfg = {"created_utc": datetime.now(timezone.utc).isoformat(), "prompt_version": PROMPT_VERSION, "code_hash": code_hash(), "model": spec, **extra}
    out.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")


def score(item: Item, result: ChatResult) -> Dict[str, Any]:
    """Official-protocol parse on the final content; reasoning-only parse kept for robustness checks."""
    parsed = extract_answer_from_text(result.content)
    parsed_from_reasoning = None if parsed is not None else extract_answer_from_text(result.reasoning)
    return {
        "parsed_answer": parsed,
        "is_correct": check_answer_correctness(parsed, item.ground_truth, is_multiple_choice=item.multiple_question),
        "parsed_from_reasoning": parsed_from_reasoning,
        "is_correct_lenient": check_answer_correctness(parsed or parsed_from_reasoning, item.ground_truth, is_multiple_choice=item.multiple_question),
    }


async def call_with_truncation_retry(client: ChatClient, prompt: Prompt) -> ChatResult:
    """Mirror the baseline policy: one retry with a larger thinking budget if truncated without an answer."""
    result = await client.chat(prompt)
    fb = client.spec.fallback_thinking_budget_tokens
    if fb and result.truncated and not extract_answer_from_text(result.content):
        retry = await client.chat(prompt, overrides={"thinking_budget_tokens": int(fb)})
        retry.attempts += result.attempts
        return retry
    return result


def make_record(item: Item, client: ChatClient, prompt: Prompt, result: ChatResult, meta: Dict[str, Any]) -> Dict[str, Any]:
    s = score(item, result)
    rec = VMMUAdapter.create_prediction_record(
        sample_id=item.sample_id,
        model_name=client.spec.key,
        prompt_language="en" if prompt.condition == "EN" else "vn",
        raw_output=result.content,
        parsed_answer=s["parsed_answer"],
        ground_truth=item.ground_truth,
        subject=item.subject,
        is_correct=s["is_correct"],
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.prompt_tokens + result.completion_tokens,
        latency_ms=result.latency_ms,
        backend_model_id=client.spec.model_id,
        condition=prompt.condition,
        backend=client.spec.backend,
    )
    rec.update({
        "reasoning_content": result.reasoning,
        "finish_reason": result.finish_reason,
        "truncated": result.truncated,
        "reasoning_tokens": result.reasoning_tokens,
        "parsed_from_reasoning": s["parsed_from_reasoning"],
        "is_correct_lenient": s["is_correct_lenient"],
        "multiple_question": item.multiple_question,
        "cost_usd": result.cost_usd,
        "provider": result.provider,
        "model_reported": result.model_reported,
        "attempts": result.attempts,
        "timings": result.timings,
        "n_images": len(prompt.images),
        "prompt_version": prompt.version,
        "server_tag": os.getenv("THESIS_SERVER_TAG"),  # e.g. kaggle-t4-f16-p2 (backend config provenance)
        "created_utc": datetime.now(timezone.utc).isoformat(),
        **meta,
    })
    return rec


PROGRESS_FILE = paths.RESULTS_DIR / "progress.json"


def _write_progress(desc: str, done: int, total: int, start: int = 0) -> None:
    """Atomic progress snapshot (read by the Kaggle notebook to draw a live tqdm bar)."""
    tmp = PROGRESS_FILE.with_suffix(".tmp")
    PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps({"desc": desc, "done": done, "total": total, "start": start, "utc": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")
    tmp.replace(PROGRESS_FILE)


async def _run_many(ids: List[str], worker: Callable[[str], Any], desc: str, already: int = 0) -> None:
    """Run workers concurrently; progress counts items finished in earlier sessions (``already``)."""
    total, done = len(ids) + already, already
    _write_progress(desc, done, total, already)

    async def tracked(sid: str) -> None:
        nonlocal done
        try:
            await worker(sid)
        finally:
            done += 1
            _write_progress(desc, done, total, already)

    await tqdm_asyncio.gather(*(tracked(sid) for sid in ids), desc=desc)


async def run_condition(
    client: ChatClient,
    exp: str,
    condition: str,
    items: Dict[str, Item],
    variants: Optional[Dict[str, Variant]] = None,
    source: Optional[str] = None,
    ids: Optional[Iterable[str]] = None,
    set_name: str = "",
) -> Path:
    """Run a diagnostic condition (C0..C5) for the given ids; resume-safe."""
    out = run_dir(exp, client.spec.key, condition, source)
    pred_path, err_path = out / "predictions.jsonl", out / "errors.jsonl"
    write_run_config(out, client, {"exp": exp, "condition": condition, "variant_source": source, "set": set_name})
    wanted = list(ids or items)
    todo = [sid for sid in wanted if sid not in completed_ids(pred_path)]

    async def worker(sid: str) -> None:
        try:
            prompt = build_condition(condition, items[sid], (variants or {}).get(sid))
            result = await call_with_truncation_retry(client, prompt)
            append_jsonl(pred_path, make_record(items[sid], client, prompt, result, {"exp": exp, "set": set_name, "variant_source": source}))
        except Exception as e:  # recorded, retried on next invocation
            append_jsonl(err_path, {"sample_id": sid, "error": repr(e), "created_utc": datetime.now(timezone.utc).isoformat()})

    await _run_many(todo, worker, f"{exp}/{client.spec.key}/{condition}", already=len(wanted) - len(todo))
    return pred_path


# ---------------------------------------------------------------------------
# Tool steps and interventions
# ---------------------------------------------------------------------------
def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first JSON object from model text (tolerates code fences / trailing prose)."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start = text.find("{")
        end = text.rfind("}")
        candidate = text[start:end + 1] if 0 <= start < end else None
    if candidate is None:
        return None
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def parse_ocr(text: str) -> Dict[str, str]:
    obj = parse_json_object(text) or {}
    return {"text": str(obj.get("Text") or obj.get("text") or text or "").strip(), "description": str(obj.get("Image description") or obj.get("description") or "").strip()}


def parse_bbox(text: str) -> Optional[List[float]]:
    obj = parse_json_object(text) or {}
    box = obj.get("bbox_2d") or obj.get("bbox")
    if isinstance(box, list) and len(box) == 1 and isinstance(box[0], list):
        box = box[0]
    if isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
        return [float(v) for v in box]
    return None


async def run_tool(client: ChatClient, tool: str, items: Dict[str, Item], ids: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    """Run (or reuse cached) tool step; returns {sample_id: tool record}."""
    out = paths.RUNS_DIR / "tools" / client.spec.key / tool
    path = out / "outputs.jsonl"
    write_run_config(out, client, {"tool": tool})
    done = completed_ids(path)

    async def worker(sid: str) -> None:
        prompt = tool_prompt(tool, items[sid])
        try:
            r = await client.chat(prompt)
            parsed: Dict[str, Any] = parse_ocr(r.content) if tool == "ocr" else {"bbox": parse_bbox(r.content)}
            append_jsonl(path, {"sample_id": sid, "tool": tool, "raw": r.content, **parsed, "prompt_tokens": r.prompt_tokens,
                                "completion_tokens": r.completion_tokens, "cost_usd": r.cost_usd, "latency_ms": r.latency_ms})
        except Exception as e:
            append_jsonl(out / "errors.jsonl", {"sample_id": sid, "error": repr(e)})

    await _run_many([s for s in ids if s not in done], worker, f"tool/{tool}")
    return {r["sample_id"]: r for r in load_jsonl(path)} if path.exists() else {}


_MEMORY = None


def _memory_blocks() -> Dict[str, Any]:
    """Experience-memory prompts built by scripts/build_memory.py (results/thesis/viega/memory_blocks.json)."""
    global _MEMORY
    if _MEMORY is None:
        _MEMORY = json.loads((paths.RESULTS_DIR / "viega" / "memory_blocks.json").read_text(encoding="utf-8"))
    return _MEMORY


_OCR: Optional[Dict[str, str]] = None


def _ocr_texts() -> Dict[str, str]:
    """Text from the outside reader, one JSON line per image, path in THESIS_OCR_FILE."""
    global _OCR
    if _OCR is None:
        _OCR = {}
        with open(os.environ["THESIS_OCR_FILE"], encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                _OCR[r["id"]] = r["text"]
    return _OCR


async def run_intervention(
    answer_client: ChatClient,
    exp: str,
    name: str,
    items: Dict[str, Item],
    ids: Iterable[str],
    tool_client: Optional[ChatClient] = None,
    set_name: str = "",
) -> Path:
    """Run intervention I1..I5, I7. I3/I5 reuse the OCR tool output, I4 the bbox tool output."""
    ids = list(ids)
    tools: Dict[str, Dict[str, Any]] = {}
    if name in ("I3", "I5"):
        tools = await run_tool(tool_client, "ocr", items, ids)
    elif name == "I4":
        tools = await run_tool(tool_client, "bbox", items, ids)

    out = run_dir(exp, answer_client.spec.key, name)
    pred_path, err_path = out / "predictions.jsonl", out / "errors.jsonl"
    write_run_config(out, answer_client, {"exp": exp, "intervention": name, "tool_model": tool_client.spec.key if tool_client else None, "set": set_name})
    todo = [s for s in ids if s not in completed_ids(pred_path)]

    async def worker(sid: str) -> None:
        item = items[sid]
        meta: Dict[str, Any] = {"exp": exp, "set": set_name, "intervention": name}
        try:
            if name in ("I3", "I5"):
                if sid not in tools:
                    raise RuntimeError("missing OCR tool output")
                prompt = build_intervention(name, item, tool_output=tools[sid])
                meta["tool_cost_usd"] = tools[sid].get("cost_usd", 0.0)
            elif name == "I4":
                box = (tools.get(sid) or {}).get("bbox")
                crop = None
                if box:
                    try:
                        crop = crop_image(item.page_image, box)
                    except ValueError:
                        crop = None
                prompt = build_intervention("I4", item, crop=crop)
                meta.update({"tool_bbox": box, "tool_cost_usd": (tools.get(sid) or {}).get("cost_usd", 0.0)})
            elif name == "I7":
                prompt = build_intervention("I7", item)
            elif name == "VW":
                if sid not in _ocr_texts():
                    raise RuntimeError("missing OCR text")
                prompt = build_intervention("VW", item, tool_output={"text": _ocr_texts()[sid]})
            elif name in ("I8", "I9"):
                memory = _memory_blocks()[name][sid]
                prompt = build_intervention(name, item, tool_output={"memory": memory})
                meta.update({"memory_ids": _memory_blocks()[f"{name}_ids"][sid]})
            else:
                prompt = build_intervention(name, item)
            if name == "I7":
                result = await answer_client.chat(prompt, overrides=I7_OVERRIDES)
            elif name == "VW":
                meta.update({"sc_sample": 1, "sc_overrides": SC_OVERRIDES | {"seed": 3408}})
                result = await answer_client.chat(prompt, overrides=SC_OVERRIDES | {"seed": 3408})
            elif name.startswith("SC"):
                k = int(name[2:])
                meta.update({"sc_sample": k, "sc_overrides": SC_OVERRIDES | {"seed": 3407 + k}})
                result = await answer_client.chat(prompt, overrides=SC_OVERRIDES | {"seed": 3407 + k})
            else:
                result = await call_with_truncation_retry(answer_client, prompt)
            append_jsonl(pred_path, make_record(item, answer_client, prompt, result, meta))
        except Exception as e:
            append_jsonl(err_path, {"sample_id": sid, "error": repr(e), "created_utc": datetime.now(timezone.utc).isoformat()})

    await _run_many(todo, worker, f"{exp}/{answer_client.spec.key}/{name}", already=len(ids) - len(todo))
    return pred_path
