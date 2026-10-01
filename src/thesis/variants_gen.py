"""Generate auto variants (question_text, visual_bbox, neutral_description) with a VLM.

Output: results/thesis/variants/auto_variants.jsonl (append-only, resume by sample_id).
Leakage control (pre-registered): descriptions containing answer-revealing cues are flagged;
strong cues mark the record ``excluded`` so C2/C3 skip it (see docs/analysis_plan_prereg.md §2b).
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from src.thesis import paths
from src.thesis.client import ChatClient
from src.thesis.data import Item
from src.thesis.prompts import tool_prompt
from src.thesis.runner import _run_many, append_jsonl, completed_ids, parse_json_object

# Strong = the description asserts an answer. Merely naming options is legitimate when options are pictures (IQTest).
STRONG_LEAK = [  # keywords case-insensitive, option letters case-sensitive; option lists ("A, B, C, D") are not leaks
    r"(?i:đáp án)\s*(?i:đúng|chính xác|cần chọn|là|:)",
    r"(?<!lựa )(?<!Lựa )(?i:nên\s+)?(?i:chọn)\s+(?:(?i:phương án)\s+)?[A-F1-9]\b(?!\s*,)",
    r"(?i:phương án)\s+[A-F1-9]\s+(?:(?i:là)\s+)?(?i:đúng|phù hợp|chính xác|thoả mãn|thỏa mãn)",
    r"\{[A-F](?:,\s*[A-F])*\}|\{[1-4]\}",
]
WEAK_LEAK = [r"\bvì vậy\b", r"\bdo đó\b", r"\bsuy ra\b", r"\bkết luận\b", r"\bnên\s+(?:là|chọn)\b"]


def leak_flags(description: Optional[str]) -> Dict[str, List[str]]:
    text = description or ""
    return {
        "strong": [p for p in STRONG_LEAK if re.search(p, text)],
        "weak": [p for p in WEAK_LEAK if re.search(p, text, re.I)],
    }


def to_xyxy(box_2d: Any) -> Optional[List[float]]:
    """Gemini box_2d [ymin, xmin, ymax, xmax] (0-1000) -> [x0, y0, x1, y1] (0-1000)."""
    if isinstance(box_2d, list) and len(box_2d) == 1 and isinstance(box_2d[0], list):
        box_2d = box_2d[0]
    if not (isinstance(box_2d, list) and len(box_2d) == 4 and all(isinstance(v, (int, float)) for v in box_2d)):
        return None
    ymin, xmin, ymax, xmax = (float(v) for v in box_2d)
    return [xmin, ymin, xmax, ymax]


def reflag(path=None) -> dict:
    """Recompute leak flags/exclusion on stored records (no regeneration); keeps a one-time backup."""
    import json
    import shutil

    path = path or paths.VARIANTS_DIR / "auto_variants.jsonl"
    backup = path.with_suffix(".flags_v1.jsonl")
    if not backup.exists():
        shutil.copy(path, backup)
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    for r in rows:
        r["leak_flags"] = leak_flags(r.get("neutral_description"))
        r["excluded"] = bool(r["leak_flags"]["strong"]) or not r.get("question_text")
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"n": len(rows), "strong": sum(bool(r["leak_flags"]["strong"]) for r in rows), "excluded": sum(r["excluded"] for r in rows)}


async def generate(client: ChatClient, items: Dict[str, Item], ids: Iterable[str]) -> None:
    path = paths.VARIANTS_DIR / "auto_variants.jsonl"
    done = completed_ids(path)

    async def worker(sid: str) -> None:
        try:
            r = await client.chat(tool_prompt("variant", items[sid]))
            obj = parse_json_object(r.content) or {}
            desc = obj.get("neutral_description")
            flags = leak_flags(desc)
            rec = {
                "sample_id": sid,
                "question_text": str(obj.get("question_text") or "").strip(),
                "visual_bbox": to_xyxy(obj.get("box_2d")),
                "neutral_description": (str(desc).strip() if desc else None),
                "leak_flags": flags,
                "excluded": bool(flags["strong"]) or not obj.get("question_text"),
                "generator": client.spec.model_id,
                "raw": r.content if not obj else None,
                "cost_usd": r.cost_usd,
                "created_utc": datetime.now(timezone.utc).isoformat(),
            }
            append_jsonl(path, rec)
        except Exception as e:
            append_jsonl(paths.VARIANTS_DIR / "errors.jsonl", {"sample_id": sid, "error": repr(e)})

    await _run_many([s for s in ids if s not in done], worker, "variants")
