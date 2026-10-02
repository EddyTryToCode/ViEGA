"""Gemini-assisted labeling: visual-type tagging (v1 prompt, for consistency) and the LLM-judge
that applies annotation codebook v2. LLM labels are a measured second rater, never the gold standard.

Outputs (append-only, resume by sample_id):
    diagnosis/data/visual_tags_cache.json          (merged in place, existing keys untouched)
    results/thesis/labels/judge_<model>_<source>.jsonl
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from src.thesis import data, paths
from src.thesis.client import ChatClient
from src.thesis.prompts import Prompt
from src.thesis.runner import _run_many, append_jsonl, completed_ids, parse_json_object

# --- Visual tagging: verbatim copy of TAGGING_PROMPT in notebooks/Diagnosis_01_Failure_Universe.ipynb ---
VALID_VISUAL_TYPES = ["chart", "table", "diagram", "map", "traffic_scene", "photo", "symbolic_or_abstract", "multi_region"]
VALID_QUESTION_TYPES = ["lookup", "comparison", "numerical", "spatial", "trend", "multi_step", "rule_based"]
TAGGING_PROMPT = f"""Bạn là chuyên gia phân loại dữ liệu đa phương thức chuẩn quốc tế cho bộ đánh giá VMMU.
Nhiệm vụ: Quan sát hình ảnh và câu hỏi trắc nghiệm tiếng Việt đi kèm, sau đó phân loại chính xác:

1. visual_type: Chỉ chọn 1 giá trị duy nhất trong danh sách sau:
{json.dumps(VALID_VISUAL_TYPES, ensure_ascii=False)}

2. question_type: Chỉ chọn 1 giá trị duy nhất trong danh sách sau:
{json.dumps(VALID_QUESTION_TYPES, ensure_ascii=False)}

LƯU Ý: Chỉ phân loại dạng hình ảnh và dạng câu hỏi, TUYỆT ĐỐI KHÔNG giải đề hay đưa ra đáp án câu hỏi.

Định dạng trả về JSON thuần túy (strict JSON):
{{
  "visual_type": "<chọn_1_từ_danh_sách>",
  "question_type": "<chọn_1_từ_danh_sách>",
  "reason": "<giải thích ngắn gọn 1 câu bằng tiếng Việt tại sao chọn loại visual_type và question_type đó>"
}}
"""


async def tag_visual(client: ChatClient, items: Dict[str, data.Item], ids: Iterable[str]) -> int:
    cache_path = paths.VISUAL_TAGS_CACHE
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    todo = [s for s in ids if s not in cache]

    async def worker(sid: str) -> None:
        it = items[sid]
        r = await client.chat(Prompt(f"{TAGGING_PROMPT}\nĐề bài: {it.prompt}", [it.page_image], "tag"))
        obj = parse_json_object(r.content) or {}
        vt, qt = obj.get("visual_type"), obj.get("question_type")
        if vt not in VALID_VISUAL_TYPES or qt not in VALID_QUESTION_TYPES:
            return  # left untagged; never fall back to a heuristic label
        cache[sid] = {"visual_type": vt, "question_type": qt, "reason": obj.get("reason", ""), "tagger": client.spec.model_id,
                      "tagged_utc": datetime.now(timezone.utc).isoformat()}

    await _run_many(todo, worker, "tag-visual")
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return len([s for s in todo if s in cache])


# --- LLM-judge applying codebook v2 ---
JUDGE_PROMPT = """Bạn là chuyên gia chấm lỗi cho nghiên cứu chẩn đoán mô hình thị giác–ngôn ngữ trên đề thi tiếng Việt.
Ảnh là một câu hỏi trắc nghiệm. Một mô hình (Qwen3-VL-8B-Thinking) đã trả lời SAI. Hãy chẩn đoán lỗi theo đúng quy trình sau.

BƯỚC 1 — item_validity: VALID | QUESTIONABLE_GT (bạn tin đáp án chuẩn sai; ghi lý do cụ thể) | AMBIGUOUS_ITEM (đề thiếu dữ kiện/mờ/nhiều đáp án hợp lý).
Nếu khác VALID: primary_failure = NOT_A_MODEL_FAILURE.
BƯỚC 2 — Tự giải đề. Liệt kê 2–6 dữ kiện nguyên tử cần thiết, mỗi dữ kiện có nguồn: T (chữ trong đề/phương án), V (dữ kiện thị giác: số, nhãn, ký hiệu, vị trí, giá trị bảng/biểu đồ), K (kiến thức môn học/luật).
BƯỚC 3 — Với mỗi dữ kiện, đối chiếu reasoning của mô hình: OK | MISREAD (nêu sai) | MISSED (không nhắc tới dù cần) | MISINTERP (đọc đúng nhưng hiểu sai quan hệ: trục, chú thích, chiều, đơn vị) | WRONG_KNOWLEDGE (sai/thiếu kiến thức ngoài ảnh) | UNCLEAR.
BƯỚC 4 — primary_failure = nút thắt SỚM NHẤT, theo thứ tự kiểm tra:
  kết luận đúng trong reasoning nhưng ghi sai chữ cái → E6
  dữ kiện T bị MISREAD/MISSED → E1-T
  dữ kiện V bị MISREAD → E1-V
  dữ kiện V bị MISSED hoặc dùng sai vùng/dữ kiện → E2/E3 (ghi e2e3_scope TEXT hoặc VISUAL)
  có MISINTERP → E4
  có WRONG_KNOWLEDGE → EK
  mọi dữ kiện OK nhưng tính toán/logic sai → E5
  reasoning lặp vòng/dao động/bị cắt ở trần token mà không có kết luận được chứng minh, và không có lỗi nào ở trên trước đó → E8
  không xác định được → UNCERTAIN (uncertain_reason: U1 reasoning quá dài/rối, U2 không tự giải được, U3 nhiều lỗi khả dĩ)
secondary_failure: tuỳ chọn, có thể dùng E7 (mô hình thấy mâu thuẫn mà vẫn chốt).
BƯỚC 5 — minimal_intervention (ít nhất để mô hình làm đúng): TEXT_OCR | ZOOM_CROP | DESCRIPTION | REASONING_SCAFFOLD | MORE_BUDGET | KNOWLEDGE_HINT | NONE_POSSIBLE.
confidence: HIGH chỉ khi chép được NGUYÊN VĂN câu trong reasoning chứa lỗi đầu tiên vào evidence_quote; MEDIUM nếu suy ra nhưng không có câu duy nhất; LOW nếu phỏng đoán.

Trả về DUY NHẤT một JSON:
{"item_validity": "...", "required_evidence": [{"src": "T|V|K", "fact": "...", "status": "..."}], "primary_failure": "...",
 "e2e3_scope": "TEXT|VISUAL|-", "secondary_failure": "", "uncertain_reason": "", "minimal_intervention": "...",
 "confidence": "...", "evidence_quote": "...", "notes": "..."}
"""

HEAD_CHARS, TAIL_CHARS = 4000, 10000


def truncate_reasoning(text: str) -> str:
    if len(text) <= HEAD_CHARS + TAIL_CHARS:
        return text
    cut = len(text) - HEAD_CHARS - TAIL_CHARS
    return f"{text[:HEAD_CHARS]}\n...[đã lược bỏ {cut} ký tự ở giữa]...\n{text[-TAIL_CHARS:]}"


def judge_context(sid: str, ground_truth: str, model_answer: Any, reasoning: str, tokens: int, description: Optional[str]) -> str:
    parts = [
        JUDGE_PROMPT,
        f"\nĐÁP ÁN CHUẨN (GT): {ground_truth}",
        f"ĐÁP ÁN CỦA MÔ HÌNH: {model_answer}",
        f"SỐ TOKEN OUTPUT: {tokens}" + (" (đã dùng hết thinking budget 12.000 token: suy luận bị ép dừng, đáp án đưa ra khi chưa giải xong)" if tokens >= data.BUDGET_EXHAUSTED_TOKENS else ""),
    ]
    if description:
        parts.append(f"MÔ TẢ HÌNH DO NGƯỜI VIẾT (tham khảo): {description}")
    parts.append(f"\nREASONING CỦA MÔ HÌNH:\n<<<\n{truncate_reasoning(reasoning)}\n>>>")
    return "\n".join(parts)


def judge_targets(source: str) -> List[Dict[str, Any]]:
    """'v2' = the 100-case blind set; 'gold' = the 168 failure cases of the v1 gold sheet (calibration)."""
    base = data.load_predictions(paths.BASELINE_THINKING_PREDICTIONS)
    if source == "v2":
        js = (paths.BASE_DIR / "diagnosis" / "annotations_v2" / "items.js").read_text(encoding="utf-8")
        recs = json.loads(js[js.index("["): js.rindex("]") + 1])
        return [{"sample_id": r["sample_id"], "description": r.get("human_description")} for r in recs]
    if source == "gold":
        rows = list(csv.DictReader(open(paths.GOLD_ANNOTATIONS, encoding="utf-8-sig")))
        return [{"sample_id": r["sample_id"], "description": None} for r in rows if r["case_type"] == "FAILURE" and r["sample_id"] in base]
    raise ValueError(source)


async def run_judge(client: ChatClient, source: str, limit: Optional[int] = None) -> Path:
    targets = judge_targets(source)[: limit or None]
    out = paths.RESULTS_DIR / "labels" / f"judge_{client.spec.key}_{source}.jsonl"
    done = completed_ids(out)
    todo = [t for t in targets if t["sample_id"] not in done]
    base = data.load_predictions(paths.BASELINE_THINKING_PREDICTIONS)
    items = data.load_items([t["sample_id"] for t in todo]) if todo else {}

    async def worker(t: Dict[str, Any]) -> None:
        sid = t["sample_id"]
        b, it = base[sid], items[sid]
        tokens = int(float(b.get("completion_tokens") or 0))
        text = judge_context(sid, it.ground_truth, b.get("parsed_answer"), b.get("raw_output") or "", tokens, t["description"])
        try:
            r = await client.chat(Prompt(text, [it.page_image], "judge"))
            obj = parse_json_object(r.content)
            append_jsonl(out, {"sample_id": sid, "annotator": f"llm:{client.spec.model_id}", "codebook": "v2", **(obj or {}),
                               "parse_ok": obj is not None, "raw": None if obj else r.content, "cost_usd": r.cost_usd,
                               "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                               "created_utc": datetime.now(timezone.utc).isoformat()})
        except Exception as e:
            append_jsonl(out.with_suffix(".errors.jsonl"), {"sample_id": sid, "error": repr(e)})

    await _run_many(todo, worker, f"judge/{source}")
    return out
