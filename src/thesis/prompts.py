"""Prompt templates for diagnostic conditions (C0-C5) and test-time interventions (I1-I5).

Templates reuse VMMU's own wording so that human-variant prompts for C1/C2 are byte-identical
to VMMU's ``cropped_random_subset_vqa(_description)`` prompts; auto variants use the same
templates with different content, which is what makes the fidelity comparison (gate G1) fair.

Every template carries a version string; bump it whenever wording changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from src.thesis.data import DESCRIPTION_MARKER, Item, Variant

PROMPT_VERSION = "thesis-v1.0"

C1_LEAD = "Dựa vào thông tin trong hình để trả lời câu hỏi trắc nghiệm ở trên."
C2_LEAD = "Dựa vào hình ảnh và phần mô tả để trả lời câu hỏi trắc nghiệm phía trên."
C3_LEAD = "Dựa vào phần mô tả để trả lời câu hỏi trắc nghiệm phía trên."
C4_LEAD = "Trả lời câu hỏi trắc nghiệm ở trên."

# Verbatim copy of build_p2_prompt() in notebooks/Diagnosis_02_Probe_Pilot.ipynb (P2 pilot).
P2_SUFFIX = (
    "\n\nYÊU CẦU: Hãy quan sát thật kỹ hình ảnh và trả lời câu hỏi trên theo đúng khung cấu trúc sau đây:\n"
    "1. Bằng chứng liên quan: (Nêu rõ các chi tiết, đối tượng, hình vẽ hoặc số liệu hiển thị trong ảnh trực tiếp liên quan đến câu hỏi)\n"
    "2. Thông tin chính: (Trích xuất các giá trị, đặc điểm hoặc quan hệ cốt lõi thu thập được từ các bằng chứng trên)\n"
    "3. Tóm tắt lý luận: (Trình bày ngắn gọn các bước suy luận logic hoặc tính toán dựa trên các thông tin đã thu thập)\n"
    "4. Đáp án cuối cùng: {X} (Ghi chữ cái hoặc chữ số của phương án bạn chọn trong dấu ngoặc nhọn, ví dụ: {A}, {B}, {C}, {D} hoặc {1}, {2}, {3}, {4})"
)

# I1: answer-commitment control for P2 (adds no reasoning structure).
COMMIT_SUFFIX = (
    "\n\nHãy kiểm tra lại câu trả lời của bạn trước khi kết thúc, "
    "sau đó ghi DUY NHẤT một đáp án cuối cùng trong dấu ngoặc nhọn ở cuối câu trả lời."
)

# Verbatim VMMU OCR prompt (VMMU/dataset/metadata/random_subset_ocr.json, vn_prompt).
VMMU_OCR_PROMPT = (
    'Thực hiện OCR trên hình ảnh và trả về kết quả theo định dạng JSON sau:\n{\n"Text": ""Chỉ trích xuất phần văn bản, '
    "bỏ qua hình vẽ và bảng biểu. Sử dụng ký hiệu toán học Unicode (ví dụ: √, π) và '/' cho phân số (ví dụ: 1/5).\",\n"
    '"Image description": "Nếu có hình vẽ hoặc bảng biểu, mô tả chúng bằng tiếng Việt; nếu không có, để trống."\n}'
)

# I4 tool step: the model localizes the visual evidence it needs (self-zoom).
BBOX_PROMPT = (
    "Hình ảnh là một câu hỏi trắc nghiệm. Hãy xác định vùng chứa hình vẽ, bảng, biểu đồ hoặc chi tiết hình ảnh "
    "cần quan sát để trả lời câu hỏi (không bao gồm phần chữ của đề bài nếu có thể). "
    'Chỉ trả về JSON duy nhất dạng {"bbox_2d": [x1, y1, x2, y2]} với toạ độ chuẩn hoá trong khoảng 0-1000.'
)

# L1 (prompt-language control): VMMU's own English instruction, verbatim from
# VMMU/dataset/metadata/full_vqa.json (en_prompt), keyed by the matching vn_prompt.
EN_PROMPTS = {
    "Trả lời câu hỏi trắc nghiệm trong hình. Ghi đáp án bạn chọn trong dấu ngoặc nhọn với chữ cái tương ứng, ví dụ: {Z}.":
        "Answer the multiple-choice question in the image. Put your choice in curly brackets with the option letter, e.g., {Z}",
    "Trả lời câu hỏi trắc nghiệm trong hình. Ghi đáp án bạn chọn trong dấu ngoặc nhọn với số tương ứng, ví dụ: {9}.":
        "Answer the multiple-choice question in the image. Put your choice in curly brackets with the option number, e.g., {9}",
    "Trả lời các câu hỏi trắc nghiệm trong hình. Liệt kê các đáp án bạn chọn trong dấu ngoặc nhọn, sử dụng chữ cái, ví dụ: {Y, Z}.":
        "Answer the multiple-choice questions in the image. List your choices in curly brackets using option letters, e.g., {Y, Z}.",
}

MEMORY_LEAD = ("Kinh nghiệm từ các câu hỏi khác đã được giải trước đây (chỉ để tham khảo, có thể không liên quan "
               "trực tiếp; hãy tự giải câu hỏi trong hình):")
I3_TEXT_HEADER = "Văn bản đề bài được trích xuất tự động từ hình (có thể có lỗi):"
I4_LEAD = "Hình thứ nhất là toàn bộ câu hỏi; hình thứ hai là vùng hình ảnh được phóng to. Trả lời câu hỏi trắc nghiệm trong hình."

# Auto-variant generation (Gemini). Gemini returns box_2d as [ymin, xmin, ymax, xmax] in 0-1000.
VARIANT_GEN_PROMPT = (
    "Bạn được cho ảnh chụp một câu hỏi trắc nghiệm tiếng Việt gồm phần chữ (đề bài, các phương án) và phần hình "
    "(hình vẽ, bảng, biểu đồ, biển báo...). Trả về DUY NHẤT một JSON với các trường:\n"
    '1. "question_text": chép NGUYÊN VĂN toàn bộ phần chữ của câu hỏi và các phương án, giữ xuống dòng; '
    "dùng ký hiệu toán Unicode và '/' cho phân số; không thêm, không bớt, không giải.\n"
    '2. "box_2d": hộp bao [ymin, xmin, ymax, xmax] (chuẩn hoá 0-1000) của phần hình cần quan sát; '
    "nếu có nhiều vùng hình, lấy hộp bao chung; nếu không có hình, trả về null.\n"
    '3. "neutral_description": mô tả KHÁCH QUAN, đầy đủ nội dung phần hình bằng tiếng Việt (số liệu, nhãn, '
    "ký hiệu, vị trí, quan hệ không gian, giá trị trong bảng/biểu đồ). TUYỆT ĐỐI KHÔNG suy luận, không tính toán, "
    "không so sánh với các phương án, không nêu hay gợi ý đáp án.\n"
    'Không viết gì ngoài JSON.'
)


@dataclass
class Prompt:
    """A rendered request: text plus ordered images (raw bytes)."""

    text: str
    images: List[bytes] = field(default_factory=list)
    condition: str = ""
    version: str = PROMPT_VERSION


def _text_block(question: str, lead: str, instruction: str, description: Optional[str] = None) -> str:
    parts = [question.strip()]
    if description is not None:
        parts.append(f"{DESCRIPTION_MARKER} {description.strip()}")
    parts.append(f"{lead} {instruction}")
    return "\n".join(parts)


def build_condition(condition: str, item: Item, variant: Optional[Variant] = None) -> Prompt:
    """Render a diagnostic condition. C0 needs only the item; C1-C4 need a variant."""
    if condition == "C0":
        return Prompt(text=item.prompt, images=[item.page_image], condition="C0")
    if variant is None:
        raise ValueError(f"{condition} requires a variant")
    instr = item.instruction
    if condition == "C1":
        if variant.crop_image is None:
            raise ValueError(f"No crop for {item.sample_id}")
        return Prompt(_text_block(variant.question_text, C1_LEAD, instr), [variant.crop_image], "C1")
    if condition == "C2":
        if variant.crop_image is None or not variant.description:
            raise ValueError(f"C2 needs crop and description for {item.sample_id}")
        return Prompt(_text_block(variant.question_text, C2_LEAD, instr, variant.description), [variant.crop_image], "C2")
    if condition in ("C3", "C5"):
        if not variant.description:
            raise ValueError(f"{condition} needs a description for {item.sample_id}")
        return Prompt(_text_block(variant.question_text, C3_LEAD, instr, variant.description), [], condition)
    if condition == "C4":
        return Prompt(_text_block(variant.question_text, C4_LEAD, instr), [], "C4")
    raise ValueError(f"Unknown condition {condition}")


def build_intervention(name: str, item: Item, tool_output: Optional[dict] = None, crop: Optional[bytes] = None) -> Prompt:
    """Render the final answering request of an intervention.

    I1/I2 use only the item; I3/I5 need ``tool_output`` from the OCR step
    ({'text': ..., 'description': ...}); I4 needs the self-selected ``crop``.
    """
    if name == "I1":
        return Prompt(item.prompt + COMMIT_SUFFIX, [item.page_image], "I1")
    if name == "I2":
        return Prompt(item.prompt.strip() + P2_SUFFIX, [item.page_image], "I2")
    if name == "I7":
        return Prompt(item.prompt, [item.page_image], "I7")
    if name == "I3":
        text = (tool_output or {}).get("text", "").strip()
        body = f"{I3_TEXT_HEADER}\n{text}\n\n{item.prompt}"
        return Prompt(body, [item.page_image], "I3")
    if name == "VW":  # đổi góc nhìn: text read by an outside OCR model, same page, same instruction
        return Prompt(f"{I3_TEXT_HEADER}\n{(tool_output or {}).get('text', '').strip()}\n\n{item.prompt}", [item.page_image], "VW")
    if name == "I4":
        if crop is None:
            return Prompt(item.prompt, [item.page_image], "I4-fallback")
        return Prompt(f"{I4_LEAD} {item.instruction}", [item.page_image, crop], "I4")
    if name == "EN":  # L1: same page, English instruction
        return Prompt(EN_PROMPTS[item.prompt], [item.page_image], "EN")
    if name.startswith("SC"):  # self-consistency sample k: original prompt, sampled decoding (overrides in runner)
        return Prompt(item.prompt, [item.page_image], name)
    if name in ("I8", "I9"):  # experience memory: I8 = retrieved similar past escalations, I9 = random ones (control)
        return Prompt(f"{MEMORY_LEAD}\n{(tool_output or {}).get('memory', '')}\n\n{item.prompt}", [item.page_image], name)
    if name == "I5":
        out = tool_output or {}
        text = _text_block(out.get("text", ""), C3_LEAD, item.instruction, out.get("description") or "(không có hình)")
        return Prompt(text, [], "I5")
    raise ValueError(f"Unknown intervention {name}")


def tool_prompt(name: str, item: Item) -> Prompt:
    """Tool-step requests (served by the cheap Instruct model)."""
    if name == "ocr":
        return Prompt(VMMU_OCR_PROMPT, [item.page_image], "tool-ocr")
    if name == "bbox":
        return Prompt(BBOX_PROMPT, [item.page_image], "tool-bbox")
    if name == "variant":
        return Prompt(VARIANT_GEN_PROMPT, [item.page_image], "variant-gen")
    raise ValueError(f"Unknown tool {name}")
