"""Các hàm dùng chung cho mọi script trong thư mục DEMO.

Mục đích: các script demo chỉ ĐỌC kết quả đã lưu trong kho, không gọi mô hình, không cần GPU, không cần khóa API.
Mọi đường dẫn tính từ gốc kho, nên chạy được từ bất kỳ thư mục nào:
    python DEMO/04_mot_cau_tu_dau_den_cuoi.py
    cd DEMO && python 04_mot_cau_tu_dau_den_cuoi.py

Các tệp dữ liệu chính được dùng:
- results/thesis/viega/final_bench_v1_0_scores.npz
    Điểm của từng câu trên bộ chuẩn tổng hợp, với nhãn đã kiểm. Gồm 2.112 câu: 417 câu VMMU, 1.195 câu EXAMS-V
    và 500 câu MMMU-Pro. Mọi công cụ và bộ gộp được học trên phần Học và Chọn, rồi áp lên các câu này.
    Các cột:
      sid           mã câu
      set           tên bộ đề
      y             1 nếu Qwen trả lời sai theo nhãn đã kiểm
      gw            1 nếu Gemini trả lời sai
      tool_pre      Dò-trước, đọc trạng thái ẩn ở token cuối của đề
      tool_end      Dò-sau, đọc trạng thái ẩn ở dấu { của đáp án
      tool_entropy  entropy token kiểu DeepConf
      tool_token    số token suy nghĩ
      tool_text     điểm từ chữ của lời giải
      tool_self     Tự chấm, hỏi lại mô hình đúng hay sai
      P0            xác suất sai của bộ gộp ba công cụ
      P1            xác suất sai của bộ gộp năm công cụ, đây là p̂ của tác tử
- results/thesis/viega/final_v1_scores.npz
    Cùng các câu và cùng điểm, nhưng y là nhãn theo ĐÁP ÁN GỐC của bộ đề.
- results/thesis/viega/test_02_11/p0.jsonl và p1.jsonl
    Lời giải đầy đủ của Qwen3-VL-8B-Thinking trên 917 câu phần Chấm.
- results/thesis/runs/.../predictions.jsonl
    Lời giải của Qwen và Gemini trên các phần còn lại.
- results/thesis/viega/label_audit_v1_0.json
    Kết quả kiểm tra độc lập các câu nghi đáp án chuẩn sai.
"""
from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

GOC = Path(__file__).resolve().parent.parent          # gốc kho ViEGA
KET_QUA = Path(__file__).resolve().parent / "ket_qua"  # nơi các demo ghi hình, bảng tạm; thư mục này bị git bỏ qua
sys.path.insert(0, str(GOC))                           # để `import src.thesis...` chạy được từ mọi thư mục

# Ba nguồn lời giải của Qwen và ba nguồn câu trả lời của Gemini, theo thứ tự ưu tiên.
# Mỗi tệp phủ một phần của bộ chuẩn; ghép lại thì phủ đủ 2.112 câu.
QWEN_FILES = ["results/thesis/viega/test_02_11/p0.jsonl", "results/thesis/viega/test_02_11/p1.jsonl",  # 917 câu Chấm
              "results/thesis/runs/E17/thinking/SC1/predictions.jsonl",                                   # 695 câu Dự trữ
              "results/thesis/runs/E4/thinking/C0/predictions.jsonl"]                                     # 500 câu MMMU-Pro
GEMINI_FILES = ["results/frontier/gemini-3.8-flash/predictions.jsonl",                                    # VMMU
                "results/thesis/runs/E19/gemini_flash/C0/predictions.jsonl",                              # EXAMS-V Chấm
                "results/thesis/runs/E18/gemini_flash/C0/predictions.jsonl",                              # EXAMS-V Dự trữ
                "results/thesis/runs/E4/gemini_flash/C0/predictions.jsonl"]                               # MMMU-Pro

TEN_CONG_CU = {  # tên trong tệp điểm -> tên dùng trong khóa luận
    "tool_token": "Số token",
    "tool_entropy": "Entropy kiểu DeepConf",
    "tool_pre": "Dò-trước",
    "tool_text": "Chữ của lời giải",
    "tool_self": "Tự chấm",
    "tool_end": "Dò-sau",
    "P0": "Bộ gộp ba công cụ",
    "P1": "Bộ gộp năm công cụ",
}


@lru_cache(maxsize=None)
def bo_chuan(nhan: str = "da_kiem") -> dict:
    """Đọc điểm của 2.112 câu thành một dict các mảng numpy.

    nhan = "da_kiem": nhãn đã kiểm, tức đáp án chuẩn được sửa ở những câu mà kiểm tra độc lập kết luận sai.
    nhan = "goc":     nhãn theo đáp án gốc của bộ đề.
    Điểm của công cụ giống nhau ở hai phiên bản; chỉ cột y khác nhau.
    """
    z = np.load(GOC / "results/thesis/viega/final_bench_v1_0_scores.npz", allow_pickle=True)
    d = {k: z[k] for k in z.files}
    if nhan == "goc":
        g = np.load(GOC / "results/thesis/viega/final_v1_scores.npz", allow_pickle=True)
        assert (g["sid"] == d["sid"]).all(), "hai tệp điểm phải cùng thứ tự câu"
        d["y"], d["gw"] = g["y"], g["gw"]
    return d


def _doc_jsonl(path: Path) -> dict:
    out = {}
    if path.exists():
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            out[r.get("sample_id") or r.get("id")] = r
    return out


@lru_cache(maxsize=None)
def loi_giai_qwen() -> dict:
    """sid -> bản ghi lời giải của Qwen: parsed_answer, ground_truth, completion_tokens, reasoning_content, ..."""
    out = {}
    for f in QWEN_FILES:
        for k, v in _doc_jsonl(GOC / f).items():
            out.setdefault(k, v)
    return out


@lru_cache(maxsize=None)
def tra_loi_gemini() -> dict:
    out = {}
    for f in GEMINI_FILES:
        for k, v in _doc_jsonl(GOC / f).items():
            out.setdefault(k, v)
    return out


@lru_cache(maxsize=None)
def kiem_dap_an() -> dict:
    """sid -> kết luận kiểm tra độc lập: ket_luan, tu_tin, toi_giai (đáp án của người giải lại), ly_do."""
    out = {}
    a = json.load(open(GOC / "results/thesis/viega/label_audit_v1_0.json", encoding="utf-8"))
    for bo in ("vmmu", "examsv"):
        for r in a[bo]:
            out[r["sid"]] = r
    m = json.load(open(GOC / "results/thesis/viega/label_audit_mmmu_12_11.json", encoding="utf-8"))
    for r in m["mmmu"]:
        out[r["sid"]] = r
    return out


def ma_de(sid: str) -> str:
    """Mã đề thi của một câu VMMU, đọc từ tên tệp ảnh: môn + số đề, ví dụ Chemistry_056.

    Bộ dữ liệu không có cột đề thi riêng. Câu của các bộ khác không có cấu trúc đề nên trả về chính mã câu.
    """
    m = re.match(r"^(.+?)_(\d+)_test_(\d+)_question_", sid)
    return f"{m[1]}_{m[3]}" if m else sid


def dap_an(r: dict | None) -> str:
    """Chuẩn hóa chữ cái đáp án; trả về '' nếu không có hoặc không đọc được."""
    if not r:
        return ""
    a = (r.get("parsed_answer") or "").strip().upper()
    return a.strip("{}() ")


def tieu_de(chu: str) -> None:
    print("\n" + "=" * 100 + f"\n{chu}\n" + "=" * 100)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))
