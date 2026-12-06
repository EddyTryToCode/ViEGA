"""Bước 9. Xem ảnh đề gốc của một câu VMMU cùng câu lệnh gửi cho mô hình, vài giây. Cần tải dữ liệu trước.

Trong VMMU, toàn bộ câu hỏi, các lựa chọn và hình vẽ nằm trong MỘT ảnh chụp trang đề. Mô hình chỉ nhận ảnh đó và một
câu lệnh cố định yêu cầu ghi đáp án dạng {A}. Mã câu, trong đó có chữ key_B chứa đáp án, KHÔNG được gửi cho mô hình;
kiểm thử test_prompt_matches_upstream ở bước 1 kiểm tra điều này.

Script lưu ảnh ra DEMO/ket_qua/<mã câu>.png, in câu lệnh tiếng Việt, đáp án chuẩn, và nếu câu thuộc bộ chuẩn thì in
thêm câu trả lời của Qwen và Gemini. Mở tệp ảnh để xem.

    bash DEMO/tai_du_lieu_vmmu.sh                     # một lần, khoảng 1,4 GB
    python DEMO/09_xem_cau_hoi.py                     # câu ví dụ của bước 4
    python DEMO/09_xem_cau_hoi.py --sid <mã câu>
"""
from __future__ import annotations

import argparse
import sys

from _chung import GOC, KET_QUA, dap_an, loi_giai_qwen, ma_de, tra_loi_gemini

MAC_DINH = "DrivingTest_0134_test_002_question_323_page_52_key_1_vqa.png"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sid", default=MAC_DINH)
    a = ap.parse_args()
    from src.thesis import data
    try:
        hang = data.read_rows("full_vqa", ids=[a.sid])
    except FileNotFoundError:
        print("Chưa có dữ liệu VMMU trong data/data/. Chạy: bash DEMO/tai_du_lieu_vmmu.sh")
        return 1
    if not hang:
        print(f"Không có câu {a.sid} trong full_vqa."); return 1
    h = hang[0]
    KET_QUA.mkdir(exist_ok=True)
    anh = KET_QUA / a.sid.replace("/", "_")
    if not anh.suffix:
        anh = anh.with_suffix(".png")
    anh.write_bytes(data.image_bytes(h["image"]))
    print(f"Câu {a.sid}\nMôn {h['subject']}, mã đề thi {ma_de(a.sid)}, nhiều câu trong một ảnh: {h['multiple_question']}")
    print(f"Đã lưu ảnh đề: {anh.relative_to(GOC)}")
    print(f"Câu lệnh gửi cho mô hình, cùng với ảnh:\n  {h['vn_prompt']}")
    print(f"Đáp án chuẩn: {h['ground_truth']}")
    q, g = loi_giai_qwen().get(a.sid), tra_loi_gemini().get(a.sid)
    if q:
        print(f"Qwen3-VL-8B-Thinking trả lời {dap_an(q) or 'không chốt'} sau {q.get('completion_tokens')} token suy nghĩ")
    if g:
        print(f"Gemini Flash trả lời {dap_an(g) or '?'}")
    if not (q or g):
        print("Câu này không thuộc bộ chuẩn tổng hợp nên không có câu trả lời đã lưu.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
