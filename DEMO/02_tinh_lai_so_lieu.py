"""Bước 2. Tính lại 25 con số của khóa luận từ điểm đã lưu, khoảng 2 giây.

Script này gọi scripts/kiem_tra_nhanh.py. Logic tính nằm trong tệp đó, để README và DEMO dùng chung một mã.
Các con số được tính lại:
  - Bảng 4.6, cột "Tổng hợp, đã kiểm": AUROC của 8 tín hiệu trên 1.612 câu VMMU và EXAMS-V.
    AUROC là xác suất một câu sai lấy ngẫu nhiên có điểm rủi ro cao hơn một câu đúng lấy ngẫu nhiên.
  - Hình 4.5: tỉ lệ sai khi chỉ trả lời 70% câu tự tin nhất, và số câu sai bắt được khi chuyển 30% câu rủi ro nhất.
  - Hình 4.8: phải chuyển lên Gemini bao nhiêu % số câu để thu hẹp 3/4 khoảng cách độ chính xác Qwen -> Gemini,
    với bốn cách chọn câu: tác tử, Dò-sau, chọn ngẫu nhiên 200 lần, và biết trước câu cần chuyển.
Mỗi dòng in giá trị tính lại, giá trị trong khóa luận và chữ "khớp" hoặc "KHÁC". Kết quả mong đợi: 25/25.

    python DEMO/02_tinh_lai_so_lieu.py
"""
import runpy

from _chung import GOC

runpy.run_path(str(GOC / "scripts/kiem_tra_nhanh.py"), run_name="__main__")
