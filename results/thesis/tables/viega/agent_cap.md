# Tác tử với trần token khác nhau (KHÁM PHÁ, không đăng ký trước)

Mô phỏng bộ nhớ được sinh ở trần C thấp hơn: lời giải dài tới C − 100 token coi như bị cắt (chưa xong → Gemini), cả ở bộ nhớ lẫn ở câu thử. Mỗi C: dựng lại tác tử trên bộ nhớ đã cắt, chọn lại giá bằng đúng luật viết trước, phát lại trên nửa câu thử mà nó chưa thấy (chia đôi chéo như lần chạy thật 2), so với Hạn token cùng số lượt gọi Gemini. Không chỉnh tay gì. Bộ dò giữ nguyên (học với nhãn 12.000 token). Hàng 12.000 dùng cùng quy tắc cắt nên khác chút với phát lại gốc.

| Trần C | Giá V / R (luật chọn) | Lượt gọi | Đúng: tác tử | Đúng: Hạn token | Token/câu: tác tử | Token/câu: Hạn token | Tác tử bớt | Ngân sách đã chọn (trung vị; tỉ lệ hỏi ngay) |
|---|---|---|---|---|---|---|---|---|
| 6.000 | 16000/16000; 16000/16000 | 27,6% | 0,695 | 0,694 | 2.092 | 2.544 | 18% | 6.000; 10% |
| 8.000 | 4000/8000; 32000/16000 | 29,6% | 0,695 | 0,698 | 1.844 | 2.410 | 23% | 7.333; 18% |
| 10.000 | 4000/8000; 16000/12000 | 27,4% | 0,692 | 0,692 | 1.844 | 2.558 | 28% | 8.333; 20% |
| 12.000 | 4000/8000; 32000/16000 | 27,9% | 0,693 | 0,696 | 1.953 | 2.541 | 23% | 9.000; 19% |

Giá ghi theo hai nửa (nửa 0, nửa 1). Token/câu tính cả câu chuyển Gemini (0 token nếu hỏi ngay, b nếu bị cắt).
