# Tác tử ViEGA chạy thật — kết quả đăng ký trước (docs/agent_live_prereg.md)

Câu đã xong: 400 (VMMU 196, MMMU-Pro 204); lỗi: 0. Giá V = 4000, R = 8000, k = 200; bộ nhớ 1496 lời giải.

## Kiểm định (Holm cho 3)

| | Tác tử chạy thật | Đối chứng | Hiệu / tỉ số [KTC] | p | p Holm | Kết luận |
|---|---|---|---|---|---|---|
| G1: token/câu — so với Hạn token cùng lượt gọi (X' = 5286; lượt gọi 30.2%) | 1452 | 2674 | -1222 [-1619; -826] | 0.0000 | 0.0000 | ĐẠT |
| G1: độ chính xác (không kém quá 5 điểm) | 0.752 | 0.752 | +0.000 [-0.028; +0.030] | – | – | cận dưới > −0,05 |
| G2: token chạy thật / phát lại trong [0,85; 1,15] | 1452 | 1558 | 0.932 [0.860; 1.014] (KTC 90%) | 0.0325 | 0.0325 | ĐẠT |
| G3: độ chính xác chạy thật − phát lại trong ±0,05 | 0.752 | 0.750 | +0.002 [-0.020; +0.025] (KTC 90%) | 0.0005 | 0.0010 | ĐẠT |

## Mô tả theo bộ đề

| Bộ đề | Chính sách | Độ chính xác | Token/câu | Lượt gọi Gemini |
|---|---|---|---|---|
| VMMU (196) | **Tác tử chạy thật** | 0.811 | 1364 | 37.8% |
| VMMU (196) | Tác tử phát lại (lời giải E11) | 0.821 | 1410 | 36.2% |
| VMMU (196) | Hạn token cùng lượt gọi (X' = 4435, E11) | 0.821 | 2588 | 37.8% |
| VMMU (196) | ViEGA-Kết hợp(6.000) (E11) | 0.811 | 2516 | 31.1% |
| VMMU (196) | Nghĩ hết (E11) | 0.638 | 4671 | 0.0% |
| VMMU (196) | Gemini mọi câu | 0.934 | 0 | 100.0% |
| MMMU-Pro (204) | **Tác tử chạy thật** | 0.696 | 1537 | 23.0% |
| MMMU-Pro (204) | Tác tử phát lại (lời giải E11) | 0.681 | 1699 | 25.0% |
| MMMU-Pro (204) | Hạn token cùng lượt gọi (X' = 6658, E11) | 0.676 | 2810 | 23.0% |
| MMMU-Pro (204) | ViEGA-Kết hợp(6.000) (E11) | 0.686 | 2102 | 27.0% |
| MMMU-Pro (204) | Nghĩ hết (E11) | 0.647 | 3731 | 0.0% |
| MMMU-Pro (204) | Gemini mọi câu | 0.863 | 0 | 100.0% |

## Tác tử đã quyết định gì

Ngân sách đã chọn (token: số câu): 0: 109, 2000: 2, 3000: 2, 4000: 1, 5000: 8, 6000: 11, 7000: 38, 8000: 9, 9000: 73, 10000: 23, 11000: 49, 12000: 75.
Tự chẩn đoán: có thể không hội tụ: 174, rủi ro thấp: 122, có thể sai: 104. Tự kiểm sau khi trả lời đã chuyển 0 câu.

| | Dự báo của tác tử (trung bình) | Thực tế chạy thật |
|---|---|---|
| Độ chính xác | 0.708 | 0.752 |
| Token/câu | 1847 | 1452 |
| Lượt gọi Gemini | 32.7% | 30.2% |

## Thời gian thật

Đọc đề + tự đánh giá (GPU 1, NF4): trung vị 5.0 giây/câu. Suy nghĩ (llama.cpp, gồm đọc ảnh): trung bình 88 giây/câu. Gemini (độ trễ đã ghi, chỉ câu được chuyển): trung bình 16.8 giây. Toàn bộ một câu (không kể chờ cảm nhận): trung bình 93 giây; E11 nghĩ hết cùng câu: 236 giây.
Thông lượng: 400 câu trong 2.79 giờ hoạt động của tác tử (143 câu/giờ trên tối đa 2 T4).

Điểm r_loop thô chạy thật so với bản 4-bit đọc ngày 26/10 (400 câu): tương quan 1.0000, sai khác tuyệt đối lớn nhất 0.0000.

