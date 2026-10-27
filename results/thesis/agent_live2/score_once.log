# Tác tử ViEGA chạy thật lần 2 — kết quả đăng ký trước (docs/agent_live2_prereg.md)

Câu đã xong: 1126 (VMMU 196, MMMU-Pro 930); lỗi: 0. Tác tử chia đôi chéo: nhóm 0: 563 câu, V = 4000, R = 8000, bộ nhớ 933 lời giải (bước luật giá 1); nhóm 1: 563 câu, V = 32000, R = 16000, bộ nhớ 933 lời giải (bước luật giá 1).

## Kiểm định (Holm cho 3)

| | Tác tử chạy thật | Đối chứng | Hiệu / tỉ số [KTC] | p | p Holm | Kết luận |
|---|---|---|---|---|---|---|
| H1: token/câu — so với Hạn token cùng lượt gọi (X' = 5296; lượt gọi 27.1%) | 1948 | 2608 | -660 [-850; -439] | 0.0000 | 0.0000 | ĐẠT |
| H1: độ chính xác, Gemini thật (không kém quá 5 điểm) | 0.669 | 0.694 | -0.026 [-0.045; -0.003] | – | – | cận dưới > −0,05 |
| H2: token chạy thật / phát lại trong [0,85; 1,15] | 1948 | 1953 | 0.998 [0.961; 1.037] (KTC 90%) | 0.0000 | 0.0000 | ĐẠT |
| H3: độ chính xác chạy thật − phát lại trong ±0,05 | 0.669 | 0.693 | -0.024 [-0.042; -0.006] (KTC 90%) | 0.0075 | 0.0075 | ĐẠT |

## Mô tả theo bộ đề

| Bộ đề | Chính sách | Độ chính xác | Token/câu | Lượt gọi Gemini |
|---|---|---|---|---|
| VMMU (196) | **Tác tử chạy thật** (Gemini thật) | 0.791 | 1845 | 34.7% |
| VMMU (196) | Tác tử phát lại (lời giải E11) | 0.821 | 1828 | 35.2% |
| VMMU (196) | Hạn token cùng lượt gọi (X' = 5032, E11) | 0.806 | 2808 | 34.7% |
| VMMU (196) | ViEGA-Kết hợp(6.000) (E11) | 0.811 | 2516 | 31.1% |
| VMMU (196) | Nghĩ hết (E11) | 0.638 | 4671 | 0.0% |
| VMMU (196) | Gemini mọi câu | 0.934 | 0 | 100.0% |
| MMMU-Pro (930) | **Tác tử chạy thật** (Gemini thật) | 0.643 | 1970 | 25.5% |
| MMMU-Pro (930) | Tác tử phát lại (lời giải E11) | 0.666 | 1979 | 26.2% |
| MMMU-Pro (930) | Hạn token cùng lượt gọi (X' = 5360, E11) | 0.668 | 2563 | 25.5% |
| MMMU-Pro (930) | ViEGA-Kết hợp(6.000) (E11) | 0.663 | 2167 | 25.2% |
| MMMU-Pro (930) | Nghĩ hết (E11) | 0.581 | 3747 | 0.0% |
| MMMU-Pro (930) | Gemini mọi câu | 0.819 | 0 | 100.0% |

## Tác tử đã quyết định gì

Ngân sách đã chọn (token: số câu): 0: 210, 2000: 11, 3000: 5, 4000: 7, 5000: 20, 6000: 64, 7000: 31, 8000: 107, 9000: 145, 10000: 6, 11000: 205, 12000: 315.
Tự chẩn đoán: có thể không hội tụ: 449, rủi ro thấp: 345, có thể sai: 332. Tự kiểm sau khi trả lời đã chuyển 13 câu.

| | Dự báo của tác tử (trung bình) | Thực tế chạy thật |
|---|---|---|
| Độ chính xác | 0.691 | 0.669 |
| Token/câu | 2171 | 1948 |
| Lượt gọi Gemini | 27.2% | 27.1% |

## Thời gian thật

Đọc đề + tự đánh giá (prefill trên chính máy chủ nghĩ, gồm mạng): trung vị 9.7 giây/câu. Suy nghĩ (llama.cpp): trung bình 65 giây/câu. Gemini (thật, chỉ câu được chuyển): trung bình 20.6 giây. Toàn bộ một câu (không kể chờ cảm nhận): trung bình 71 giây; E11 nghĩ hết cùng câu: 226 giây.
Thông lượng: 1126 câu trong 5.97 giờ hoạt động của tác tử (188 câu/giờ trên 2 L4).

## Gemini thật

305 lượt gọi thật: đúng 0.754 (câu trả lời đã lưu của cùng câu: 0.770); trùng đáp án đã lưu 85.2%; chi phí 2.6377 USD.

## Cảm biến gốc lúc chạy thật

AUROC r_wrong với lời giải chạy thật đã xong (834 câu): 0.685; r_loop với 'chưa xong trong ngân sách' (916 câu có nghĩ; ngân sách khác nhau nên chỉ mô tả): 0.858.
Phần đề lấy lại từ bộ đệm ở yêu cầu nghĩ (sau prefill cảm nhận): trung vị 100.0%, 100.0% câu trên 90%.

So với lần 1 trên 400 câu chung: token/câu 1803 (lần 1: 1452), lượt gọi 28.0% (lần 1: 30.2%); tương quan r_loop lần 2 (gốc) với lần 1 (NF4 đã hiệu chỉnh) 0.951.

