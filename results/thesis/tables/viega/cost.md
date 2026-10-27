# Chi phí thật của các chính sách — mô tả (khám phá) trên dữ liệu E11 (docs/fresh_prereg.md)

Tốc độ sinh của Qwen (trung vị mỗi luồng, Kaggle T4, llama.cpp): 18.8 token/giây. Gemini 3.8 Flash: 4.59 USD / 1.000 lượt gọi (trung bình E4), độ trễ trung vị 8.5 giây/lượt. Thời gian nghĩ = token suy nghĩ / tốc độ (không tính đọc đề, như nhau mọi chính sách). Chi phí Gemini của VMMU tính theo cùng đơn giá (bản ghi VMMU không lưu chi phí).

| Tập | Chính sách | Độ chính xác | Token nghĩ / câu | Thời gian nghĩ / câu (giây) | Lượt gọi Gemini | USD / 1.000 câu |
|---|---|---|---|---|---|---|
| MMMU-Pro mới (930 câu) | Nghĩ hết | 0.581 | 3747 | 199 | 0.0% | 0.00 |
| MMMU-Pro mới (930 câu) | Gemini mọi câu | 0.819 | 0 | 0 | 100.0% | 4.59 |
| MMMU-Pro mới (930 câu) | Hạn token cùng lượt gọi (X' = 3829) | 0.680 | 2128 | 113 | 32.7% | 1.50 |
| MMMU-Pro mới (930 câu) | Kết hợp(4000) | 0.681 | 1801 | 96 | 32.7% | 1.50 |
| MMMU-Pro mới (930 câu) | Hạn token cùng lượt gọi (X' = 5382) | 0.666 | 2569 | 136 | 25.3% | 1.16 |
| MMMU-Pro mới (930 câu) | Kết hợp(6000) | 0.665 | 2169 | 115 | 25.3% | 1.16 |
| MMMU-Pro mới (930 câu) | Hạn token cùng lượt gọi (X' = 6820) | 0.656 | 2896 | 154 | 20.8% | 0.95 |
| MMMU-Pro mới (930 câu) | Kết hợp(8000) | 0.658 | 2431 | 129 | 20.9% | 0.96 |
| VMMU Kiểm tra (196 câu) | Nghĩ hết | 0.638 | 4671 | 248 | 0.0% | 0.00 |
| VMMU Kiểm tra (196 câu) | Gemini mọi câu | 0.934 | 0 | 0 | 100.0% | 4.59 |
| VMMU Kiểm tra (196 câu) | Hạn token cùng lượt gọi (X' = 3992) | 0.827 | 2414 | 128 | 40.3% | 1.85 |
| VMMU Kiểm tra (196 câu) | Kết hợp(4000) | 0.827 | 2009 | 107 | 40.3% | 1.85 |
| VMMU Kiểm tra (196 câu) | Hạn token cùng lượt gọi (X' = 5750) | 0.811 | 3049 | 162 | 31.6% | 1.45 |
| VMMU Kiểm tra (196 câu) | Kết hợp(6000) | 0.811 | 2525 | 134 | 31.6% | 1.45 |
| VMMU Kiểm tra (196 câu) | Hạn token cùng lượt gọi (X' = 7418) | 0.781 | 3537 | 188 | 27.0% | 1.24 |
| VMMU Kiểm tra (196 câu) | Kết hợp(8000) | 0.781 | 2895 | 154 | 27.0% | 1.24 |
