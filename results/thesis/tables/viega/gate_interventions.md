# Can thiệp khi không biết câu nào sai — phân tích khám phá (không đăng ký trước)

Sửa = sai → đúng; hỏng = đúng → sai, so với lần chạy không can thiệp trên cùng câu. "Chỉ câu sai" = mức trần khi biết trước đáp án.

## Áp can thiệp cho mọi câu

| Can thiệp, tập | n | Không can thiệp | Mọi câu | Chỉ câu sai (biết đáp án) | Sửa | Hỏng | Ròng |
|---|---|---|---|---|---|---|---|
| Tự mô tả ảnh, tập Phát triển | 210 | 0.633 | 0.624 | 0.752 | 25 | 27 | -2 |
| Tự mô tả ảnh, VMMU Kiểm tra | 200 | 0.680 | 0.635 | 0.765 | 17 | 26 | -9 |
| Tự mô tả ảnh, MMMU-Pro | 548 | 0.370 | 0.349 | 0.511 | 77 | 89 | -12 |
| Tự mô tả ảnh, tập Cạn ngân sách | 550 | 0.409 | 0.389 | 0.575 | 91 | 102 | -11 |
| Mô tả thay ảnh (máy viết), tập Phát triển | 203 | 0.640 | 0.729 | 0.778 | 28 | 10 | +18 |
| Mô tả thay ảnh (máy viết), VMMU Kiểm tra | 194 | 0.675 | 0.665 | 0.773 | 19 | 21 | -2 |

## Chỉ can thiệp trên câu rủi ro cao nhất (bộ dò mốc 0 / hộp đen), ngoài tập học của bộ dò

| Can thiệp, tập | n | Không can thiệp | Chọn 10% | Chọn 20% | Chọn 30% | Chọn 50% |
|---|---|---|---|---|---|---|
| Tự mô tả ảnh, VMMU Kiểm tra | 200 | 0.680 | 0.685 (3/2) / 0.675 (2/3) | 0.675 (5/6) / 0.675 (5/6) | 0.665 (7/10) / 0.680 (7/7) | 0.650 (10/16) / 0.670 (12/14) |
| Tự mô tả ảnh, MMMU-Pro | 408 | 0.373 | 0.375 (6/5) / 0.368 (6/8) | 0.373 (12/12) / 0.365 (13/16) | 0.370 (19/20) / 0.373 (20/20) | 0.370 (32/33) / 0.346 (25/36) |
| Mô tả thay ảnh (máy viết), VMMU Kiểm tra | 194 | 0.675 | 0.675 (0/0) / 0.665 (0/2) | 0.675 (2/2) / 0.660 (1/4) | 0.665 (3/5) / 0.655 (2/6) | 0.675 (10/10) / 0.670 (10/11) |

Mỗi ô: độ chính xác bộ dò (sửa/hỏng) / hộp đen (sửa/hỏng).

## Hồi quy về trung bình

Tập F gồm 200 câu mô hình đã trả lời **sai** ở lần chạy gốc. Chạy lại y nguyên (không can thiệp): 20.0% (40/200) câu thành đúng. Mọi "hiệu quả" đo chỉ trên câu đã sai phải trừ đi phần này.
