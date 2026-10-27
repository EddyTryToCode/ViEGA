# Bộ dò trên trạng thái 4-bit (NF4) — kết quả đăng ký trước (docs/quant_prereg.md)

MMMU-Pro mới: 930 câu có cả hai trạng thái (112 không hội tụ). VMMU: 196 câu. Bộ dò không hội tụ mốc 0 học trên 1251 câu (trạng thái fp16), lớp 24; không học lại.

## Kiểm định (Holm cho 3)

| | 4-bit | So sánh | Hiệu [KTC 95%] | p | p Holm | Kết luận |
|---|---|---|---|---|---|---|
| L1: AUROC 4-bit so với fp16 (không kém quá 0.03) | 0.895 | fp16 0.894 | +0.001 [-0.008; +0.010] | 0.0000 | 0.0000 | ĐẠT |
| L2: AUROC bộ dò 4-bit so với hộp đen 4-bit | 0.895 | 0.814 | +0.081 [+0.048; +0.114] | 0.0000 | 0.0000 | ĐẠT |
| L3: token — Kết hợp(6.000) điểm 4-bit vs Hạn token cùng lượt gọi (lượt gọi 25.1%) | 57.6% | 68.6% | -11.0% [-13.2%; -8.7%] | 0.0000 | 0.0000 | ĐẠT |
| L3: độ chính xác (không kém quá 2 điểm) | 0.662 | 0.665 | -0.002 [-0.010; +0.004] | – | – | cận dưới > −0,02 |

## Mô tả

| Tập | AUROC fp16 | AUROC 4-bit | Hộp đen 4-bit | Trùng nhóm 10% bị chuyển | Kết hợp(6.000) 4-bit: token / độ chính xác | Hạn token cùng lượt gọi |
|---|---|---|---|---|---|---|
| MMMU-Pro mới | 0.894 | 0.895 | 0.814 | 82% | 57.6% / 0.662 | 68.6% / 0.665 |
| VMMU Kiểm tra | 0.921 | 0.933 | 0.766 | 85% | 53.9% / 0.811 | 66.2% / 0.811 |

Cosine trung bình giữa trạng thái 4-bit và fp16 (MMMU-Pro mới), theo lớp 6: 0.996, 12: 0.993, 16: 0.993, 20: 0.991, 24: 0.987, 28: 0.972, 32: 0.949, 36: 0.934.
