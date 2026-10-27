# Bộ dò trước khi nghĩ bổ sung cho hạn token? Câu hỏi mới, lấy mẫu — kết quả đăng ký trước (docs/fresh_prereg.md)

MMMU-Pro mới: 930 câu (112 lặp vòng). VMMU Kiểm tra: 196 câu (38 lặp vòng). Bộ dò mốc 0 học trên 1251 câu (nhãn tham lam), lớp 24.

## Kiểm định (Holm cho 3)

| | Bộ dò / Kết hợp | Hộp đen / Hạn token | Hiệu [KTC 95%] | p | p Holm | Kết luận |
|---|---|---|---|---|---|---|
| F1: token đã dùng — Kết hợp(6.000) vs Hạn token cùng lượt gọi (X' = 5382; lượt gọi 25.3% vs 25.3%) | 57.9% | 68.6% | -10.7% [-12.8%; -7.6%] | 0.0000 | 0.0000 | ĐẠT |
| F1: độ chính xác (không kém quá 2 điểm) | 0.665 | 0.666 | -0.001 [-0.010; +0.005] | – | – | cận dưới > −0,02 |
| F2: AUROC lặp vòng, MMMU-Pro mới | 0.894 | 0.819 | +0.075 [+0.041; +0.107] | 0.0000 | 0.0000 | ĐẠT |
| F3: AUROC lặp vòng, VMMU Kiểm tra | 0.921 | 0.760 | +0.161 [+0.096; +0.226] | 0.0000 | 0.0000 | ĐẠT |

## Mô tả: đường chi phí — độ chính xác

| Tập | Chính sách | Độ chính xác | Token đã dùng | Lượt gọi Gemini |
|---|---|---|---|---|
| MMMU-Pro mới | Nghĩ hết | 0.581 | 100% | 0% |
| MMMU-Pro mới | Gemini mọi câu | 0.819 | 0% | 100% |
| MMMU-Pro mới | Hạn token 4000 | 0.680 | 58.3% | 31.4% |
| MMMU-Pro mới | Hạn token cùng lượt gọi Kết hợp(4000) (X' = 3829) | 0.680 | 56.8% | 32.7% |
| MMMU-Pro mới | **Kết hợp(4000)**: bộ dò lặp vòng 10% + hạn | 0.681 | 48.1% | 32.7% |
| MMMU-Pro mới | Kết hợp(4000) dùng điểm *sai* | 0.698 | 52.1% | 38.5% |
| MMMU-Pro mới | Hạn token 6000 | 0.660 | 72.5% | 22.8% |
| MMMU-Pro mới | Hạn token cùng lượt gọi Kết hợp(6000) (X' = 5382) | 0.666 | 68.6% | 25.3% |
| MMMU-Pro mới | **Kết hợp(6000)**: bộ dò lặp vòng 10% + hạn | 0.665 | 57.9% | 25.3% |
| MMMU-Pro mới | Kết hợp(6000) dùng điểm *sai* | 0.682 | 65.1% | 30.8% |
| MMMU-Pro mới | Hạn token 8000 | 0.652 | 83.4% | 17.8% |
| MMMU-Pro mới | Hạn token cùng lượt gọi Kết hợp(8000) (X' = 6820) | 0.656 | 77.3% | 20.8% |
| MMMU-Pro mới | **Kết hợp(8000)**: bộ dò lặp vòng 10% + hạn | 0.658 | 64.9% | 20.9% |
| MMMU-Pro mới | Kết hợp(8000) dùng điểm *sai* | 0.675 | 75.0% | 26.3% |
| MMMU-Pro mới | Chuyển 25% trước khi nghĩ: bộ dò / hộp đen | 0.667 / 0.643 | 70.8% / 81.7% | 25% |
| VMMU Kiểm tra | Nghĩ hết | 0.638 | 100% | 0% |
| VMMU Kiểm tra | Gemini mọi câu | 0.934 | 0% | 100% |
| VMMU Kiểm tra | Hạn token 4000 | 0.827 | 51.7% | 40.3% |
| VMMU Kiểm tra | Hạn token cùng lượt gọi Kết hợp(4000) (X' = 3992) | 0.827 | 51.7% | 40.3% |
| VMMU Kiểm tra | **Kết hợp(4000)**: bộ dò lặp vòng 10% + hạn | 0.827 | 43.0% | 40.3% |
| VMMU Kiểm tra | Kết hợp(4000) dùng điểm *sai* | 0.857 | 45.2% | 44.9% |
| VMMU Kiểm tra | Hạn token 6000 | 0.811 | 67.0% | 31.1% |
| VMMU Kiểm tra | Hạn token cùng lượt gọi Kết hợp(6000) (X' = 5750) | 0.811 | 65.3% | 31.6% |
| VMMU Kiểm tra | **Kết hợp(6000)**: bộ dò lặp vòng 10% + hạn | 0.811 | 54.1% | 31.6% |
| VMMU Kiểm tra | Kết hợp(6000) dùng điểm *sai* | 0.842 | 58.1% | 36.2% |
| VMMU Kiểm tra | Hạn token 8000 | 0.781 | 79.0% | 26.5% |
| VMMU Kiểm tra | Hạn token cùng lượt gọi Kết hợp(8000) (X' = 7418) | 0.781 | 75.7% | 27.0% |
| VMMU Kiểm tra | **Kết hợp(8000)**: bộ dò lặp vòng 10% + hạn | 0.781 | 62.0% | 27.0% |
| VMMU Kiểm tra | Kết hợp(8000) dùng điểm *sai* | 0.816 | 68.3% | 32.7% |
| VMMU Kiểm tra | Chuyển 25% trước khi nghĩ: bộ dò / hộp đen | 0.765 / 0.776 | 67.1% / 73.7% | 25% |
| VMMU Kiểm tra | F1 (mô tả): hiệu token -11.2% [-13.5%; -7.6%]; hiệu độ chính xác +0.000 [+0.000; +0.010] | | | |

## Mô tả: lấy mẫu so với tham lam trên cùng câu

| Tập | Lặp vòng tham lam → lấy mẫu | Độ chính xác tham lam → lấy mẫu |
|---|---|---|
| MMMU-Pro mới | 23.3% → 12.0% | 0.554 → 0.581 |
| VMMU Kiểm tra | 25.5% → 19.4% | 0.679 → 0.638 |

Gộp E10 + E11 MMMU-Pro (1170 câu): Kết hợp(6.000) 0.668 / 57.8% token; Hạn token cùng lượt gọi 0.669 / 68.6%.
