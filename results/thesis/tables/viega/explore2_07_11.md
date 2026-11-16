# KHÁM PHÁ 07/11, phần 2 (nhãn đã mở; không phải kết quả xác nhận)

## VMMU phần Chấm (417 câu)

Qwen đúng 0.758; Gemini đúng 0.950; ít nhất một bên đúng 0.966; hai bên khác nhau 0.235.
Bộ dò 'Gemini sai' đọc từ trạng thái của Qwen: AUROC 0.745 (trên dữ liệu học, ngoài phần: 0.741).

**1. Trọng tài khi hai bên khác nhau** (98 câu khác; Qwen đúng trong số đó 0.071, Gemini đúng 0.888). Luôn theo Gemini 0.950; trọng tài học được 0.950 (chọn Qwen ở 0 câu); trần (biết trước bên đúng) 0.966.

**2. Chuyển câu sang Gemini: theo P(Qwen sai) so với theo lợi ích dự đoán P(Qwen sai, Gemini đúng) − P(Qwen đúng, Gemini sai)**

| Ngân sách | Ngẫu nhiên | Theo tác tử (đã khóa) | Theo lợi ích | Trần | Trong câu chuyển theo tác tử: lợi / hòa / hại |
|---|---|---|---|---|---|
| 10% | 0.777 | 0.808 | 0.799 | 0.856 | 0.56 / 0.39 / 0.05 |
| 30% | 0.816 | 0.863 | 0.861 | 0.966 | 0.40 / 0.55 / 0.05 |
| 50% | 0.854 | 0.921 | 0.921 | 0.966 | 0.36 / 0.62 / 0.03 |

**3. Một lần gọi Gemini, ba việc: kiểm toán PPI khi chỉ gọi Gemini ở phần được chuyển** (nhãn thay thế = Gemini khác Qwen ở câu đã gọi, xác suất của tác tử ở câu chưa gọi). 300 lần rút; giữ / sai / vượt đo ngoài tập kiểm toán.

| Mức | Nhãn người | Clopper–Pearson | PPI, gọi Gemini 0% (chỉ tác tử) | PPI, gọi 30% | PPI, gọi 50% | PPI, gọi 100% |
|---|---|---|---|---|---|---|
| 10% | 25 | 0.00 / 0.000 / 0% | 0.30 / 0.053 / 23% | 0.30 / 0.052 / 23% | 0.30 / 0.053 / 28% | 0.38 / 0.060 / 0% |
| 10% | 50 | 0.03 / 0.006 / 4% | 0.33 / 0.054 / 17% | 0.33 / 0.054 / 17% | 0.31 / 0.049 / 12% | 0.38 / 0.060 / 0% |
| 20% | 25 | 0.14 / 0.028 / 4% | 0.47 / 0.095 / 10% | 0.45 / 0.090 / 9% | 0.44 / 0.092 / 16% | 0.60 / 0.127 / 0% |
| 20% | 50 | 0.38 / 0.070 / 5% | 0.61 / 0.115 / 8% | 0.61 / 0.114 / 8% | 0.63 / 0.120 / 8% | 0.70 / 0.141 / 1% |

## MMMU-Pro phần Chấm phụ (494 câu)

Qwen đúng 0.563; Gemini đúng 0.844; ít nhất một bên đúng 0.879; hai bên khác nhau 0.431.
Bộ dò 'Gemini sai' đọc từ trạng thái của Qwen: AUROC 0.754 (trên dữ liệu học, ngoài phần: 0.757).

**1. Trọng tài khi hai bên khác nhau** (213 câu khác; Qwen đúng trong số đó 0.099, Gemini đúng 0.751). Luôn theo Gemini 0.844; trọng tài học được 0.844 (chọn Qwen ở 0 câu); trần (biết trước bên đúng) 0.879.

**2. Chuyển câu sang Gemini: theo P(Qwen sai) so với theo lợi ích dự đoán P(Qwen sai, Gemini đúng) − P(Qwen đúng, Gemini sai)**

| Ngân sách | Ngẫu nhiên | Theo tác tử (đã khóa) | Theo lợi ích | Trần | Trong câu chuyển theo tác tử: lợi / hòa / hại |
|---|---|---|---|---|---|
| 10% | 0.590 | 0.605 | 0.623 | 0.662 | 0.51 / 0.41 / 0.08 |
| 30% | 0.646 | 0.682 | 0.700 | 0.862 | 0.47 / 0.47 / 0.07 |
| 50% | 0.704 | 0.767 | 0.779 | 0.879 | 0.47 / 0.48 / 0.06 |

**3. Một lần gọi Gemini, ba việc: kiểm toán PPI khi chỉ gọi Gemini ở phần được chuyển** (nhãn thay thế = Gemini khác Qwen ở câu đã gọi, xác suất của tác tử ở câu chưa gọi). 300 lần rút; giữ / sai / vượt đo ngoài tập kiểm toán.

| Mức | Nhãn người | Clopper–Pearson | PPI, gọi Gemini 0% (chỉ tác tử) | PPI, gọi 30% | PPI, gọi 50% | PPI, gọi 100% |
|---|---|---|---|---|---|---|
| 10% | 25 | 0.00 / 0.000 / 0% | 0.06 / 0.029 / 15% | 0.06 / 0.029 / 15% | 0.06 / 0.027 / 14% | 0.00 / 0.000 / 0% |
| 10% | 50 | 0.00 / 0.000 / 0% | 0.11 / 0.045 / 22% | 0.11 / 0.045 / 22% | 0.11 / 0.045 / 22% | 0.05 / 0.014 / 0% |
| 20% | 25 | 0.02 / 0.008 / 3% | 0.10 / 0.048 / 13% | 0.10 / 0.048 / 13% | 0.10 / 0.047 / 13% | 0.12 / 0.051 / 1% |
| 20% | 50 | 0.07 / 0.030 / 3% | 0.23 / 0.097 / 12% | 0.23 / 0.097 / 12% | 0.23 / 0.097 / 11% | 0.30 / 0.122 / 1% |

