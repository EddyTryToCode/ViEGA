# KHÁM PHÁ 07/11, phần 3 (nhãn các bộ này đã mở; chưa đọc nhãn dự trữ)

## VMMU phần Chấm (417 câu)

**1–2. Cách kiểm toán.** 200 lần rút; giữ / sai / tỉ lệ vượt, đo ngoài tập kiểm toán. 'Tuần tự' = dò ngưỡng từ câu chắc nhất, dừng ở ngưỡng đầu tiên không đạt.

| Mức | Nhãn người | Clopper–Pearson | CP tuần tự | PPI, Gemini mọi câu | PPI tuần tự | PPI tuần tự, kiểm toán chủ động | PPI tuần tự, Gemini 30% chuyển + 20% ngẫu nhiên |
|---|---|---|---|---|---|---|---|
| 10% | 25 | 0.00 / 0.000 / 0% | 0.00 / 0.000 / 0% | 0.39 / 0.064 / 0% | 0.39 / 0.064 / 0% | 0.34 / 0.054 / 0% | 0.27 / 0.042 / 8% |
| 10% | 50 | 0.03 / 0.006 / 4% | 0.00 / 0.000 / 0% | 0.37 / 0.059 / 0% | 0.36 / 0.057 / 0% | 0.40 / 0.063 / 0% | 0.21 / 0.032 / 5% |
| 20% | 25 | 0.16 / 0.032 / 3% | 0.00 / 0.000 / 0% | 0.62 / 0.131 / 0% | 0.62 / 0.130 / 0% | 0.67 / 0.140 / 0% | 0.54 / 0.107 / 4% |
| 20% | 50 | 0.42 / 0.079 / 6% | 0.00 / 0.000 / 0% | 0.69 / 0.139 / 0% | 0.55 / 0.112 / 0% | 0.57 / 0.113 / 0% | 0.50 / 0.097 / 3% |

**3. Ba cấp: giữ / Gemini (30% câu bất định nhất) / người.** Sau Gemini: đúng 0.863. Người sửa đúng mọi câu được giao.

| Ngân sách người | Ngẫu nhiên | Câu Qwen bất định nhất (ngoài phần đã chuyển) | Theo rủi ro của đáp án cuối (bộ dò 'Gemini sai' + khác nhau) | Trần |
|---|---|---|---|---|
| 3% | 0.867 | 0.873 | 0.873 | 0.892 |
| 5% | 0.870 | 0.878 | 0.878 | 0.911 |
| 10% | 0.877 | 0.902 | 0.902 | 0.962 |

AUROC cho 'đáp án cuối sai': rủi ro đáp án cuối 0.755; P(Qwen sai) 0.621.

## MMMU-Pro phần Chấm phụ (494 câu)

**1–2. Cách kiểm toán.** 200 lần rút; giữ / sai / tỉ lệ vượt, đo ngoài tập kiểm toán. 'Tuần tự' = dò ngưỡng từ câu chắc nhất, dừng ở ngưỡng đầu tiên không đạt.

| Mức | Nhãn người | Clopper–Pearson | CP tuần tự | PPI, Gemini mọi câu | PPI tuần tự | PPI tuần tự, kiểm toán chủ động | PPI tuần tự, Gemini 30% chuyển + 20% ngẫu nhiên |
|---|---|---|---|---|---|---|---|
| 10% | 25 | 0.00 / 0.000 / 0% | 0.00 / 0.000 / 0% | 0.00 / 0.000 / 0% | 0.00 / 0.000 / 0% | 0.00 / 0.000 / 0% | 0.00 / 0.000 / 0% |
| 10% | 50 | 0.00 / 0.000 / 0% | 0.00 / 0.000 / 0% | 0.04 / 0.010 / 0% | 0.01 / 0.003 / 0% | 0.00 / 0.000 / 0% | 0.02 / 0.006 / 1% |
| 20% | 25 | 0.01 / 0.003 / 1% | 0.00 / 0.000 / 0% | 0.13 / 0.053 / 0% | 0.12 / 0.046 / 0% | 0.10 / 0.038 / 0% | 0.07 / 0.030 / 4% |
| 20% | 50 | 0.07 / 0.032 / 6% | 0.00 / 0.000 / 0% | 0.29 / 0.117 / 1% | 0.28 / 0.111 / 0% | 0.30 / 0.118 / 2% | 0.13 / 0.053 / 4% |

**3. Ba cấp: giữ / Gemini (30% câu bất định nhất) / người.** Sau Gemini: đúng 0.682. Người sửa đúng mọi câu được giao.

| Ngân sách người | Ngẫu nhiên | Câu Qwen bất định nhất (ngoài phần đã chuyển) | Theo rủi ro của đáp án cuối (bộ dò 'Gemini sai' + khác nhau) | Trần |
|---|---|---|---|---|
| 3% | 0.691 | 0.696 | 0.698 | 0.711 |
| 5% | 0.698 | 0.709 | 0.713 | 0.731 |
| 10% | 0.714 | 0.747 | 0.739 | 0.781 |

AUROC cho 'đáp án cuối sai': rủi ro đáp án cuối 0.775; P(Qwen sai) 0.617.

