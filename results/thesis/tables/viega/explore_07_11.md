# KHÁM PHÁ 07/11 (nhãn mọi bộ ở đây đã mở; không phải kết quả xác nhận)

## B. Dò-sau khi chuyển sang bộ đề không có trong dữ liệu học: căn giữa trạng thái theo từng bộ (không cần nhãn)

Học trên hai bộ còn lại (mọi câu đã có nhãn), chấm trên bộ bị bỏ ra. Căn giữa: trừ trung bình trạng thái của từng bộ, tính trên chính các câu của bộ đó, không dùng nhãn. Cùng C = 0,001.

| Bộ bỏ ra | Câu | Phân biệt bộ đề từ trạng thái (AUROC) | Gốc | Căn giữa | Căn giữa + chuẩn hóa | Hiệu căn giữa [KTC 95%] |
|---|---|---|---|---|---|---|
| EXAMS-V cũ | 500 | 0.999 | 0.699 | 0.675 | 0.696 | -0.024 [-0.032; -0.016] |
| VMMU | 1105 | 1.000 | 0.748 | 0.747 | 0.746 | -0.002 [-0.005; +0.002] |
| MMMU-Pro | 2105 | 1.000 | 0.730 | 0.729 | 0.729 | -0.001 [-0.002; -0.000] |

## A. Đặt ngưỡng bảo đảm trên bộ đề mới với ít nhãn người: dùng câu trả lời Gemini làm nhãn thay thế, sửa lệch bằng tập kiểm toán nhỏ (PPI)

### Bộ mới giả định: VMMU phần Chấm (417 câu, Qwen sai 0.242; Gemini khác Qwen 0.235)

Nhãn thay thế: AUROC của 'Gemini khác Qwen' 0.939, của tác tử có thêm Gemini 0.952. Phương sai của nhãn 0.184; của phần dư y − f: Gemini khác 0.041, tác tử + Gemini 0.040.

300 lần rút ngẫu nhiên tập kiểm toán; giữ và sai đo trên các câu ngoài tập kiểm toán. 'Vượt' = tỉ lệ lần rút có sai thực tế lớn hơn mức cho phép (bảo đảm 95% thì phải quanh hoặc dưới 5%).

| Mức | Cách đặt ngưỡng | Nhãn người | Giữ | Sai | Vượt |
|---|---|---|---|---|---|
| 10% | Không kiểm toán (ngưỡng từ dữ liệu học) | 0 | 0.415 | 0.058 | 0.0% |
| 10% | Chỉ Gemini làm nhãn, không nhãn người | 0 | 0.494 | 0.077 | 0.3% |
| 10% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 25 | 0.000 | 0.000 | 0.0% |
| 10% | Kiểm toán + Gemini khác Qwen (PPI) | 25 | 0.380 | 0.060 | 0.0% |
| 10% | Kiểm toán + tác tử có Gemini (PPI) | 25 | 0.340 | 0.056 | 23.0% |
| 10% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 50 | 0.023 | 0.005 | 3.0% |
| 10% | Kiểm toán + Gemini khác Qwen (PPI) | 50 | 0.377 | 0.058 | 0.0% |
| 10% | Kiểm toán + tác tử có Gemini (PPI) | 50 | 0.373 | 0.059 | 16.7% |
| 10% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 100 | 0.151 | 0.026 | 5.3% |
| 10% | Kiểm toán + Gemini khác Qwen (PPI) | 100 | 0.369 | 0.054 | 4.7% |
| 10% | Kiểm toán + tác tử có Gemini (PPI) | 100 | 0.392 | 0.059 | 11.0% |
| 20% | Không kiểm toán (ngưỡng từ dữ liệu học) | 0 | 0.653 | 0.133 | 0.0% |
| 20% | Chỉ Gemini làm nhãn, không nhãn người | 0 | 0.835 | 0.175 | 0.2% |
| 20% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 25 | 0.139 | 0.027 | 1.7% |
| 20% | Kiểm toán + Gemini khác Qwen (PPI) | 25 | 0.678 | 0.143 | 1.0% |
| 20% | Kiểm toán + tác tử có Gemini (PPI) | 25 | 0.668 | 0.139 | 7.0% |
| 20% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 50 | 0.415 | 0.077 | 2.7% |
| 20% | Kiểm toán + Gemini khác Qwen (PPI) | 50 | 0.705 | 0.143 | 1.0% |
| 20% | Kiểm toán + tác tử có Gemini (PPI) | 50 | 0.721 | 0.146 | 5.3% |
| 20% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 100 | 0.621 | 0.118 | 4.0% |
| 20% | Kiểm toán + Gemini khác Qwen (PPI) | 100 | 0.762 | 0.156 | 2.7% |
| 20% | Kiểm toán + tác tử có Gemini (PPI) | 100 | 0.776 | 0.160 | 6.0% |
| 30% | Không kiểm toán (ngưỡng từ dữ liệu học) | 0 | 0.852 | 0.183 | 0.0% |
| 30% | Chỉ Gemini làm nhãn, không nhãn người | 0 | 1.000 | 0.242 | 0.0% |
| 30% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 25 | 0.503 | 0.103 | 0.0% |
| 30% | Kiểm toán + Gemini khác Qwen (PPI) | 25 | 0.917 | 0.212 | 0.0% |
| 30% | Kiểm toán + tác tử có Gemini (PPI) | 25 | 0.919 | 0.214 | 0.0% |
| 30% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 50 | 0.781 | 0.170 | 0.0% |
| 30% | Kiểm toán + Gemini khác Qwen (PPI) | 50 | 0.966 | 0.229 | 0.0% |
| 30% | Kiểm toán + tác tử có Gemini (PPI) | 50 | 0.969 | 0.230 | 0.0% |
| 30% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 100 | 0.910 | 0.209 | 0.0% |
| 30% | Kiểm toán + Gemini khác Qwen (PPI) | 100 | 0.992 | 0.239 | 0.0% |
| 30% | Kiểm toán + tác tử có Gemini (PPI) | 100 | 0.994 | 0.240 | 0.0% |

### Bộ mới giả định: MMMU-Pro phần Chấm phụ (494 câu, Qwen sai 0.437; Gemini khác Qwen 0.431)

Nhãn thay thế: AUROC của 'Gemini khác Qwen' 0.907, của tác tử có thêm Gemini 0.932. Phương sai của nhãn 0.246; của phần dư y − f: Gemini khác 0.091, tác tử + Gemini 0.081.

300 lần rút ngẫu nhiên tập kiểm toán; giữ và sai đo trên các câu ngoài tập kiểm toán. 'Vượt' = tỉ lệ lần rút có sai thực tế lớn hơn mức cho phép (bảo đảm 95% thì phải quanh hoặc dưới 5%).

| Mức | Cách đặt ngưỡng | Nhãn người | Giữ | Sai | Vượt |
|---|---|---|---|---|---|
| 10% | Không kiểm toán (ngưỡng từ dữ liệu học) | 0 | 0.221 | 0.082 | 2.7% |
| 10% | Chỉ Gemini làm nhãn, không nhãn người | 0 | 0.000 | 0.000 | 0.0% |
| 10% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 25 | 0.000 | 0.000 | 0.0% |
| 10% | Kiểm toán + Gemini khác Qwen (PPI) | 25 | 0.002 | 0.001 | 0.3% |
| 10% | Kiểm toán + tác tử có Gemini (PPI) | 25 | 0.001 | 0.000 | 0.0% |
| 10% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 50 | 0.000 | 0.000 | 0.0% |
| 10% | Kiểm toán + Gemini khác Qwen (PPI) | 50 | 0.046 | 0.013 | 1.3% |
| 10% | Kiểm toán + tác tử có Gemini (PPI) | 50 | 0.051 | 0.020 | 2.7% |
| 10% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 100 | 0.007 | 0.003 | 2.3% |
| 10% | Kiểm toán + Gemini khác Qwen (PPI) | 100 | 0.114 | 0.032 | 1.3% |
| 10% | Kiểm toán + tác tử có Gemini (PPI) | 100 | 0.109 | 0.040 | 5.7% |
| 20% | Không kiểm toán (ngưỡng từ dữ liệu học) | 0 | 0.475 | 0.208 | 79.2% |
| 20% | Chỉ Gemini làm nhãn, không nhãn người | 0 | 0.378 | 0.144 | 0.0% |
| 20% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 25 | 0.008 | 0.004 | 1.0% |
| 20% | Kiểm toán + Gemini khác Qwen (PPI) | 25 | 0.109 | 0.044 | 0.0% |
| 20% | Kiểm toán + tác tử có Gemini (PPI) | 25 | 0.126 | 0.054 | 7.0% |
| 20% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 50 | 0.066 | 0.029 | 2.0% |
| 20% | Kiểm toán + Gemini khác Qwen (PPI) | 50 | 0.289 | 0.116 | 0.7% |
| 20% | Kiểm toán + tác tử có Gemini (PPI) | 50 | 0.287 | 0.117 | 8.0% |
| 20% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 100 | 0.164 | 0.072 | 5.0% |
| 20% | Kiểm toán + Gemini khác Qwen (PPI) | 100 | 0.276 | 0.109 | 2.3% |
| 20% | Kiểm toán + tác tử có Gemini (PPI) | 100 | 0.303 | 0.121 | 5.7% |
| 30% | Không kiểm toán (ngưỡng từ dữ liệu học) | 0 | 0.751 | 0.356 | 100.0% |
| 30% | Chỉ Gemini làm nhãn, không nhãn người | 0 | 0.597 | 0.278 | 2.1% |
| 30% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 25 | 0.070 | 0.032 | 1.7% |
| 30% | Kiểm toán + Gemini khác Qwen (PPI) | 25 | 0.387 | 0.179 | 3.0% |
| 30% | Kiểm toán + tác tử có Gemini (PPI) | 25 | 0.373 | 0.172 | 10.3% |
| 30% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 50 | 0.252 | 0.112 | 3.3% |
| 30% | Kiểm toán + Gemini khác Qwen (PPI) | 50 | 0.446 | 0.197 | 3.3% |
| 30% | Kiểm toán + tác tử có Gemini (PPI) | 50 | 0.463 | 0.205 | 7.0% |
| 30% | Kiểm toán, Clopper–Pearson (cách đã khóa) | 100 | 0.422 | 0.184 | 3.7% |
| 30% | Kiểm toán + Gemini khác Qwen (PPI) | 100 | 0.514 | 0.229 | 2.7% |
| 30% | Kiểm toán + tác tử có Gemini (PPI) | 100 | 0.528 | 0.237 | 4.3% |

