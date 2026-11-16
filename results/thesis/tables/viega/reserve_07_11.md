# Kiểm định xác nhận trên câu EXAMS-V dự trữ (docs/plan_07_11.md), chấm một lần

695 câu, Qwen sai 0.209. Học trên 3710 câu (bản không có EXAMS-V cũ: 3210).

| Phương pháp | AUROC | AURC | Đúng khi giữ 50 / 70 / 90% |
|---|---|---|---|
| Số token | 0.515 | 0.231 | 0.793 / 0.813 / 0.818 |
| Entropy kiểu DeepConf | 0.572 | 0.209 | 0.827 / 0.829 / 0.816 |
| Dò-trước lớp 24 | 0.800 | 0.086 | 0.928 / 0.905 / 0.843 |
| Chữ của lời giải | 0.785 | 0.094 | 0.934 / 0.901 / 0.832 |
| Tự chấm kèm lời giải | 0.748 | 0.113 | 0.902 / 0.883 / 0.840 |
| Dò-sau lớp 24 | 0.848 | 0.066 | 0.948 / 0.936 / 0.846 |
| Dò-sau lớp 24, học không có EXAMS-V cũ | 0.694 | 0.137 | 0.879 / 0.874 / 0.827 |
| Tác tử một lượt đọc | 0.849 | 0.066 | 0.951 / 0.926 / 0.848 |

## Ba giả thuyết chính (Holm cho 3, một phía, lấy mẫu lại theo câu)

| Giả thuyết | Hiệu | KTC 95% | p | p Holm | Kết luận |
|---|---|---|---|---|---|
| 1. Dò-sau hơn entropy, AUROC | +0.2761 | [+0.2131; +0.3412] | 0.0000 | 0.0000 | đạt |
| 2. Dò-sau hơn số token, AUROC | +0.3328 | [+0.2621; +0.4040] | 0.0000 | 0.0000 | đạt |
| 3. Dò-sau học có EXAMS-V cũ hơn không có, AUROC | +0.1540 | [+0.1082; +0.2023] | 0.0000 | 0.0000 | đạt |

Phụ: AURC tác tử − Dò-sau -0.0006 [-0.0057; +0.0046] (hai phía).

## Có điều kiện: chọn câu kiểm bằng Gemini theo độ bất định so với ngẫu nhiên (lặp lại giả thuyết 2 cũ bằng tiếng Anh)

| Ngân sách | Tác tử: NLL / AUROC | Ngẫu nhiên: NLL | Hiệu NLL [KTC 95%] | p một phía | Chuyển câu sang Gemini: tác tử / ngẫu nhiên |
|---|---|---|---|---|---|
| 10% | 0.384 / 0.814 | 0.373 | +0.0112 [-0.0116; +0.0350] | 0.8310 | 0.820 / 0.798 |
| 30% (chính) | 0.403 / 0.749 | 0.369 | +0.0340 [+0.0044; +0.0640] | 0.9858 | 0.843 / 0.811 |
| 50% | 0.380 / 0.802 | 0.365 | +0.0147 [-0.0099; +0.0387] | 0.8762 | 0.850 / 0.825 |

Qwen một mình 0.791; Gemini một mình 0.859.

## Bảo đảm mức sai: ngưỡng từ dữ liệu học so với ngưỡng đặt lại trên 100 câu dự trữ đầu tiên; đo trên các câu còn lại

| Mức cho phép | Không kiểm toán: giữ / sai | Kiểm toán 100 câu: giữ / sai | Trọng số dịch chuyển, không nhãn: giữ / sai |
|---|---|---|---|
| 10% | 0.659 / 0.059 | không có ngưỡng | 0.751 / 0.089 |
| 20% | 0.879 / 0.149 | 0.871 / 0.145 | 0.998 / 0.209 |
| 30% | 0.988 / 0.201 | 0.998 / 0.209 | 1.000 / 0.210 |

## Phụ lục 07/11: kiểm toán ít nhãn, Gemini khác Qwen làm nhãn thay thế (PPI), đo trên cùng các câu còn lại

| Mức cho phép | Nhãn người | Clopper–Pearson: giữ / sai | PPI: giữ / sai | PPI nửa lượt Gemini (30% chuyển + 20% ngẫu nhiên): giữ / sai |
|---|---|---|---|---|
| 10% | 25 | 0.000 / nan | 0.000 / nan | 0.000 / nan |
| 10% | 50 | 0.000 / nan | 0.000 / nan | 0.000 / nan |
| 10% | 100 | 0.000 / nan | 0.176 / 0.019 | 0.175 / 0.010 |
| 20% | 25 | 0.000 / nan | 0.820 / 0.117 | 0.000 / nan |
| 20% | 50 | 0.871 / 0.145 | 0.748 / 0.088 | 0.000 / nan |
| 20% | 100 | 0.871 / 0.145 | 0.827 / 0.124 | 0.217 / 0.031 |
| 30% | 25 | 0.871 / 0.145 | 0.965 / 0.188 | 0.000 / nan |
| 30% | 50 | 0.976 / 0.194 | 0.976 / 0.194 | 0.000 / nan |
| 30% | 100 | 0.998 / 0.209 | 1.000 / 0.210 | 1.000 / 0.210 |

Phụ (phụ lục 07/11): Dò-sau học không có MMMU-Pro cũ 0.849 so với bản chính 0.848, hiệu +0.0010 [-0.0042; +0.0062].
