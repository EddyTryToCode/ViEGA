# Năm mô hình: bảng phụ (docs/plan_khac_ho_14_11.md)

## Trên cùng 870 câu Chấm mà cả năm mô hình đều có trạng thái (mô tả)

| Mô hình | Mô hình đúng | Entropy | Dò-sau | Tác tử | Gửi Gemini để đi 75% quãng: tác tử / ngẫu nhiên |
|---|---|---|---|---|---|
| Qwen3-VL-8B-Thinking | 0.787 | 0.747 | 0.808 | 0.816 | 38% / 75% |
| Qwen3-VL-4B-Thinking | 0.687 | 0.666 | 0.848 | 0.851 | 39% / 75% |
| Qwen3-VL-8B-Instruct | 0.616 | 0.549 | 0.816 | 0.806 | 44% / 75% |
| GLM-4.6V-Flash | 0.671 | 0.743 | 0.754 | 0.771 | 45% / 75% |
| Ministral 3 8B Instruct | 0.505 | 0.647 | 0.739 | 0.752 | 56% / 75% |

## Từ chối có bảo đảm và ECE của tác tử (khám phá; ngưỡng Clopper–Pearson 95% đặt trên 4 phần, áp cho phần còn lại)

| Mô hình | Câu | ECE | Mức 10%: giữ / sai | Mức 20%: giữ / sai | Mức 30%: giữ / sai |
|---|---|---|---|---|---|
| Qwen3-VL-8B-Thinking | 917 | 0.049 | 0.58 / 0.077 | 0.90 / 0.176 | 1.00 / 0.216 |
| Qwen3-VL-4B-Thinking | 914 | 0.047 | 0.51 / 0.077 | 0.75 / 0.180 | 0.92 / 0.273 |
| Qwen3-VL-8B-Instruct | 896 | 0.042 | 0.24 / 0.055 | 0.53 / 0.182 | 0.71 / 0.275 |
| GLM-4.6V-Flash | 916 | 0.041 | 0.22 / 0.089 | 0.57 / 0.177 | 0.85 / 0.266 |
| Ministral 3 8B Instruct | 894 | 0.047 | 0.02 / 0.118 (vượt) | 0.19 / 0.153 | 0.37 / 0.254 |
