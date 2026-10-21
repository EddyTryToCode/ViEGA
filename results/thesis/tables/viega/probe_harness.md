# Bộ dò cho harness: hiệu chỉnh, tốc độ, định tuyến sớm (thăm dò)

Tập học 1160 câu (hiệu chỉnh Platt bằng CV 5 phần trên tập học); kiểm tra 1330 câu MMMU-Pro giữ riêng.

| Bộ dò | Lớp | AUROC | Brier thô | Brier hiệu chỉnh | ECE thô | ECE hiệu chỉnh | Thời gian chấm / câu |
|---|---|---|---|---|---|---|---|
| do_truoc (pre) | 28 | 0.703 | 0.218 | 0.266 | 0.040 | 0.134 | 0.3 µs |
| do_sau (end) | 16 | 0.756 | 0.200 | 0.236 | 0.046 | 0.132 | 0.4 µs |

## Biểu đồ độ tin cậy (Dò-sau, bản thô)

| Rủi ro dự báo | Số câu | Tỉ lệ sai thực tế |
|---|---|---|
| 0.0–0.1 | 105 | 0.038 |
| 0.1–0.2 | 164 | 0.152 |
| 0.2–0.3 | 183 | 0.279 |
| 0.3–0.4 | 159 | 0.384 |
| 0.4–0.5 | 159 | 0.503 |
| 0.5–0.6 | 151 | 0.623 |
| 0.6–0.7 | 170 | 0.606 |
| 0.7–0.8 | 155 | 0.665 |
| 0.8–0.9 | 73 | 0.795 |
| 0.9–1.0 | 11 | 0.818 |

## Định tuyến sớm bằng Dò-trước (trước khi Qwen suy nghĩ)

Qwen một mình 0.558; Gemini một mình 0.818. Câu được chuyển thì Qwen không phải sinh token suy nghĩ nào.

| Chuyển | Độ chính xác | Ngẫu nhiên | Token suy nghĩ của Qwen tiết kiệm được |
|---|---|---|---|
| 10% | 0.587 | 0.584 | 10.0% |
| 20% | 0.629 | 0.610 | 22.8% |
| 30% | 0.663 | 0.636 | 36.0% |

## Đề tiếng Việt: tập Kiểm tra VMMU (không có trong tập học)

200 câu; Qwen một mình 0.680; Gemini một mình 0.935.

| Bộ dò | AUROC | ECE | Chuyển 20%: đúng | Ngẫu nhiên | Bớt token |
|---|---|---|---|---|---|
| do_truoc (pre) | 0.742 | 0.130 | 0.780 | 0.731 | 35.6% |
| do_sau (end) | 0.824 | 0.113 | 0.810 | 0.731 | 41.9% |
