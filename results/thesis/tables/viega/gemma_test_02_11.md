# Giám khảo khác họ trên Test (docs/gemma_02_11_lock.md, đăng ký mới, khám phá sau khi đã mở nhãn tổng hợp)

Đã chạy 200/917 câu (VMMU 109/417, EXAMS-V 91/500), câu bất định nhất trước. Hệ số bộ gộp: [0.692, 1.35], học trên 139 câu Val.

## Giả thuyết chính

AURC tác tử 0.1436 → tác tử + giám khảo 0.1462; hiệu +0.0027 [-0.0041; +0.0096], p một phía 0.7768: **không đạt**.

## Theo bộ

| Bộ | Câu | AUROC tác tử | + giám khảo | Hiệu [KTC 95%] | AURC tác tử | + giám khảo | ECE / NLL tác tử | ECE / NLL + giám khảo |
|---|---|---|---|---|---|---|---|---|
| VMMU | 417 | 0.804 | 0.796 | -0.008 [-0.043; +0.024] | 0.097 | 0.106 | 0.088 / 0.455 | 0.051 / 0.444 |
| EXAMS-V | 500 | 0.732 | 0.728 | -0.004 [-0.027; +0.020] | 0.170 | 0.173 | 0.100 / 0.560 | 0.092 / 0.566 |
| Hai tập sạch | 917 | 0.748 | 0.748 | -0.000 [-0.020; +0.018] | 0.144 | 0.146 | 0.061 / 0.512 | 0.052 / 0.510 |

## Trên các câu đã chạy (nhóm bất định, không đại diện cả bộ)

| Bộ | Câu | Không chốt được | Qwen | Gemma (không chốt tính sai) | Gemma trên câu chốt được / Qwen cùng câu | Đổi sang Gemma khi chốt được và khác | Gemini | Sai khi trùng / khác |
|---|---|---|---|---|---|---|---|---|
| VMMU | 109 | 0.294 | 0.596 | 0.495 | 0.701 / 0.623 | 0.651 (đổi 0.27) | 0.917 | 0.208 / 0.557 |
| EXAMS-V | 91 | 0.440 | 0.429 | 0.363 | 0.647 / 0.353 | 0.593 (đổi 0.26) | nan | 0.370 / 0.656 |

## Toàn bộ, sau khi áp luật đổi đáp án (câu chưa chạy giữ Qwen)

| Bộ | Câu | Qwen một mình | Qwen + đổi sang Gemma | Gemini một mình |
|---|---|---|---|---|
| VMMU | 417 | 0.758 | 0.772 | 0.950 |
| EXAMS-V | 500 | 0.710 | 0.740 | nan |
