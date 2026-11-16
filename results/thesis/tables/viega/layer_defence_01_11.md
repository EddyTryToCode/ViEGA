# Vì sao chọn lớp này? (thăm dò 01/11/2026, không phải kết quả giữ riêng)

## Lớp, trước khi nghĩ

| Bộ đề | AUROC theo lớp (6, 12, 16, 20, 24, 28, 32, 36) | Tập không phân biệt được với lớp tốt nhất | Tần suất đứng đầu |
|---|---|---|---|
| MMMU-Pro | 0.635 0.639 0.665 0.713 0.722 0.725 0.720 0.722 | [24, 28, 36] | 28:0.70 24:0.14 36:0.13 |
| VMMU | 0.689 0.686 0.692 0.733 0.745 0.738 0.738 0.738 | [24, 28, 32, 36] | 24:0.81 36:0.10 28:0.06 |

Chọn lớp trên nửa số đề rồi đo trên nửa còn lại, 200 lần: chọn {20: 2, 24: 107, 28: 72, 32: 5, 36: 14}; mất so với lớp tốt nhất của nửa kia: trung bình 0.0034, phân vị 95 0.0087.

## Lớp, sau khi nghĩ

| Bộ đề | AUROC theo lớp (6, 12, 16, 20, 24, 28, 32, 36) | Tập không phân biệt được với lớp tốt nhất | Tần suất đứng đầu |
|---|---|---|---|
| MMMU-Pro | 0.756 0.766 0.773 0.786 0.779 0.781 0.782 0.779 | [20, 24, 28, 32, 36] | 20:0.73 32:0.14 28:0.06 |
| VMMU | 0.810 0.810 0.808 0.807 0.803 0.799 0.801 0.804 | [6, 12, 16, 20, 24, 28, 32, 36] | 6:0.35 12:0.30 16:0.12 |

Chọn lớp trên nửa số đề rồi đo trên nửa còn lại, 200 lần: chọn {16: 3, 20: 160, 24: 6, 28: 1, 32: 21, 36: 9}; mất so với lớp tốt nhất của nửa kia: trung bình 0.0027, phân vị 95 0.0119.

## Thông tin, tính bằng bit mỗi câu

| Tín hiệu | MMMU-Pro: bit (phần trăm của H(nhãn)) | VMMU: bit (phần trăm của H(nhãn)) |
|---|---|---|
| Dò-trước | 0.116 (11.7%) | 0.106 (12.4%) |
| Dò-sau | 0.176 (17.8%) | 0.181 (21.2%) |
| Dò-sau, trung bình 8 lớp | 0.199 (20.1%) | 0.193 (22.6%) |
| Chỉ entropy và số token | 0.130 (13.1%) | 0.099 (11.6%) |
| Dò-trước + Dò-sau + entropy | 0.193 (19.5%) | 0.179 (21.0%) |

## Công cụ so đáp án, không cần trạng thái

| Công cụ | Bộ đề | Số câu | Khác nhau | P(sai khi khác) | P(sai khi giống) | AUROC một mình | Cộng vào Dò-sau |
|---|---|---|---|---|---|---|---|
| Khác đáp án Gemini đã lưu | MMMU-Pro | 1714 | 0.425 | 0.898 | 0.096 | 0.898 | 0.770 → 0.922 |
| Khác đáp án Gemini đã lưu | VMMU | 1128 | 0.268 | 0.924 | 0.041 | 0.932 | 0.807 → 0.953 |
| Khác lần chạy thứ hai | MMMU-Pro | 925 | 0.280 | 0.772 | 0.315 | 0.687 | 0.769 → 0.804 |
| Khác lần chạy thứ hai | VMMU | 196 | 0.235 | 0.609 | 0.233 | 0.655 | 0.832 → 0.821 |

## Độ rộng khoảng tin cậy của hiệu AUROC giữa hai lớp kề nhau (lấy mẫu lại, ước tính)

| Số câu | Sau khi nghĩ, lớp 16 và 20: nửa độ rộng KTC 95% | Trước khi nghĩ, lớp 24 và 28 |
|---|---|---|
| 270 | ±0.022 | ±0.017 |
| 500 | ±0.016 | ±0.013 |
| 748 | ±0.013 | ±0.010 |
| 1130 | ±0.011 | ±0.008 |
| 1730 | ±0.008 | ±0.007 |
