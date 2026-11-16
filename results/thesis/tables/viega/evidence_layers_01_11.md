# Bằng chứng, lớp và kinh nghiệm (thăm dò 01/11/2026, không phải kết quả giữ riêng)

## 1. Trang thật và trang trắng, token cuối của câu lệnh

Bộ dò học trên phần phát triển, trang thật. Đo trên các câu không dùng để học.

### MMMU-Pro (1330 câu)

| Lớp | Khoảng cách thật–trắng (so với khoảng cách giữa hai câu) | AUROC trang thật | AUROC trang trắng | Tương quan điểm rủi ro |
|---|---|---|---|---|
| 6 | 2.19 | 0.600 | 0.496 | 0.28 |
| 12 | 2.17 | 0.593 | 0.517 | 0.28 |
| 16 | 2.49 | 0.634 | 0.514 | 0.33 |
| 20 | 2.73 | 0.699 | 0.482 | -0.06 |
| 24 | 2.80 | 0.701 | 0.478 | -0.07 |
| 28 | 2.54 | 0.703 | 0.508 | 0.04 |
| 32 | 2.43 | 0.699 | 0.477 | 0.04 |
| 36 | 2.30 | 0.697 | 0.506 | 0.04 |

### VMMU (200 câu)

| Lớp | Khoảng cách thật–trắng (so với khoảng cách giữa hai câu) | AUROC trang thật | AUROC trang trắng | Tương quan điểm rủi ro |
|---|---|---|---|---|
| 6 | 3.23 | 0.652 | 0.529 | 0.26 |
| 12 | 3.00 | 0.677 | 0.512 | 0.30 |
| 16 | 3.39 | 0.644 | 0.501 | 0.12 |
| 20 | 3.19 | 0.744 | 0.490 | 0.21 |
| 24 | 3.16 | 0.744 | 0.482 | 0.06 |
| 28 | 2.96 | 0.742 | 0.482 | 0.17 |
| 32 | 2.87 | 0.728 | 0.589 | 0.26 |
| 36 | 2.64 | 0.742 | 0.583 | 0.35 |

## 2. Bộ dò ở từng lớp, cùng các phần chia

| Lớp | Trước khi nghĩ: MMMU-Pro / VMMU | Sau khi nghĩ: MMMU-Pro / VMMU |
|---|---|---|
| 6 | 0.635 / 0.689 | 0.756 / 0.810 |
| 12 | 0.639 / 0.686 | 0.766 / 0.810 |
| 16 | 0.665 / 0.692 | 0.773 / 0.808 |
| 20 | 0.713 / 0.733 | 0.786 / 0.807 |
| 24 | 0.722 / 0.745 | 0.779 / 0.803 |
| 28 | 0.725 / 0.738 | 0.781 / 0.799 |
| 32 | 0.720 / 0.738 | 0.782 / 0.801 |
| 36 | 0.722 / 0.738 | 0.779 / 0.804 |

| Sau khi nghĩ | MMMU-Pro | VMMU |
|---|---|---|
| Lớp 16 (mốc) | 0.773 | 0.808 |
| Trung bình 8 lớp | 0.788 | 0.816 |
| Mỗi câu chọn lớp tự tin nhất | 0.782 | 0.812 |
| Chỉ độ lệch giữa các lớp | 0.526 | 0.532 |

Tương quan điểm giữa các lớp: trung vị 0.90, thấp nhất 0.85, cao nhất 0.98.
Trần không dùng được: nếu biết trước đáp án và mỗi câu chọn lớp có lợi nhất: MMMU-Pro 0.932, VMMU 0.930.

## 3. Kinh nghiệm: nhãn của 30 câu giống nhất ở đề hoặc câu khác

| Tín hiệu | MMMU-Pro (toàn bộ / trong môn) | VMMU (toàn bộ / trong môn) |
|---|---|---|
| Tỉ lệ sai theo môn | 0.623 / 0.378 | 0.595 / 0.426 |
| Kinh nghiệm | 0.698 / 0.627 | 0.722 / 0.679 |
| Kinh nghiệm, nhãn xáo | 0.510 / 0.522 | 0.512 / 0.480 |
| Dò-trước | 0.725 / 0.671 | 0.738 / 0.704 |
| Dò-trước + kinh nghiệm | 0.726 / 0.668 | 0.741 / 0.707 |
| Dò-sau | 0.773 / 0.738 | 0.808 / 0.784 |
| Dò-sau + kinh nghiệm | 0.776 / 0.742 | 0.809 / 0.787 |

## Khoảng tin cậy theo đề, so với lớp 16 sau khi nghĩ

| Tín hiệu | MMMU-Pro | VMMU |
|---|---|---|
| Trung bình 8 lớp | +0.015 [+0.008; +0.024] | +0.008 [-0.001; +0.016] |
| Mỗi câu chọn lớp tự tin nhất | +0.010 [+0.000; +0.019] | +0.004 [-0.006; +0.014] |
