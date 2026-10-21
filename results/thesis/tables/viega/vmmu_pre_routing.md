# Dò-trước trên phần VMMU chưa dùng — kết quả đăng ký trước (docs/vmmu_pre_routing_prereg.md)

Câu trong phần chưa dùng: 1497; có trạng thái: 1497; thiếu: 0; chạy bằng hệ thống khác: 16; đáp án chuẩn sai/mơ hồ/không hợp lệ: 26.

## Phân tích chính: 1455 câu; Qwen 0.815; Gemini 0.953

| Giả thuyết | Ước lượng [KTC 95%] | p một phía | p Holm | Kết luận |
|---|---|---|---|---|
| V1: AUROC Dò-trước (0.742) > đối chứng môn + độ dài (0.658) | +0.084 [+0.052; +0.117] | 0.0000 | 0.0000 | ĐẠT |
| V2: chuyển sớm 20% hơn ngẫu nhiên | +0.026 [+0.016; +0.038] | 0.0000 | 0.0000 | ĐẠT |

| Thước đo | Dò-trước | Đối chứng môn + độ dài |
|---|---|---|
| AUROC | 0.742 | 0.658 |
| AURC (lý tưởng 0.018) | 0.089 | 0.113 |
| ECE | 0.206 | 0.327 |
| APGR | 0.736 | 0.673 |
| CPT(80%) | 0.50 | 0.65 |

| Chuyển sớm | Độ chính xác | Ngẫu nhiên | Token suy nghĩ của Qwen tránh được |
|---|---|---|---|
| 10% | 0.845 | 0.829 | 14.8% |
| 20% | 0.869 | 0.843 | 28.8% |
| 30% | 0.891 | 0.857 | 40.2% |

| Môn | Số câu | Tỉ lệ Qwen sai | AUROC Dò-trước |
|---|---|---|---|
| Geography | 356 | 0.157 | 0.687 |
| Math | 304 | 0.066 | 0.621 |
| DrivingTest | 225 | 0.316 | 0.654 |
| Biology | 163 | 0.288 | 0.718 |
| Physics | 153 | 0.170 | 0.607 |
| Chemistry | 147 | 0.109 | 0.732 |
| IQTest | 107 | 0.308 | 0.842 |

## Phân tích độ nhạy: giữ tất cả: 1497 câu; Qwen 0.800; Gemini 0.935

| Giả thuyết | Ước lượng [KTC 95%] | p một phía | p Holm | Kết luận |
|---|---|---|---|---|
| V1: AUROC Dò-trước (0.723) > đối chứng môn + độ dài (0.634) | +0.089 [+0.058; +0.119] | 0.0000 | 0.0000 | ĐẠT |
| V2: chuyển sớm 20% hơn ngẫu nhiên | +0.026 [+0.016; +0.037] | 0.0000 | 0.0000 | ĐẠT |

| Thước đo | Dò-trước | Đối chứng môn + độ dài |
|---|---|---|
| AUROC | 0.723 | 0.634 |
| AURC (lý tưởng 0.021) | 0.103 | 0.132 |
| ECE | 0.193 | 0.312 |
| APGR | 0.734 | 0.670 |
| CPT(80%) | 0.50 | 0.65 |

| Chuyển sớm | Độ chính xác | Ngẫu nhiên | Token suy nghĩ của Qwen tránh được |
|---|---|---|---|
| 10% | 0.829 | 0.814 | 14.8% |
| 20% | 0.853 | 0.827 | 29.2% |
| 30% | 0.875 | 0.841 | 40.8% |

| Môn | Số câu | Tỉ lệ Qwen sai | AUROC Dò-trước |
|---|---|---|---|
| Geography | 365 | 0.178 | 0.672 |
| Math | 312 | 0.087 | 0.641 |
| DrivingTest | 227 | 0.313 | 0.652 |
| Biology | 170 | 0.306 | 0.713 |
| Physics | 159 | 0.176 | 0.597 |
| Chemistry | 154 | 0.136 | 0.684 |
| IQTest | 110 | 0.318 | 0.830 |

