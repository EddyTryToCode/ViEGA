# Lặp vòng dưới giải mã lấy mẫu (nhiệt độ 0,6) — kết quả đăng ký trước (docs/sampling_prereg.md)

Run E10/thinking/SC1: 240 câu (MMMU-Pro `LM`, ngoài E9). Bộ dò mốc 0 học trên 1251 câu (nhãn tham lam), lớp 24.

## Kiểm định (Holm cho 2)

| | Bộ dò | Hộp đen | Hiệu [KTC 95%] | p | p Holm | Kết luận |
|---|---|---|---|---|---|---|
| Q1: AUROC đoán lặp vòng dưới lấy mẫu (24 câu lặp) | 0.919 | 0.816 | +0.103 [+0.041; +0.164] | 0.0000 | 0.0000 | ĐẠT |
| Q2: token suy nghĩ còn dùng khi chuyển 25% trước khi nghĩ | 74.3% | 77.7% | -3.4% [-11.6%; +3.2%] | 0.1385 | 0.1385 | KHÔNG ĐẠT |
| Q2: độ chính xác (báo kèm) | 0.679 | 0.671 | +0.008 [-0.025; +0.046] | – | – | – |

## Mô tả: lấy mẫu so với tham lam trên cùng câu

| | Tham lam | Lấy mẫu |
|---|---|---|
| Tỉ lệ lặp vòng | 23.8% | 10.0% |
| Phần token suy nghĩ của câu lặp | 68.0% | 33.0% |
| Token trung bình mỗi câu | 4506 | 3795 |
| Độ chính xác | 0.571 | 0.621 |

Độ chính xác lấy mẫu − tham lam: +0.050 [+0.000; +0.104]. Câu lặp khi tham lam còn lặp khi lấy mẫu: 38.6%; câu không lặp khi tham lam nhưng lặp khi lấy mẫu: 1.1%.

Gộp với E9 SC1 (370 câu, 42 câu lặp): AUROC bộ dò 0.922 vs hộp đen 0.803.
