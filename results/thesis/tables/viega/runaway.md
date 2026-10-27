# Lời giải chạy mất kiểm soát đoán được trước khi nghĩ? — kết quả đăng ký trước (docs/runaway_prereg.md)

Học (8B): 1251 câu. E7 (lời dặn tiếng Anh): 610 câu. 4B: học 400, kiểm tra 400 (thiếu p_direct: 0).

## Giả thuyết (Holm cho 4) — AUROC đoán lặp vòng trước khi nghĩ

| Giả thuyết | Bộ dò | Hộp đen | Hiệu [KTC 95%] | p | p Holm | Kết luận |
|---|---|---|---|---|---|---|
| R1: Qwen3-VL-4B, 400 câu `LM` (lớp 32) (n = 400, lặp vòng 118) | 0.840 | 0.774 | +0.067 [+0.029; +0.109] | 0.0005 | 0.0010 | ĐẠT |
| R2: 8B, lời dặn tiếng Anh E7 (lớp 24) (n = 610, lặp vòng 150) | 0.836 | 0.702 | +0.134 [+0.096; +0.175] | 0.0000 | 0.0000 | ĐẠT |
| R3: 8B, mẫu ngẫu nhiên E9 (130 câu, cặp câu–mẫu) (n = 490, lặp vòng 48) | 0.897 | 0.756 | +0.141 [+0.034; +0.236] | 0.0070 | 0.0070 | ĐẠT |

## R4 — chuyển ngay trước khi nghĩ, 25% lượt gọi Gemini, E7

| | Bộ dò | Hộp đen | Hiệu [KTC 95%] | p Holm | Kết luận |
|---|---|---|---|---|---|
| Token suy nghĩ còn dùng | 68.1% | 79.7% | -11.6% [-16.0%; -5.9%] | 0.0000 | ĐẠT |
| Độ chính xác (không kém quá 2 điểm) | 0.682 | 0.661 | +0.021 [-0.003; +0.043] | – | đạt |

Đối chứng E7: Qwen nghĩ hết 0.587; Gemini 0.852; nghĩ hết rồi chuyển 25% câu dài nhất 0.716 (token suy nghĩ 100%, cộng lượt gọi). Tỉ lệ lặp vòng E7 24.6%.

## Mô tả (không phải giả thuyết)

- E9 (130 câu, 490 mẫu): lặp ở mọi mẫu 4.6%, không mẫu nào 83.1%, lẫn lộn 12.3%. Câu lặp ở lần chạy tham lam (E4): 26.9%; trong số đó lặp ở ≥ 1 mẫu: 14.3%.
- 4B đoán *sai*: bộ dò 0.781 vs hộp đen 0.681. Tỉ lệ lặp vòng 4B (kiểm tra) 29.5%.
- E7 đoán *sai*: bộ dò 0.737 vs hộp đen 0.615.
- 4B, chuyển 25% trước khi nghĩ theo bộ dò: độ chính xác 0.603, token 75.7% (4B nghĩ hết 0.512).
- 4B, chuyển 25% trước khi nghĩ theo hộp đen: độ chính xác 0.590, token 78.9% (4B nghĩ hết 0.512).

| E7, mốc | còn chạy | lặp vòng: bộ dò | lặp vòng: hộp đen | ép trả lời đúng |
|---|---|---|---|---|
| 0 | 610 | 0.836 | 0.702 | 0.397 |
| 256 | 575 | 0.725 | 0.705 | 0.409 |
| 512 | 481 | 0.692 | 0.692 | 0.395 |
| 1024 | 373 | 0.704 | 0.667 | 0.375 |
| 2048 | 276 | 0.679 | 0.660 | 0.348 |

