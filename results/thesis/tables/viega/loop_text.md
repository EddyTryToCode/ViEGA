# Nhãn lặp vòng có phải lặp thật? — phân tích khám phá (không đăng ký trước)

Lặp vòng = chạm ngân sách (≥ 11.900 token). So sánh văn bản suy nghĩ của ba nhóm. Dòng lặp = dòng (≥ 20 ký tự) trùng nguyên văn một dòng trước đó; đuôi = 25% cuối lời giải; nén = kích thước zlib / kích thước gốc của đuôi (càng thấp càng lặp); tự nghi ngờ = số lần "wait / hmm / let me re-check / alternatively…" trên 1.000 ký tự.

| Run | Nhóm | n | Dòng lặp (trung vị) | Dòng lặp ở đuôi (trung vị) | ≥ 30% dòng đuôi lặp | Nén đuôi | Tự nghi ngờ / 1k ký tự | Đúng |
|---|---|---|---|---|---|---|---|---|
| MMMU-Pro, tham lam | Lặp vòng (≥ 11.900) | 432 | 61.0% | 97.6% | 78% | 0.076 | 3.30 | 0.315 |
| MMMU-Pro, tham lam | Dài, kết thúc được (6.000–11.899) | 92 | 7.8% | 10.8% | 20% | 0.295 | 2.79 | 0.587 |
| MMMU-Pro, tham lam | Bình thường (< 6.000) | 1206 | 0.0% | 0.0% | 4% | 0.474 | 2.13 | 0.642 |
| VMMU Kiểm tra, tham lam | Lặp vòng (≥ 11.900) | 50 | 48.8% | 88.7% | 66% | 0.087 | 2.95 | 0.260 |
| VMMU Kiểm tra, tham lam | Dài, kết thúc được (6.000–11.899) | 14 | 5.5% | 10.0% | 14% | 0.262 | 2.99 | 0.714 |
| VMMU Kiểm tra, tham lam | Bình thường (< 6.000) | 136 | 0.0% | 0.0% | 2% | 0.471 | 2.10 | 0.831 |
| Câu mới, lấy mẫu | Lặp vòng (≥ 11.900) | 150 | 6.9% | 10.6% | 19% | 0.255 | 2.50 | 0.313 |
| Câu mới, lấy mẫu | Dài, kết thúc được (6.000–11.899) | 123 | 4.3% | 5.3% | 5% | 0.279 | 2.94 | 0.569 |
| Câu mới, lấy mẫu | Bình thường (< 6.000) | 853 | 0.0% | 0.0% | 1% | 0.467 | 2.33 | 0.642 |
