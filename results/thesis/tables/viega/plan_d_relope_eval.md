# Phần D: ba phép đánh giá theo ReLope (kế hoạch 30/10)

Tập chấm: VMMU chưa dùng (bản chính) 1455 câu, tỉ lệ Qwen sai 0.185; VMMU T 200 câu; MMMU-Pro giữ riêng 1330 câu.

## D1. Học trên đề tiếng Anh, chấm đề tiếng Việt

| Bộ dò | Học trên | Lớp, C (chọn trên tập học) | VMMU chưa dùng [KTC 95%] | VMMU T [KTC 95%] |
|---|---|---|---|---|
| Dò-trước | MMMU-Pro 400 | lớp 36, C = 0.0001 (CV 0,710) | 0,729 [0,696; 0,762] | 0,720 [0,638; 0,795] |
| Dò-trước | VMMU 400 (H + X) | lớp 16, C = 0.01 (CV 0,685) | 0,632 [0,593; 0,667] | 0,648 [0,572; 0,723] |
| Dò-trước | trộn 1.160 (bộ dò hiện tại) | lớp 28, C = 0.001 | 0,742 [0,707; 0,773] | 0,742 [0,664; 0,816] |
| Dò-sau | MMMU-Pro 400 | lớp 20, C = 0.001 (CV 0,786) | — | 0,723 [0,644; 0,789] |
| Dò-sau | VMMU 400 (H + X) | lớp 12, C = 0.001 (CV 0,723) | — | 0,832 [0,766; 0,891] |
| Dò-sau | trộn 1.160 (bộ dò hiện tại) | lớp 16, C = 0.001 | — | 0,824 [0,757; 0,884] |

Giả thuyết D1 (bộ dò chỉ học MMMU-Pro: cận dưới AUROC > 0,5 cho Dò-trước trên VMMU chưa dùng = 0,696 và Dò-sau trên VMMU T = 0,644) ⇒ **ĐẠT**.

## D2. Chuyển k% câu rủi ro nhất sang Gemini: độ chính xác kết hợp / phần chi phí Gemini tiết kiệm

Tiết kiệm = 1 − (chi phí Gemini của các câu được chuyển) / (chi phí Gemini nếu gọi cho mọi câu), theo chi phí thật từng câu.

### MMMU-Pro giữ riêng

Qwen một mình 0.558; Gemini một mình 0.818; 1330 câu.

| Điểm rủi ro | k = 20%: đúng / tiết kiệm | k = 40% | k = 60% |
|---|---|---|---|
| Dò-trước | 0,629 / 77% | 0,689 / 53% | 0,747 / 31% |
| Dò-sau | 0,638 / 72% | 0,720 / 47% | 0,774 / 29% |
| Ngẫu nhiên (trung bình 200 lần) | 0,609 / 80% | 0,662 / 60% | 0,714 / 40% |
| Lý tưởng (biết trước) | 0,758 / 80% | 0,856 / 55% | 0,856 / 36% |

### VMMU chưa dùng (chỉ Dò-trước: chưa có trạng thái sau khi nghĩ)

Qwen một mình 0.815; Gemini một mình 0.953; 1455 câu.

| Điểm rủi ro | k = 20%: đúng / tiết kiệm | k = 40% | k = 60% |
|---|---|---|---|
| Dò-trước | 0,869 / 78% | 0,912 / 58% | 0,934 / 38% |
| Ngẫu nhiên (trung bình 200 lần) | 0,843 / 80% | 0,870 / 60% | 0,898 / 40% |
| Lý tưởng (biết trước) | 0,975 / 80% | 0,975 / 60% | 0,975 / 43% |

## D3. Độ khớp xác suất (ECE 15 khoảng đều; Brier). Thấp hơn là tốt hơn.

Điểm hằng = tỉ lệ sai trên tập học của bộ dò (0,500).

| Tập | Điểm | Tỉ lệ sai thật | Rủi ro trung bình | ECE | Brier |
|---|---|---|---|---|---|
| MMMU-Pro giữ riêng | Dò-trước | 0,442 | 0,451 | 0,040 | 0,218 |
| MMMU-Pro giữ riêng | Dò-sau | 0,442 | 0,439 | 0,046 | 0,200 |
| MMMU-Pro giữ riêng | Điểm hằng | 0,442 | 0,500 | 0,058 | 0,250 |
| VMMU T | Dò-trước | 0,320 | 0,434 | 0,130 | 0,198 |
| VMMU T | Dò-sau | 0,320 | 0,381 | 0,113 | 0,159 |
| VMMU T | Điểm hằng | 0,320 | 0,500 | 0,180 | 0,250 |
| VMMU chưa dùng | Dò-trước | 0,185 | 0,391 | 0,206 | 0,179 |
| VMMU chưa dùng | Điểm hằng | 0,185 | 0,500 | 0,315 | 0,250 |

