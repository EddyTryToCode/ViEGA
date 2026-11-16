# Phần A của kế hoạch 30/10: độ khó chung và nhiều lớp (CPU, trạng thái đã lưu)

Kế hoạch: docs/plan_30_10.md (khóa 29/10/2026 17:35). A1 là giả thuyết; A2, A3 là mô tả.

## A1. Bộ dò biết về chính mô hình, hay chỉ biết độ khó chung? (giả thuyết, đăng ký trong kế hoạch)

Câu có trạng thái của cả 8B và 4B: 800 (học 400 câu phần thử, chấm 400 câu giữ riêng).

| Nhãn | Bộ dò trên trạng thái của mô hình đó | Bộ dò trên trạng thái mô hình kia | Hiệu [KTC 95%] | p một phía |
|---|---|---|---|---|
| 8B sai (172/400 sai) | 0,742 (lớp 36) | 0,736 (lớp 36) | +0.006 [-0.023; +0.036] | 0.3410 |
| 4B sai (195/400 sai) | 0,771 (lớp 28) | 0,773 (lớp 28) | -0.002 [-0.023; +0.019] | 0.5955 |

**A1: KHÔNG ĐẠT** (cần cả hai hiệu có cận dưới KTC 95% > 0).

Bối cảnh: trên 400 câu chấm, 8B sai 172, 4B sai 195, cả hai sai 143; dùng 'mô hình kia sai' làm điểm rủi ro: AUROC 0,802 (cho 8B) và 0,796 (cho 4B).

## A2. AUROC trong cùng mức độ khó chung (mô tả)

1330 câu MMMU-Pro giữ riêng. 'Độ khó chung' ước bằng việc mô hình khác làm đúng hay sai (thông tin không có lúc chạy thật).

| Nhóm | Số câu | 8B sai | Dò-trước | Dò-sau |
|---|---|---|---|---|
| Tất cả | 1330 | 588 | 0,703 [0,673; 0,730] | 0,756 [0,730; 0,781] |
| Gemini đúng | 1088 | 397 | 0,703 [0,672; 0,732] | 0,780 [0,753; 0,807] |
| Gemini sai | 242 | 191 | 0,536 [0,445; 0,620] | 0,487 [0,397; 0,584] |
| Trung bình có trọng số trong nhóm (Gemini) | 1330 | | 0,672 | 0,727 |
| Gemini đúng, 4B đúng | 196 | 25 | 0,691 | 0,783 |
| Gemini đúng, 4B sai | 127 | 85 | 0,568 | 0,600 |
| Gemini sai, 4B sai | 68 | 58 | 0,545 | 0,517 |
| Trung bình có trọng số trong nhóm (Gemini × 4B, nhóm ≥ 20 câu) | 391 | | 0,625 | 0,678 |

Để so: dùng 'Gemini sai' làm điểm rủi ro cho 8B: AUROC 0,628.

## A3. Ghép nhiều lớp ở vị trí trước khi nghĩ (mô tả)

Học 1160 câu (MMMU-Pro phần thử + VMMU H + X), chấm 1330 câu MMMU-Pro giữ riêng. Quy tắc chọn: chỉ dùng nếu kiểm định chéo trên tập học hơn bộ dò một lớp ≥ 0,02.

| Bộ dò | Kiểm định chéo (tập học) | AUROC giữ riêng [KTC 95%] |
|---|---|---|
| Một lớp (lớp 28, C = 0.001) | 0,664 | 0,703 [0,674; 0,730] |
| Trung bình 8 bộ dò một lớp | 0,675 | 0,700 [0,670; 0,726] |
| Nối 3 lớp tốt nhất trên tập học (28, 32, 20) | 0,666 | 0,706 [0,678; 0,734] |

Mức hơn tốt nhất trên kiểm định chéo tập học: +0.012 ⇒ giữ bộ dò một lớp (theo quy tắc viết trước).

