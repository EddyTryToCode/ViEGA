# Tác tử tự thích nghi khi sang đề thi mới (THĂM DÒ, ĐĂNG KÝ TRƯỚC, 11/10/2026)

Đóng băng bằng file này và `scripts/analyze_adaptive.py`, trước khi chạy.
Chấm một lần: `python scripts/analyze_adaptive.py` → `results/thesis/tables/viega/adaptive.md`.

**Tính chất:** thăm dò. Nhãn của 1.330 câu MMMU-Pro giữ lại đã được dùng một lần để chấm H1/H2 (09/10), nên đây
không phải kiểm định độc lập. Kết luận chính của luận văn (H1/H2) không phụ thuộc vào phần này.

## Câu hỏi
Bộ dò học trên VMMU chuyển sang MMMU-Pro kém (probe@end 0,639 so với 0,756). Nếu tác tử nhận được dần đáp án đúng của
đề mới (ví dụ sau mỗi kỳ chấm) và tự cập nhật, nó cần bao nhiêu câu có nhãn để bắt kịp, và chế độ bảo đảm sai số có giữ
được mục tiêu trong lúc thích nghi không?

## Thiết kế
- **Dữ liệu:** trạng thái nội tại đã trích của Qwen3-VL-8B-Thinking (không cần GPU). Nguồn: VMMU (E1 + E5, 760 câu),
  1.330 câu MMMU-Pro giữ lại (E4). Không dùng 400 câu pilot.
- **Đặc trưng:** probe@end (lớp 16) là chính; probe@pre (lớp 28) báo cáo thêm. Lớp cố định theo lần chấm đăng ký trước.
- **Chia:** R = 50 hoán vị ngẫu nhiên (seed 0…49) của 1.330 câu → 830 câu đầu là "dòng câu hỏi có phản hồi", 500 câu
  cuối là tập đánh giá cố định của hoán vị đó.
- **Số nhãn đề mới:** n ∈ {0, 25, 50, 100, 200, 400, 800} câu đầu của dòng.
- **Tác tử:**
  - *Đóng băng*: học chỉ trên VMMU (= n = 0).
  - *Thích nghi*: học lại trên VMMU + n câu MMMU-Pro đã có nhãn.
  - *Chỉ đề mới*: học trên n câu MMMU-Pro, bỏ VMMU (n ≥ 50).
  - *Tham chiếu*: `p_after` (không học; đóng băng từ 09/10).
  Hồi quy logistic L2 sau chuẩn hóa, C chọn một lần bằng CV 5 phần trên VMMU và giữ cố định.
- **Chế độ bảo đảm:** mục tiêu sai số 30 %, δ = 0,05 (`calibrate_guarantee`, SGR).
  - Đóng băng: ngưỡng hiệu chỉnh trên điểm rủi ro ngoài-phần (5-fold) của VMMU.
  - Thích nghi / `p_after`: ngưỡng hiệu chỉnh trên n câu MMMU-Pro đã có nhãn (điểm rủi ro ngoài-phần 5-fold cho bộ dò).
  - Đo trên 500 câu đánh giá: sai số thực tế của các câu được giữ, tỷ lệ giữ.

## Tiêu chí (đặt trước)
| | Đạt nếu |
|---|---|
| **A1** thích nghi có ích | n = 200: AUROC(thích nghi) − AUROC(đóng băng), trung bình 50 hoán vị ≥ +0,05 và phân vị 2,5 % > 0 |
| **A2** bắt kịp | n nhỏ nhất mà AUROC trung bình của bộ dò thích nghi ≥ `p_after` là ≤ 400 |
| **A3** bảo đảm khi lệch miền | ngưỡng đóng băng (VMMU) vượt mục tiêu 30 % ở > 50 % hoán vị; ngưỡng thích nghi với n ≥ 200 vượt mục tiêu ở ≤ 10 % hoán vị |

Mô tả thêm: đường cong AUROC theo n (trung bình, phân vị 2,5–97,5 %); VMMU + đề mới so với chỉ đề mới;
tỷ lệ giữ của bộ dò so với `p_after` ở cùng n.
