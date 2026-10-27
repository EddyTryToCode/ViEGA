# Bộ dò trước khi nghĩ có bổ sung cho hạn token không? Kiểm định trên câu hỏi mới, giải mã khuyến cáo — ĐĂNG KÝ TRƯỚC (25/10/2026)

Viết trước khi sinh lời giải E11. Chấm **một lần** bằng `scripts/analyze_fresh.py` → `results/thesis/tables/viega/fresh.md`.
Sửa đổi ghi thành phụ lục có ngày.

## Bối cảnh (đã thấy, khám phá — không phải bằng chứng)
`sampling.md` (E10): chuyển 25% trước khi nghĩ theo bộ dò không tiết kiệm token rõ hơn hộp đen khi lấy mẫu. Sau đó, phân tích
khám phá (24/10, `scratchpad/timeout_baseline.py`, trên E4 giữ riêng, E7, E10) so với cách đơn giản "nghĩ tối đa X token, chưa xong
thì chuyển Gemini" (*hạn token*):
- hạn token mạnh hơn chuyển bằng bộ dò đơn thuần (E4: hạn 4.000 → 0,687 / 48,2% token / 34% lượt gọi; bộ dò 25% → 0,646 / 71,5%);
- **kết hợp** (bộ dò chuyển 10% câu có điểm lặp vòng cao nhất ngay trước khi nghĩ, các câu còn lại dùng hạn token) giữ độ chính
  xác và bớt ~8–15 điểm token (E4, hạn 6.000: 0,681 / 49,6% so với 0,680 / 61,9%; E10: 0,683 / 57,6% so với 0,688 / 72,8%).
Các dữ liệu trên đã dùng để nghĩ ra giả thuyết, nên **không** dùng để kiểm định. Kiểm định dưới đây chỉ dùng E11.

## Dữ liệu (E11, chưa sinh)
- Qwen3-VL-8B-Thinking Q4_K_M, llama.cpp b11053, Kaggle T4×2; lấy mẫu nhiệt độ 0,6, top_p 0,95, seed 3408 (= E9/E10 SC1);
  ngân sách 12.000 token; lời dặn tiếng Việt như E4/E3. Run `E11/thinking/SC1`.
- **Chính**: 960 câu MMMU-Pro giữ riêng (1.330) chưa có trong E9, E10. **Phụ**: 200 câu VMMU Kiểm tra (tập `T`; câu đã có lời giải
  tham lam E3, lời giải lấy mẫu là mới).
- Thứ tự chạy xáo trộn cố định (seed 2026) để phần chạy được (nếu Kaggle hết giờ) là mẫu ngẫu nhiên; phân tích dùng mọi câu đã có
  và báo số câu.
- Trạng thái mốc 0 = trạng thái E4/E3 mốc 0 (cùng đề, cùng lời dặn, đã trích trong `states_ckpt`). Gemini: `E4/gemini_flash/C0`
  (MMMU-Pro), `results/frontier/gemini-3.8-flash` (VMMU). Không gọi Gemini mới.
- Bộ dò và hộp đen học trên 1.251 câu tập học của `early_stop` (nhãn tham lam), giống R2/Q1; không học lại.

## Định nghĩa
- *Lặp vòng*: completion_tokens ≥ 11.900. Token "đã dùng" = tổng completion_tokens đã sinh (câu chuyển trước khi nghĩ: 0; câu bị
  hạn X cắt: X), chia cho tổng token khi nghĩ hết.
- **Kết hợp(X)**: k = round(0,10·n) câu có điểm bộ dò lặp vòng (mốc 0) cao nhất → Gemini, 0 token. Các câu còn lại nghĩ; câu nào
  chưa xong ở X token → dừng, dùng đáp án Gemini (tính X token).
- **Hạn token cùng lượt gọi**: m = số lượt gọi Gemini của Kết hợp(X) trên cùng dữ liệu; X' = giá trị token lớn thứ m+1; câu có
  token > X' → Gemini (tính X'). Ngưỡng X' chọn trên chính dữ liệu kiểm tra (có lợi cho phía so sánh), tính lại trong mỗi lần bootstrap.
- X = 6.000 cho kiểm định; 4.000 và 8.000 chỉ mô tả.

## Kiểm định (Holm cho 3, bootstrap 2.000 lần theo câu, một phía)
- **F1 (giá trị, MMMU-Pro chính)**: Kết hợp(6.000) dùng **ít token hơn** Hạn token cùng lượt gọi (p Holm < 0,05) **và** độ chính
  xác không kém quá 2 điểm (cận dưới KTC 95% của hiệu > −0,02). Cả hai điều kiện mới đạt.
- **F2 (MMMU-Pro chính)**: AUROC đoán lặp vòng (dưới lấy mẫu) của bộ dò mốc 0 > hộp đen mốc 0.
- **F3 (VMMU Kiểm tra)**: như F2 trên 200 câu VMMU. Ghi sẵn: chỉ ~20 câu lặp, kiểm định yếu.

## Mô tả (không phải giả thuyết)
F1 trên VMMU; Kết hợp(4.000), Kết hợp(8.000); Hạn token cùng X (không khớp lượt gọi); thay điểm lặp vòng bằng điểm *sai*;
chuyển 25% trước khi nghĩ (như Q2); tỉ lệ lặp vòng, độ chính xác lấy mẫu so với tham lam; gộp E10 + E11 (MMMU-Pro).

## Hạn chế ghi sẵn
Câu VMMU không mới (chỉ lần lấy mẫu mới). Một họ mô hình (Qwen). Hạn token chuyển sang Gemini: lợi ích phụ thuộc Gemini đúng hơn
Qwen trên câu dài. Ngưỡng 10% và X = 6.000 chọn từ phân tích khám phá ở trên.

## Ghi chú (25/10, trước khi có dữ liệu E11)
Lần đẩy đầu dùng nhầm `vmmu-runaway-bundle` (chỉ chứa câu của E7) → cả 3 notebook dừng sau ~5 phút, 0 bản ghi; không có dữ liệu nào
được sinh. Đã dựng `vmmu-fresh-bundle` chứa đúng 1.160 câu (kiểm tra nạp được cả 1.160 từ chính bundle) và đẩy lại. Thiết kế,
giả thuyết, script chấm không đổi.

## Ghi chú (26/10, sau khi chạy)
Notebook a hết giờ ở 450/480 câu; b đủ 480; vn 196/200. Dữ liệu: 930 câu MMMU-Pro mới, 196 câu VMMU. Chấm một lần
(`results/thesis/kaggle_out/analyze_fresh_run1.log` → `results/thesis/tables/viega/fresh.md`): F1, F2, F3 đều ĐẠT.
