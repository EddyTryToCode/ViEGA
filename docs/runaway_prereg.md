# Lời giải "chạy mất kiểm soát" đoán được trước khi nghĩ: lặp lại trên mô hình, lời dặn và lần lấy mẫu mới — ĐĂNG KÝ TRƯỚC (23/10/2026)

Viết trước khi trích trạng thái E7 (`scripts/make_kaggle_runaway_notebook.py`) và trước khi tính bất kỳ con số nào dưới đây.
Chấm **một lần** bằng `scripts/analyze_runaway.py` → `results/thesis/tables/viega/runaway.md`. Sửa đổi ghi thành phụ lục có ngày.

## Bối cảnh (đã thấy)
- `docs/early_stop_prereg.md` (chấm 23/10): S1–S3 đều không đạt. Trạng thái giữa lời giải không hơn hộp đen; ép trả lời ở
  0–2.048 token đúng ~35% và không tăng; câu lặp vòng chưa có đáp án ở 2.048 token.
- Cũng trong bảng đó (mô tả, không phải giả thuyết): **tại mốc 0** (trước khi nghĩ) bộ dò đoán *lặp vòng* tốt hơn hộp đen rõ
  (MMMU-Pro giữ riêng 0,816 vs 0,733; VMMU Kiểm tra 0,894 vs 0,808). Thăm dò chéo 5 phần trên 2.772 câu: 0,840 vs 0,636.
- Thăm dò (23/10) đã loại hướng "trả lời thẳng không nghĩ": bộ dò không hơn độ tự tin của câu trả lời thẳng (0,659 vs 0,678).
- Các con số trên đều trên dữ liệu đã dùng. Kiểm định dưới đây dùng **kết quả chưa ai phân tích theo nhãn lặp vòng**.

## Nhãn và công thức (giữ nguyên từ trước, không chỉnh)
- *Lặp vòng*: completion_tokens ≥ 11.900 (ngân sách 12.000). *Sai*: đáp án cuối sai.
- Bộ dò: StandardScaler + LogisticRegression(C = 0,001); lớp chọn bằng kiểm định chéo 5 phần (AUROC) chỉ trên tập học.
- Hộp đen tại mốc 0: môn (one-hot) + log số token đề + xác suất lớn nhất của câu trả lời thẳng (ép trả lời khi chưa nghĩ).
  Với 8B: như `fit_bb(c=0)` trong `scripts/analyze_early_stop.py`; với 4B: `p_direct` trong `lp_4b.json`.
- Bootstrap 2.000 lần, một phía; Holm cho 4 giả thuyết.

## Giả thuyết
- **R1 (mô hình khác: Qwen3-VL-4B-Thinking, E8)**: bộ dò trên trạng thái `pre` của 4B (đã trích 10–12/10), học trên 400 câu
  pilot, kiểm tra trên 400 câu `LM`: AUROC đoán lặp vòng của bộ dò > hộp đen.
- **R2 (lời dặn tiếng Anh, lời giải mới, E7: 210 câu VMMU + 400 câu MMMU-Pro giữ riêng)**: bộ dò 8B mốc 0 học trên tập học của
  `early_stop` (1.251 câu, lời dặn tiếng Việt), áp **nguyên** lên trạng thái mốc 0 dưới lời dặn tiếng Anh: AUROC đoán lặp vòng
  > hộp đen (học cùng tập học).
- **R3 (lấy mẫu ngẫu nhiên, E9: 130 câu MMMU-Pro giữ riêng × 3–4 mẫu, nhiệt độ 0,6)**: điểm bộ dò mốc 0 (cùng bộ dò R2) đoán
  lặp vòng của từng mẫu tốt hơn hộp đen; AUROC gộp theo cặp (câu, mẫu), bootstrap theo câu.
- **R4 (giá trị, trên E7)**: ngân sách 25% lượt gọi Gemini, chuyển ngay tại mốc 0 các câu rủi ro *sai* cao nhất (chính sách
  `route_policy(c = 0)` như `early_stop`). Đạt nếu bộ dò dùng **ít token suy nghĩ hơn** hộp đen (một phía, p Holm < 0,05)
  **và** độ chính xác không kém quá 2 điểm (cận dưới KTC 95% của hiệu > −0,02).

## Báo cáo thêm (không phải giả thuyết)
Tỉ lệ lặp vòng nhất quán giữa các mẫu (E9: câu lặp ở mọi mẫu / không mẫu nào); R4 trên 4B; AUROC đoán *sai*; bảng theo mốc của E7
(trạng thái giữa lời giải được trích kèm, chỉ mô tả).

## Cổng an toàn (E7, Kaggle)
`--selftest 6` như `early_stop` (cosine ≥ 0,995, chênh xác suất ≤ 0,03). Lời dặn tiếng Anh dựng bằng `prompts.EN_PROMPTS`;
số token đề phải khớp `prompt_tokens` của llama.cpp như các lần trước.

## Hạn chế ghi sẵn
E7/E9 dùng cùng câu hỏi với dữ liệu đã có (khác lời dặn / khác lần lấy mẫu), không phải câu hỏi mới. R1 cùng họ Qwen.
Câu hỏi của E7 (400 MMMU-Pro) và E9 nằm trong tập kiểm tra của `early_stop` nhưng không trong tập học; nhãn lặp vòng của E7, E8, E9
chưa được phân tích với bộ dò.

## Ghi chú (23/10, trước khi có trạng thái E7)
`scripts/analyze_runaway.py` đã chạy thử với **mọi nhãn bị xáo trộn** và 80 trạng thái giả cho E7 (`RUNAWAY_DRYRUN`): mọi AUROC
≈ 0,5 như kỳ vọng, code chạy hết. Script đóng băng từ đây; lần chấm thật chạy một lần sau khi notebook `vmmu-runaway` xong.
