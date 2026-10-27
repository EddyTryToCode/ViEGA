# Tác tử ViEGA chạy thật — ĐĂNG KÝ TRƯỚC (26/10/2026)

Viết trước khi chạy tác tử thật trên Kaggle. Chấm **một lần** bằng `scripts/analyze_agent_live.py` →
`results/thesis/tables/viega/agent_live.md`. Sửa đổi ghi thành phụ lục có ngày.

## Động cơ
Tác tử trước đây (`ViEGA-Kết hợp`) có hai hằng số đặt tay (chuyển 10% câu, hạn 6.000 token), và mọi kết quả đều là **phát lại**
trên lời giải đã ghi. Bản cuối của tác tử (`src/thesis/agent.py`) là một tác tử dựa trên độ hữu ích:
1. **tự đánh giá trước khi nghĩ**: hai bộ dò trên trạng thái ẩn của token cuối của đề cho r_loop (rủi ro không hội tụ) và r_wrong (rủi ro sai);
2. **lập kế hoạch từ bộ nhớ**: lấy 200 lời giải đã chấm có (r_loop, r_wrong) gần nhất trong bộ nhớ (1.496 lời giải lấy mẫu của
   E9, E10, E11; câu đang giải bị loại khỏi bộ nhớ), ước lượng độ hữu ích kỳ vọng V·P(đúng) − token − R·[gọi ngoài] của từng hành
   động "hỏi Gemini ngay" hoặc "nghĩ tối đa b token", b ∈ {1.000, …, 12.000}, rồi chọn hành động tốt nhất; kèm dự báo của chính
   tác tử về độ chính xác, token và khả năng gọi ngoài;
3. **hành động và theo dõi**: Qwen nghĩ (luồng), máy chủ dừng đúng ở b token; chưa xong → gọi công cụ Gemini;
4. **tự kiểm sau khi trả lời**: P(đúng | số token đã dùng, r_loop, r_wrong); giữ đáp án nếu V·P(đúng) ≥ V·P(Gemini đúng) − R.

Giá V = 4.000, R = 8.000 (đơn vị: token suy nghĩ) được chọn **chỉ trên bộ nhớ** bằng luật viết trong `agent.calibrate`
(bỏ-một-ra; lượt gọi trong ±2 điểm quanh 25%; độ chính xác không thấp hơn hạn token cùng lượt gọi; ít token nhất) —
`results/thesis/tables/viega/agent_calibration.md`. Với giá này R > V nên bước tự kiểm không bao giờ chuyển câu (ghi sẵn).
**Hiệu chỉnh cảm biến**: bộ nhớ được xây từ điểm của trạng thái fp16, còn lúc chạy thật trạng thái đọc từ bản NF4. Điểm NF4 giữ thứ hạng (tương quan logit 0,97 / 0,95) nhưng lệch đều xuống (logit −0,35 / −0,93), nên một tác tử dựa vào mức điểm tuyệt đối sẽ đánh giá câu dễ hơn thực tế (chạy thử trên dữ liệu giả: dự báo độ chính xác MMMU-Pro 0,785 so với thực tế 0,691). Tác tử chuẩn hóa điểm NF4 về thang fp16 bằng trung bình và độ lệch chuẩn của logit trên 1.126 câu E11 có cả hai trạng thái (chỉ dùng trạng thái, không dùng nhãn; các câu của lần chạy này nằm trong 1.126 câu đó). Điểm thô cũng được ghi lại.

Tác tử được đóng băng tại `results/thesis/viega/agent/` (bộ dò, bộ nhớ, giá, hiệu chỉnh cảm biến) trước khi chạy.

## Đã thấy trước (khám phá, không phải bằng chứng)
Phát lại trên E11 với bộ nhớ không chứa tập đang thử (`scratchpad`, 26/10): ở khoảng 25% lượt gọi, tác tử dùng ít hơn hạn token
cùng lượt gọi khoảng 17 điểm token trên MMMU-Pro và 25 điểm trên VMMU, độ chính xác chênh trong khoảng ±0,006 (MMMU-Pro) và
cao hơn 0,01–0,03 (VMMU). Đây là lý do của kiểm định dưới đây, nên không được dùng làm bằng chứng.

## Dữ liệu (chưa sinh)
- Kaggle T4×2. GPU 1: tiến trình cảm nhận (Qwen3-VL-8B-Thinking NF4, như `quant_prereg.md`) đọc đề theo thứ tự hàng đợi và ghi
  điểm tự đánh giá; khi đã đọc hết hàng đợi, GPU 1 chuyển thành máy chủ llama.cpp thứ hai. GPU 0: llama.cpp b11053,
  Qwen3-VL-8B-Thinking Q4_K_M, 2 slot. Lấy mẫu nhiệt độ 0,6, top_p 0,95, top_k 40, **seed 3410** (E11 dùng 3408), ngân sách
  12.000 token.
- Hàng đợi cố định (seed 2027): 196 câu VMMU Kiểm tra của kiểm định cuối, rồi 204 câu MMMU-Pro rút từ 930 câu của nó.
  Câu hỏi đã dùng ở kiểm định cuối; lời giải là **mới** (seed khác) và tác tử thật sự hành động (dừng ở b, gọi Gemini).
  Lý do không dùng câu VMMU chưa chạy: 1.497 câu còn lại bị lệch (chỉ 5 câu từng cạn ngân sách, đúng 80%) vì các câu khó đã
  nằm trong tập Cạn ngân sách và Câu sai.
- Công cụ Gemini: câu trả lời Gemini 3.8 Flash đã lưu cho đúng câu đó (`E4/gemini_flash/C0`, `results/frontier`), độ trễ lấy
  từ bản ghi. Không gửi khóa API lên máy thuê.
- Hạn phiên 3,6 giờ; tác tử ngừng nhận câu mới 15 phút trước hạn. Phân tích dùng mọi câu đã xong và báo số câu.
- Đáp án Qwen chấm bằng `src/evaluation/scorer.py` như mọi run. Nếu Qwen xong mà không trích được đáp án, tác tử gọi Gemini
  (trên E11 chưa xảy ra lần nào).

## Đối chứng
- **Hạn token cùng lượt gọi**: trên lời giải E11 (seed 3408) của cùng các câu đã xong; m = số lượt gọi của tác tử chạy thật;
  X' = giá trị token lớn thứ m+1; câu có token > X' → Gemini (tính X'). X' chọn trên chính dữ liệu kiểm tra (có lợi cho đối chứng),
  tính lại trong mỗi lần bootstrap. Hạn token không có bước nào phụ thuộc lúc chạy ngoài việc đếm token, nên phát lại nó trên một
  lời giải lấy mẫu khác của cùng câu là ước lượng không chệch.
- **Tác tử phát lại**: cùng tác tử, cùng điểm tự đánh giá đọc lúc chạy thật, trên lời giải E11 của cùng câu.

## Kiểm định (Holm cho 3; bootstrap 2.000 lần theo câu; gộp hai bộ đề)
- **G1**: token suy nghĩ trung bình mỗi câu của tác tử chạy thật **thấp hơn** Hạn token cùng lượt gọi (một phía, p Holm < 0,05)
  **và** độ chính xác không kém quá 5 điểm (cận dưới KTC 95% của hiệu > −0,05). Biên 5 điểm (không phải 2 như `fresh_prereg`) vì
  hai bên dùng hai lời giải độc lập: sai số chuẩn của hiệu độ chính xác giữa hai lần lấy mẫu của cùng tác tử là ≈ 0,019 ở 400
  câu (ước lượng từ 4 lời giải của E9, 26/10).
- **G2 (chạy thật khớp phát lại, token)**: tỉ số token trung bình chạy thật / phát lại nằm trong [0,85; 1,15] (TOST: KTC 90% nằm
  trong khoảng; p = max hai phía).
- **G3 (chạy thật khớp phát lại, độ chính xác)**: hiệu độ chính xác chạy thật − phát lại nằm trong ±0,05 (TOST như trên).

## Mô tả
Theo từng bộ đề: độ chính xác, token/câu, lượt gọi của tác tử chạy thật, tác tử phát lại, Hạn token cùng lượt gọi,
`ViEGA-Kết hợp(6.000)` (phát lại E11), nghĩ hết, Gemini mọi câu. Phân bố ngân sách tác tử chọn; tự chẩn đoán; số lần tự kiểm
chuyển câu. Dự báo của tác tử (độ chính xác, token, lượt gọi) so với thực tế. Thời gian thật mỗi câu (đọc đề, nghĩ, Gemini) và
số câu xử lý mỗi giờ trên 2 T4, so với E11 (nghĩ hết). Điểm tự đánh giá chạy thật so với bản 4-bit đã đọc ngày 26/10
(tương quan, sai khác lớn nhất). Số câu lỗi.

## Hạn chế ghi sẵn
Câu hỏi không mới (lời giải mới). Trạng thái được đọc bằng bản NF4 riêng trên GPU 1 chứ không từ chính lần prefill của
llama.cpp. Gemini là câu trả lời đã lưu. Độ chính xác so với đối chứng có biên rộng vì lời giải độc lập.

## Ghi chú sau khi chạy (26/10, viết sau khi chấm — không sửa phần trên)
Kernel `hongminhquyn/vmmu-agent-live` hoàn tất 15:22 (175,5 phút); 400/400 câu, 0 lỗi, cảm biến kết thúc bình thường, GPU 1
chuyển sang máy chủ thứ hai sau khi đọc xong hàng đợi. Chấm một lần bằng `scripts/analyze_agent_live.py`
(→ `results/thesis/tables/viega/agent_live.md`; chạy lại lần hai chỉ để lưu nhật ký, kết quả giống hệt vì bootstrap có hạt giống).
G1 ĐẠT (1.452 so với 2.674 token/câu, hiệu −1.222 [−1.619; −826]; độ chính xác 0,752 = 0,752, KTC hiệu [−0,028; +0,030]).
G2 ĐẠT (tỉ số 0,932, KTC 90% [0,860; 1,014]). G3 ĐẠT (+0,002, KTC 90% [−0,020; +0,025]). Không có sai lệch nào so với kế hoạch.
Ghi nhận không đăng ký trước: tác tử dự báo thấp độ chính xác của chính mình (0,708 so với 0,752), chủ yếu ở VMMU — khớp
với phát lại.
