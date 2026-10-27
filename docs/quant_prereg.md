# Bộ dò còn đúng khi đọc trạng thái từ mô hình lượng tử hóa 4-bit? — ĐĂNG KÝ TRƯỚC (26/10/2026)

Viết trước khi trích trạng thái 4-bit. Chấm **một lần** bằng `scripts/analyze_quant.py` → `results/thesis/tables/viega/quant.md`.
Sửa đổi ghi thành phụ lục có ngày.

## Động cơ
Bộ dò học trên trạng thái đọc bằng bản fp16 (transformers), trong khi lời giải được sinh bằng bản Q4 trên llama.cpp. Một tác tử
triển khai thật đọc trạng thái ngay trong runtime lượng tử hóa đang phục vụ. Câu hỏi: bộ dò **đóng băng** (học trên fp16, không học
lại) có còn dùng được trên trạng thái của bản 4-bit không?

## Dữ liệu
- Câu: đúng các câu của kiểm định `fresh_prereg.md` (930 câu MMMU-Pro mới, 196 câu VMMU Kiểm tra), nhãn và token từ
  `E11/thinking/SC1` (lấy mẫu, đã chấm). Gemini như `fresh.md`.
- Trạng thái mới: Qwen3-VL-8B-Thinking nạp bằng bitsandbytes NF4 (compute fp16, double quant tắt), **chỉ phần ngôn ngữ**
  được lượng tử hóa (tháp thị giác và `lm_head` giữ fp16, giống llama.cpp Q4_K_M + mmproj F16). Chỉ mốc 0 (đọc đề, trước khi nghĩ),
  cùng mã `extract_checkpoints.py` (`--ckpts 0`, `VMMU_QUANT=nf4`). Kaggle T4×2, mỗi GPU một tiến trình.
- Trạng thái fp16 so sánh: `states_ckpt` (E4/E3, mốc 0), như trong `fresh.md`.
- Bộ dò và hộp đen: học trên 1.251 câu tập học, trạng thái fp16, giống hệt `analyze_fresh.py`; **không học lại**.
  Hộp đen phía 4-bit dùng xác suất câu trả lời thẳng đọc từ bản 4-bit (như một tác tử 4-bit thật sự).

## Kiểm định (Holm cho 3, bootstrap 2.000 lần theo câu, một phía; MMMU-Pro mới)
- **L1 (không kém)**: AUROC đoán không hội tụ của bộ dò trên trạng thái 4-bit không kém trên trạng thái fp16 quá 0,03:
  cận dưới KTC 95% của (AUROC 4-bit − AUROC fp16) > −0,03 (bootstrap ghép cặp). p một phía cho H0: hiệu ≤ −0,03.
- **L2**: AUROC của bộ dò trên trạng thái 4-bit > hộp đen 4-bit.
- **L3**: `ViEGA-Kết hợp(6.000)` với điểm bộ dò 4-bit dùng ít token hơn `Hạn token` cùng lượt gọi, và độ chính xác không kém quá
  2 điểm (định nghĩa như `fresh_prereg.md`).

## Mô tả
Như trên cho VMMU; cosine giữa trạng thái 4-bit và fp16 theo lớp; độ trùng của nhóm 10% bị chuyển (fp16 so với 4-bit);
số câu trích lỗi.

## Nếu Kaggle không chạy hết
Thứ tự câu xáo trộn cố định (seed 0); phân tích dùng các câu có cả hai trạng thái và báo số câu. Nếu < 600 câu MMMU-Pro, vẫn chấm
nhưng ghi rõ kiểm định yếu.

## Hạn chế ghi sẵn
NF4 của bitsandbytes không giống hệt Q4_K_M của llama.cpp (cùng khoảng 4-bit, khác lược đồ). Đây là phép thử độ bền của bộ dò với
lượng tử hóa 4-bit, chưa phải đọc trạng thái trực tiếp trong llama.cpp.

## Ghi chú (26/10, sau khi chạy)
Cổng tự kiểm đạt; trích đủ 930 + 196 câu, 0 lỗi. Chấm một lần (`results/thesis/kaggle_out/analyze_quant_run1.log` →
`results/thesis/tables/viega/quant.md`): L1, L2, L3 đều ĐẠT.
Lưu ý: script theo dõi chạy nền cũ vẫn còn sống nên mã chấm chạy thêm một lần ngay sau đó, trên cùng dữ liệu. Mã chấm có seed cố
định nên kết quả trùng khớp từng chữ số; không có lựa chọn nào dựa trên lần chạy thứ hai.
