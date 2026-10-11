# Lặp lại trên model thứ hai: Qwen3-VL-4B-Thinking (ĐĂNG KÝ TRƯỚC, 10/10/2026)

Đóng băng bằng commit chứa file này và `scripts/analyze_second_model.py`, **trước khi** chạy bất kỳ phần nào.
Chấm một lần: `python scripts/analyze_second_model.py` → `results/thesis/tables/viega/second_model.md`.

## Câu hỏi
Kết quả H1/H2 của đêm 09/10 (Qwen3-VL-8B-Thinking) có lặp lại ở một model khác không, hay chỉ đúng với một model?

## Thiết kế
- **Model:** Qwen3-VL-4B-Thinking, Q4_K_M + mmproj F16 (repo `Qwen/Qwen3-VL-4B-Thinking-GGUF`), llama.cpp b11053, Kaggle T4×2.
  - Cùng prompt (lời dặn VMMU như run 8B) và cùng tham số (`thinking4b` trong `configs/thesis_models.yaml`, giống `thinking`).
  - Trạng thái ẩn đọc lại bằng HF fp16 (T4 không có bf16) bằng `scripts/extract_states.py`.
- **Câu hỏi dùng:** tập `M4` gồm 800 câu MMMU-Pro:
  - **học:** 400 câu pilot;
  - **kiểm tra:** 400 câu `LM` (mẫu ngẫu nhiên trong 1.330 câu giữ lại).
  - Nhãn = câu trả lời của **4B** sai. Run: `E8/thinking4b/C0`.
- **Bộ dò:** cùng công thức. Logistic L2, lớp ∈ {6,…,36} và C ∈ {1e-4…1} chọn bằng 5-fold CV chỉ trên 400 câu pilot.
  Không có VMMU cho 4B, nên đây là cách học "chỉ pilot".
- **Đối chứng:** `p_after`, `p_direct` của chính 4B (`logprob_signal.py`, cùng khung prefill); độ dài suy nghĩ;
  baseline bề mặt (log độ dài prompt + môn, học trên pilot); DeepConf (trung bình, đuôi, 10 % nhóm thấp nhất, nhóm thấp nhất).

## Giả thuyết (Holm trên H1b, H2b; p bootstrap một phía, 2.000 lần)
| | Đạt nếu |
|---|---|
| **H1b** | AUROC(probe@end) − AUROC(p_after của 4B) > 0, có ý nghĩa sau Holm |
| **H2b** | AUROC(probe@pre) ≥ 0,62 **và** hơn cả `p_direct` lẫn baseline bề mặt, có ý nghĩa sau Holm (lấy p lớn hơn) |

**Mô tả:** bảng mọi tín hiệu; đường cong biết sớm; so độ chính xác 4B với 8B trên cùng 400 câu.

**Công suất:** n = 400 câu kiểm tra (CI AUROC khoảng ±0,05). Nếu hiệu thật bằng mức ở 8B (+0,06), H1b có thể không đạt chỉ vì cỡ mẫu.
Trượt sẽ được báo cáo là "không xác nhận được ở n = 400", **không** phải "không có hiệu ứng".

## Cổng thử trích xuất (sửa theo bài học 09/10)
Thử trên 20 câu ngẫu nhiên có đáp án là chữ cái. Dừng nếu một trong các điều kiện sau trượt:
- chữ cái top-1 tại `end` khớp đáp án ≥ 85 %;
- số token prompt khớp llama.cpp trong vòng 2 % ở ≥ 90 % câu;
- không có NaN/inf trong trạng thái ẩn.

Nếu fp16 sinh NaN thì chạy lại bằng fp32 chia trên 2 GPU.

## Hạn chế ghi sẵn
- Cùng họ Qwen; khác kích thước. Chưa phải lặp lại khác họ model.
- Câu trả lời sinh bởi Q4_K_M; trạng thái ẩn đọc bằng fp16.

## Phụ lục 1 (12/10/2026): sai lệch hạ tầng khi chạy (không đổi thiết kế, không đổi cách chấm)
Dữ liệu được tạo qua 5 phiên Kaggle T4×2 (10–11/10) thay vì 1–2 phiên:
- Phiên 1: Kaggle cắt ở 12 giờ (tiến trình sinh lời giải không bị dừng đúng hạn, tranh máy với `p_after`): 706 lời giải, 200 `p_after`.
- Phiên 2: `kernel_sources` trỏ vào chính notebook không được Kaggle gắn → sinh lại 183 câu trùng (bỏ qua khi gộp, giữ bản đầu);
  trích trạng thái tràn bộ nhớ (SDPA + GQA trên T4 rơi về kernel math) → kiểm tra trước thất bại, không trích.
- Phiên 3: kết quả cũ chuyển qua dataset riêng; sửa OOM bằng cách lặp K/V thay cho GQA (`extract_states.py`, cùng phép tính);
  kiểm tra trước ĐẠT (20/20 tệp, top-1 18/20, độ dài prompt 20/20); trích 706/706.
- Phiên 4: sinh nốt 94 câu (800/800) và `p_after` 800/800; bước kiểm tra trước bị treo không rõ lý do → người dùng dừng phiên.
- Phiên 5: trích 94 câu còn lại; bỏ bước kiểm tra riêng (đã đạt ở phiên 3 với cùng code), thay bằng áp cùng tiêu chí lên **toàn bộ**
  94 tệp mới: 94/94 hữu hạn, top-1 86/92 câu trả lời chữ cái (≥ 85 %), độ dài prompt 89/92 (≥ 90 %). Thêm watchdog bỏ câu treo: không câu nào bị bỏ.
Chấm một lần ngày 12/10 sau khi đủ 800/800 lời giải, `p_after`, trạng thái.
