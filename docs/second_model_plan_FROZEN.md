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
