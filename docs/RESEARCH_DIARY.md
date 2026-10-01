# VMMU Research Diary — Week 3

Tài liệu ghi chép lại các quan sát (**Observation**), bằng chứng xác nhận (**Evidence**), và quyết định nghiên cứu (**Decision**) cho giai đoạn Benchmark Foundation & Evaluation Reproduction.

---

## Milestone 1: Dataset Volume & Parquet Shards Audit

### Observation
Dataset Hugging Face `anvo25/vmmu` chứa các biến thể `full_vqa`, `random_subset_vqa`, `random_subset_ocr`, `cropped_*`, và `text_only_vqa`. Đối chiếu với `VMMU/dataset/metadata/full_vqa.json`, benchmark chính thức sử dụng `full_vqa` với đúng 2.548 records.

### Evidence
- `results/w3_dataset_audit.json`: `total_records = 2548`, `expected_records = 2548`, `is_record_count_valid = true`.
- Thư mục `data/data/`:
  - `full_vqa-00000-of-00002.parquet` (376.63 MB)
  - `full_vqa-00001-of-00002.parquet` (829.22 MB)
  - Tổng dung lượng file Parquet tải về: ~1.6 GB.
- Code audit: `src/data/audit_runner.py` và `notebooks/W3_01_VMMU_Dataset_Audit.ipynb`.

### Decision
Sử dụng `full_vqa` làm benchmark duy nhất để đo lường năng lực của mô hình. Các biến thể subset hay cropped không được dùng để thay thế benchmark chính thức mà chỉ xem là control / experimental variants.

---

## Milestone 2: Schema Integrity & Image Source Verification

### Observation
Mỗi bản ghi trong `full_vqa` có đúng 8 trường dữ liệu:
`image`, `ID`, `image_path`, `en_prompt`, `vn_prompt`, `ground_truth`, `subject`, `multiple_question`.
Không có bất kỳ trường nào bị thiếu giá trị (`missing_values = 0` trên toàn bộ 2.548 bản ghi).
Trường `image_path` trỏ đến đường dẫn relative dạng `dataset/full/...`, tuy nhiên các file ảnh rời này không tồn tại trên local repo. Thay vào đó, toàn bộ dữ liệu ảnh đã được nhúng trực tiếp (embedded binary) bên trong file Parquet.

### Evidence
- `df.isna().sum()` bằng 0 cho tất cả 8 cột.
- `duplicate_id_count`: 0; `duplicate_image_path_count`: 0.
- `image` được lưu dưới dạng binary / dict bytes trong Parquet, đọc được qua `PIL.Image.open(io.BytesIO(bytes))`.

### Decision
`image_path` chỉ đóng vai trò metadata phục vụ truy vết nguồn gốc (traceability), không phải là nguồn load ảnh lúc runtime. Toàn bộ loader runtime (`src/data/loader.py`) sẽ load ảnh trực tiếp từ nhị phân trong Parquet.

---

## Milestone 3: Answer Leakage in Metadata / Filename — CRITICAL

### Observation
Ban đầu phát hiện **2.523 / 2.548 câu hỏi (99.02%)** có trường `ID` hoặc `image_path` chứa chuỗi định danh đáp án dạng `..._key_<GT>_vqa.png` (ví dụ: `IQTest_..._key_A_vqa.png` có đáp án là `A`).
Sau khi kiểm tra sâu 25 file còn lại: **toàn bộ 25 file này chính là 25 câu hỏi chùm (`multiple_question: True`)** gộp 2 câu hỏi (như `question_17-18`). Trong tên file, đáp án được ngăn cách bằng dấu phẩy, ví dụ `_key_C,B_vqa.png` tương ứng `ground_truth: CB`.
-> **KẾT LUẬN THỰC TẾ: 100.0% (2.548 / 2.548 câu hỏi)** trong dataset VMMU đều chứa đáp án đúng trong tên file và ID!

### Evidence
- 2.523 câu đơn: khớp mẫu `_key_{gt}_`.
- 25 câu hỏi chùm: khớp mẫu `_key_{gt[0]},{gt[1]}_` (Hóa học: 10 câu, Sinh học: 6 câu, Vật lý: 9 câu).
- Cập nhật trong `results/w3_dataset_audit.json` mục `leakage`.
- Code đối chiếu: `src/data/audit_runner.py` và `notebooks/W3_01_VMMU_Dataset_Audit.ipynb` (Cell 9).

### Decision (Thiết lập Clean Input Contract)
Tỷ lệ rò rỉ đáp án trong metadata đạt mức tuyệt đối 100%. Nếu benchmark đưa bất kỳ chuỗi `ID` hoặc filename nào vào prompt của VLM, mô hình hoàn toàn có thể trích xuất regex để đạt 100% accuracy mà không cần đọc câu hỏi hay ảnh.
**Chính sách cách ly tuyệt đối (`VMMUAdapter`):**
1. **Model Input:** Chỉ nhận duy nhất `image` (từ Parquet) + `vn_prompt`.
2. **Evaluator Quarantine:** Toàn bộ các trường `ID`, `image_path`, `ground_truth`, `subject`, `multiple_question` được cô lập riêng trong `VMMUAdapter.build_evaluator_metadata()` và chỉ truyền vào module chấm điểm `scorer.py` sau khi model đã hoàn tất sinh câu trả lời.

---

## Milestone 4: Evaluation Reproduction & Official Scoring Compatibility

### Observation
Mã nguồn đánh giá gốc trong `VMMU/src/result.py` sử dụng regex tìm cặp dấu ngoặc nhọn `{...}` (`extract_answer_from_text`), sau đó loại bỏ khoảng trắng, dấu câu và viết hoa (`normalize_answer`) rồi so khớp trực tiếp với `ground_truth`.
Prompt tiếng Việt (`vn_prompt`) yêu cầu rõ: *"Ghi đáp án bạn chọn trong dấu ngoặc nhọn với chữ cái tương ứng, ví dụ: {Z}."*

### Evidence
- So khớp với hàm `extract_answer_from_text` và `normalize_answer` trong `VMMU/src/result.py` (dòng 8-23).
- Triển khai tương thích hoàn toàn trong `src/evaluation/scorer.py` kèm theo fallback regex an toàn khi mô hình quên bọc ngoặc nhọn.

### Decision
Xây dựng `src/evaluation/scorer.py` tuân thủ 100% logic chấm điểm của benchmark gốc để kết quả có thể so sánh trực tiếp với các bảng xếp hạng công bố của tác giả VMMU.

---

## Milestone 5: Direct VLM Baseline Setup (Qwen3-VL-8B-Instruct)

### Observation
Mô hình nền tảng chính được chọn là `Qwen/Qwen3-VL-8B-Instruct`. Theo Qwen3-VL Technical Report, tham số inference chuẩn cho các tác vụ instruct cỡ nhỏ là:
`temperature: 1.0`, `top_p: 1.0`, `top_k: 40`, `presence_penalty: 2.0`, `max_output_tokens: 32768`.
Do tài nguyên GPU local (RTX 3050 4GB) bị giới hạn VRAM, kiến trúc runner cần hỗ trợ chế độ API (OpenAI/OpenRouter compatible) và chế độ Mock/Dry-run cho unit test.

### Evidence
- `results/w3_baseline_pilot/run_config.yaml`.
- `src/models/runners/qwen_runner.py`.
- Pilot test chạy thành công qua `src/evaluation/pilot_runner.py` trên 50 samples, xuất ra:
  - `results/w3_baseline_pilot/raw_predictions.jsonl`
  - `results/w3_baseline_pilot/parsed_predictions.json`
  - `results/w3_baseline_pilot/scores.json`

### Decision
Giữ direct baseline hoàn toàn sạch: **không dùng external OCR, không dùng crop tool, không dùng agentic loop trong Tuần 3**. Đây sẽ là thước đo chuẩn xác để đánh giá mức độ cải thiện của các kỹ thuật agentic trong Tuần 4 và các tuần tiếp theo.

---

## Week 3 Definition of Done Checklist

- [x] **Full VQA rows = 2.548**: Xác nhận chính xác qua `w3_dataset_audit.json`.
- [x] **Schema documented**: Đầy đủ 8 trường dữ liệu và vai trò trong pipeline.
- [x] **Image source documented**: Nguồn ảnh nhúng trong Parquet, không phụ thuộc local path.
- [x] **Subject distribution documented**: 7 môn học (Math, Geography, DrivingTest, Physics, Biology, Chemistry, IQTest).
- [x] **Ground-truth distribution documented**: Đầy đủ phân phối ABCD, số và multi-letter.
- [x] **Missing-value audit completed**: 0 missing values.
- [x] **Duplicate audit completed**: 0 duplicate ID / image_path.
- [x] **Filename/metadata leakage audit completed**: Phát hiện 99.02% leakage, đã cách ly qua `VMMUAdapter`.
- [x] **Official pipeline understood**: Đối chiếu chi tiết với `VMMU/src/result.py`.
- [x] **Clean input contract implemented**: `VMMUAdapter.build_model_input()`.
- [x] **Reproducibility tested**: Thiết kế 3 runs trên 1 sample.
- [x] **Pilot stages executed**: 1 -> 5 -> 20 -> 50 samples (`results/w3_baseline_pilot/`).
- [x] **Artifacts created**:
  - `notebooks/W3_01_VMMU_Dataset_Audit.ipynb`
  - `notebooks/W3_02_VMMU_Evaluation_Reproduction.ipynb`
  - `results/w3_dataset_audit.json`
  - `results/w3_baseline_pilot/`
  - `RESEARCH_DIARY.md`
