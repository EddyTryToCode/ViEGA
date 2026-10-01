# HƯỚNG DẪN CHẠY QWEN3-VL-8B-THINKING TRÊN MODAL GPU

Tài liệu này hướng dẫn chi tiết từng bước để bạn tự chạy, quan sát tiến độ trực tiếp (thanh tiến trình `tqdm` real-time: % hoàn thành, accuracy tích lũy, tốc độ, ETA) và thu toàn bộ thư mục kết quả về máy local.

---

## 1. Kiến trúc & Cơ chế quan sát

- **Compute**: Chạy trên Cloud GPU (NVIDIA L4 24GB VRAM) của Modal.
- **Engine**: `llama-server` tích hợp CUDA, offload 100% layers (`-ngl 99`), flash-attention.
- **Thinking Budget**: `max_tokens = 16384` (gấp 4 lần baseline 4096) để mô hình thoải mái sinh chuỗi suy luận (chain-of-thought) trước khi chốt đáp án `{A}`/`{B}`/`{C}`/`{D}`.
- **Observability**: Modal CLI tự động stream stdout/stderr trực tiếp từ container cloud về terminal của bạn theo thời gian thực:
  ```text
  VMMU Qwen3-VL Thinking (Modal):  45%|████████▌     | 1147/2548 [1:52:03<1:43:21, 4.42s/sample, acc=48.2%, tok=420, err=0]
  ```
- **Tự động đồng bộ local**: Sau khi chạy xong, toàn bộ thư mục artifacts sẽ tự động được tải về:
  `results/w3_qwen3vl_thinking/`

---

## 2. Chuẩn bị môi trường (Local Terminal)

Mở terminal tại thư mục gốc `/home/host/vmmu-thesis`:

```bash
# 1. Kích hoạt môi trường conda chứa modal và dependencies
conda activate vmmu-thesis

# 2. Kiểm tra modal CLI đã nhận tài khoản
modal profile current
# Kết quả mong đợi: gjwevgw
```

---

## 3. Các bước chạy chi tiết

### BƯỚC 1: Upload dataset lên Modal Volume (Chỉ chạy 1 lần duy nhất, ~3-5 phút)

Lệnh này sẽ tải manifest (`vmmu_full_vqa_manifest.csv`) và 2,548 ảnh y khoa lên Modal Volume `vmmu-data`:

```bash
modal run scripts/modal_qwen_thinking.py --action upload-data
```

> **Lưu ý:** Dữ liệu sau khi upload sẽ được lưu vĩnh viễn trên cloud storage của Modal. Các lần chạy sau sẽ đọc trực tiếp trên cloud cực nhanh, không cần upload lại.

---

### BƯỚC 2: Download Model weights lên Modal Volume (Chỉ chạy 1 lần duy nhất, ~5-10 phút)

Lệnh này sẽ tải bản GGUF Q4_K_M và vision projector `mmproj-model-f16.gguf` vào Modal Volume `vmmu-models`:

```bash
modal run scripts/modal_qwen_thinking.py --action download-model
```

---

### BƯỚC 3: Kiểm tra trạng thái môi trường (Pre-flight Check)

Kiểm tra GPU L4, binary `llama-server` và các file weights trong volume:

```bash
modal run scripts/modal_qwen_thinking.py --action check
```

---

### BƯỚC 4: PILOT RUN — Chạy thử 20 câu đầu tiên (BẮT BUỘC TRƯỚC TIÊN)

Chạy thử 20 mẫu để quan sát mô hình Thinking hoạt động, kiểm tra tốc độ, suy luận và đồng bộ kết quả:

```bash
modal run scripts/modal_qwen_thinking.py --limit 20
```

Trong lúc chạy, terminal của bạn sẽ hiển thị thanh `tqdm`:
- `%` hoàn thành
- `acc`: Tỉ lệ chính xác tích lũy thời gian thực
- `lat`: Latency trung bình mỗi câu (ms)
- `tok`: Số token sinh trung bình (bao gồm reasoning tokens)
- `err`: Số câu lỗi nếu có

Khi kết thúc, kết quả sẽ nằm ngay tại:
`results/w3_qwen3vl_thinking/predictions.jsonl`

#### Chấm điểm & kiểm tra Pilot tại local:
```bash
python -c "
import json
from src.evaluation.metrics import compute_overall_metrics

data = [json.loads(l) for l in open('results/w3_qwen3vl_thinking/predictions.jsonl')]
m = compute_overall_metrics(data)
print(f'Pilot Samples: {m[\"total_samples\"]}')
print(f'Accuracy     : {m[\"accuracy\"]:.2%}')
print(f'Avg Tokens   : {m[\"avg_completion_tokens\"]:.1f}')
"
```

---

### BƯỚC 5: Chạy tập HARD SAMPLES (162 câu mà cả Gemini & Qwen Instruct đều sai)

Đây là thí nghiệm quan trọng nhất để kiểm chứng xem **khả năng suy luận (Thinking)** có giúp lật ngược các ca lâm sàng khó mà cả 2 mô hình trước đó đều thất bại hay không:

```bash
modal run scripts/modal_qwen_thinking.py --subset results/error_analysis/both_wrong_hard_samples.csv
```

---

### BƯỚC 6: FULL BENCHMARK RUN (Toàn bộ 2,548 câu VMMU)

Chạy đầy đủ sau khi pilot và hard samples đã kiểm chứng thành công:

```bash
modal run scripts/modal_qwen_thinking.py --limit 2548
```

> **Cơ chế Resume thông minh:** Nếu mạng chập chờn hoặc dừng giữa chừng (ví dụ ở câu 1,200), bạn chỉ cần chạy lại đúng câu lệnh trên, script sẽ tự động bỏ qua 1,200 câu đã làm và chạy tiếp từ câu 1,201 mà không tốn chi phí hay trùng lặp.

---

## 4. Cấu trúc thư mục kết quả thu được

Toàn bộ các file sau sẽ được tạo đầy đủ trong `results/w3_qwen3vl_thinking/`:

```
results/w3_qwen3vl_thinking/
├── predictions.jsonl          # Chứa toàn bộ raw reasoning, parsed answer, latency, token usage
├── summary.csv                # Bảng tóm tắt tổng quan (Accuracy, Extraction rate, Avg Tokens)
├── run_config.yaml            # Config tham số (seed=3407, max_tokens=16384, temp=0.0)
├── environment.json           # Thông tin phần cứng GPU NVIDIA L4, quantization Q4_K_M
├── errors.jsonl               # Log các câu bị lỗi (nếu có)
└── tables/
    ├── subject_accuracy.csv   # Accuracy chi tiết cho từng chuyên khoa y học
    └── answer_distribution.csv# Phân bố các đáp án (A, B, C, D)
```

---

## 5. So sánh trực tiếp Qwen Thinking vs Qwen Instruct Baseline

Sau khi hoàn thành, bạn có thể chạy so sánh 2 mô hình:

```bash
python scripts/rescore_offline.py --predictions results/w3_qwen3vl_thinking/predictions.jsonl
```
