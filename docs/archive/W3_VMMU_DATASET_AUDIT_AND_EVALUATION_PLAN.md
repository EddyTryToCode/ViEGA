# W3 — VMMU / ViExam: Dataset Audit + Evaluation Reproduction

**Mục tiêu tuần:** xác nhận dữ liệu, schema, image, metadata, leakage và reproduce được pipeline đánh giá VMMU trước khi chạy Qwen3-VL.

> **Nguyên tắc:** chưa xây agent, chưa OCR tool, chưa QLoRA. Tuần 3 chỉ làm benchmark foundation thật chắc và có notebook lưu lại mọi kết luận.

---

## 0. Trạng thái hiện tại

- [x] Clone repository `vytuongdang/VMMU`
- [x] Có `dataset/metadata/full_vqa.json`
- [x] Xác nhận `full_vqa.json` có **2.548 records**
- [x] Tải dataset Hugging Face `anvo25/vmmu` (~1.6 GB)
- [x] Xác nhận `full_vqa` gồm **2 Parquet shards**
- [x] Đọc Parquet thành công
- [ ] Hoàn thành dataset audit trong Notebook
- [ ] Xác nhận official evaluation end-to-end
- [ ] Chạy Qwen3-VL-8B-Instruct pilot
- [ ] Chốt `Baseline Landscape Report`

---

# 1. Cấu trúc workspace chuẩn

```text
vmmu-thesis/
├── VMMU/                         # Repo benchmark gốc — KHÔNG sửa trực tiếp
├── data/                         # Dataset tải từ Hugging Face
│   └── data/
│       ├── full_vqa-00000-of-00002.parquet
│       ├── full_vqa-00001-of-00002.parquet
│       └── ...
├── notebooks/
│   ├── W3_01_VMMU_Dataset_Audit.ipynb
│   └── W3_02_VMMU_Evaluation_Reproduction.ipynb
├── src/                          # Research code của thesis
├── config/
├── experiments/
├── logs/
└── results/
```

**Không chỉnh sửa dữ liệu gốc.** Notebook chỉ đọc và phân tích.

---

# 2. Notebook W3.01 — Dataset Audit

Tạo:

```text
notebooks/W3_01_VMMU_Dataset_Audit.ipynb
```

## Cell 1 — Environment

Ghi lại:

```python
import sys
import pandas as pd
import pyarrow

print("Python:", sys.version)
print("Pandas:", pd.__version__)
print("PyArrow:", pyarrow.__version__)
```

Nếu có PyTorch/GPU:

```python
import torch
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

### Research note

Ghi OS, Python, PyTorch, CUDA, GPU và ngày chạy.

---

# 3. Audit file structure

## Mục tiêu

Xác nhận dataset local thực sự gồm những file nào.

```python
from pathlib import Path

root = Path("../data/data")
files = sorted(root.glob("*.parquet"))

for f in files:
    print(f.name, f.stat().st_size / 1024**2, "MB")
```

### Cần ghi lại

- số lượng Parquet;
- tên file;
- kích thước từng file;
- tổng kích thước.

---

# 4. Load `full_vqa`

```python
import pandas as pd

full_files = sorted(root.glob("full_vqa-*.parquet"))

dfs = [pd.read_parquet(f) for f in full_files]
df = pd.concat(dfs, ignore_index=True)

print("Rows:", len(df))
print("Columns:", list(df.columns))
```

## Expected finding

```text
Rows = 2548
```

### Checklist

- [ ] 2 shards
- [ ] 2.548 rows
- [ ] không mất row khi concat

---

# 5. Schema audit

```python
print(df.dtypes)
print(df.info())
```

Kiểm tra các field:

```text
image
ID
image_path
en_prompt
vn_prompt
ground_truth
subject
multiple_question
```

### Tạo bảng

| Field | Có? | Kiểu dữ liệu | Ý nghĩa | Được đưa vào model? |
|---|---|---|---|---|
| `image` | | | Visual input | ✅ |
| `ID` | | | Identifier | ❌ |
| `image_path` | | | Metadata/path | ❌ |
| `en_prompt` | | | English prompt | Control |
| `vn_prompt` | | | Vietnamese prompt | ✅ |
| `ground_truth` | | | Gold answer | ❌ |
| `subject` | | | Domain | ❌ |
| `multiple_question` | | | Question flag | ❌ |

---

# 6. Image audit

## 6.1. Kiểm tra kiểu object

```python
img = df.iloc[0]["image"]
print(type(img))
print("Size:", getattr(img, "size", None))
print("Mode:", getattr(img, "mode", None))
```

## 6.2. Hiển thị sample

```python
from IPython.display import display

display(img)
```

## 6.3. Kiểm tra nhiều sample

Lấy ít nhất:

- 1 Mathematics
- 1 Physics
- 1 Chemistry
- 1 Biology
- 1 Geography
- 1 Driving Test
- 1 IQ Test

### Mục tiêu

Xác nhận image trong Parquet có thể dùng trực tiếp cho inference.

---

# 7. Metadata ↔ Image consistency

Kiểm tra `image_path`:

```python
for _, row in df.head(10).iterrows():
    print(row["ID"])
    print(row["image_path"])
```

Không được giả định rằng `image_path` phải tồn tại trên local nếu image đã được embedded trong Parquet.

### Research question

> `image_path` là artifact metadata hay là nguồn image bắt buộc cho evaluation?

### Kết luận cần ghi

- Image source thực tế của loader;
- Path chỉ để traceability hay có vai trò runtime.

---

# 8. Subject distribution

```python
subject_counts = df["subject"].value_counts()
print(subject_counts)
```

Expected subjects:

```text
Mathematics
Physics
Chemistry
Biology
Geography
DrivingTest
IQTest
```

Tạo bảng:

| Subject | Count | % |
|---|---:|---:|
| Mathematics | | |
| Physics | | |
| Chemistry | | |
| Biology | | |
| Geography | | |
| Driving Test | | |
| IQ Test | | |
| **Total** | **2548** | **100%** |

---

# 9. Ground-truth distribution

```python
gt_counts = df["ground_truth"].value_counts(dropna=False)
print(gt_counts)
```

Mục tiêu:

- kiểm tra missing values;
- kiểm tra label ngoài tập expected;
- quan sát answer imbalance.

Không kết luận bias chỉ từ frequency; chỉ ghi nhận observation để phân tích sau.

---

# 10. Multiple-question distribution

```python
print(df["multiple_question"].value_counts(dropna=False))
```

Ghi lại:

- `True` count;
- `False` count;
- missing nếu có.

Sau này quyết định có cần phân tầng evaluation không.

---

# 11. Missing-value audit

```python
print(df.isna().sum())
```

Mục tiêu:

- `image` không null;
- `vn_prompt` không null;
- `ground_truth` không null;
- `subject` không null.

Nếu có missing:

> Không tự drop. Ghi lại, kiểm tra nguyên nhân và quyết định sau.

---

# 12. Duplicate audit

## ID duplicate

```python
print("Duplicate ID:", df["ID"].duplicated().sum())
```

## Image path duplicate

```python
print("Duplicate image_path:", df["image_path"].duplicated().sum())
```

Nếu cần kiểm tra ảnh thực:

- hash bytes ở subset;
- không cần hash toàn bộ ngay nếu Parquet chứa ảnh lớn.

### Research note

Phân biệt:

> duplicate metadata ≠ duplicate visual content.

---

# 13. Leakage audit — CRITICAL

Một số `ID`/filename có dạng:

```text
..._key_A_vqa.png
```

Do đó kiểm tra:

```python
m = 0

for _, row in df.iterrows():
    name = str(row["ID"])
    gt = str(row["ground_truth"]).strip()
    if f"_key_{gt}_" in name:
        m += 1

print(f"Filename contains matching ground truth: {m}/{len(df)}")
```

## Nếu kết quả gần/toàn bộ 2548

Đây là **answer leakage metadata**.

### Policy bắt buộc

Model input:

```text
image
+
vn_prompt
```

Evaluator only:

```text
ground_truth
ID
image_path
subject
```

**Không truyền filename/ID cho model nếu filename chứa đáp án.**

---

# 14. Prompt audit

Hiển thị:

```python
for i in range(3):
    print("VN:", df.iloc[i]["vn_prompt"])
    print("EN:", df.iloc[i]["en_prompt"])
    print("GT:", df.iloc[i]["ground_truth"])
    print("---")
```

Xác nhận:

- Vietnamese prompt;
- English prompt;
- format yêu cầu output;
- có nhắc đáp án trong prompt hay không.

### Baseline default

> **Vietnamese prompt (`vn_prompt`)**

English prompt chỉ là cross-lingual control.

---

# 15. Ground-truth leakage ngoài filename

Kiểm tra sơ bộ prompt và metadata:

- [ ] `vn_prompt` không chứa đáp án gold;
- [ ] `en_prompt` không chứa đáp án gold;
- [ ] `image_path` không được truyền vào model;
- [ ] `ID` không được truyền vào model;
- [ ] `subject` không được truyền vào model;
- [ ] `multiple_question` không được truyền vào model.

Nếu cần, viết một hàm kiểm tra input cuối cùng:

```python
def build_model_input(row):
    return {
        "image": row["image"],
        "prompt": row["vn_prompt"],
    }
```

---

# 16. So sánh các dataset variants

Hugging Face có nhiều file ngoài `full_vqa`:

```text
full_vqa
random_subset_vqa
random_subset_ocr
cropped_random_subset_vqa
cropped_random_subset_vqa_description
text_only_vqa
```

Trong W3 **không dùng chúng để thay thế benchmark chính**.

Chỉ audit metadata/schema:

```python
from pathlib import Path

for f in sorted(root.glob("*.parquet")):
    tmp = pd.read_parquet(f)
    print(f.name, tmp.shape, list(tmp.columns))
```

Mục tiêu là hiểu chúng phục vụ mục đích gì.

---

# 17. Chú ý về `text_only_vqa`

Không tự suy diễn rằng đây là một split train/test chuẩn.

Nó được xem là:

> **experimental/control variant**

cho text-only analysis.

Sau này có thể dùng để hỗ trợ:

```text
Full multimodal
vs
Text-only
```

nhưng phải đảm bảo sample pairing/mapping được xác nhận bằng metadata.

---

# 18. Tạo Dataset Audit Summary

Cuối notebook tạo một bảng:

| Kiểm tra | Kết quả | Status | Ý nghĩa |
|---|---|---|---|
| Full VQA rows | 2548 | ✅/❌ | Benchmark size |
| Parquet shards | 2 | ✅/❌ | Data sharding |
| Image embedded | | | Runtime source |
| Required fields | | | Schema |
| Missing values | | | Data quality |
| Duplicate ID | | | Integrity |
| Filename leakage | | | Security/evaluation |
| GT distribution | | | Label balance |
| Subject distribution | | | Domain analysis |
| VN prompt | | | Main prompt |
| Image-display test | | | Visual integrity |

---

# 19. Lưu kết quả audit

Tạo:

```text
results/
└── w3_dataset_audit.json
```

Ví dụ:

```python
import json

summary = {
    "rows": len(df),
    "columns": list(df.columns),
    "subjects": df["subject"].value_counts().to_dict(),
    "ground_truth": df["ground_truth"].value_counts().to_dict(),
    "duplicate_id": int(df["ID"].duplicated().sum()),
    "duplicate_image_path": int(df["image_path"].duplicated().sum()),
}

with open("../results/w3_dataset_audit.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
```

---

# 20. Notebook W3.02 — Evaluation Reproduction

Tạo:

```text
notebooks/W3_02_VMMU_Evaluation_Reproduction.ipynb
```

Mục tiêu:

> chạy được **một câu → raw output → parsed answer → correctness**.

Chưa full benchmark.

---

## Cell 1 — Read official code

Xác định các file:

```text
VMMU/api_code/main_api.py
VMMU/api_code/main_api_qwen.py
VMMU/batch_api_code/main_batch_prepare.py
VMMU/batch_api_code/main_batch_api.py
VMMU/src/result.py
```

Đọc để xác định:

```text
Input
→ Prompt
→ Model call
→ Raw response
→ Answer parsing
→ Scoring
```

---

# 21. Không copy nguyên evaluation code vào thesis

Giữ repo VMMU nguyên trạng.

Sau khi hiểu official pipeline, tạo abstraction riêng:

```text
src/
├── data/
├── models/
│   └── runners/
├── evaluation/
└── benchmark/
    └── vmmu_adapter.py
```

Mục tiêu:

```text
Benchmark Adapter
       ↓
Model Runner
       ↓
Prediction
       ↓
Evaluator
```

---

# 22. First evaluation — 1 sample

Lấy một sample đã xác định image load được.

Pipeline bắt buộc:

```text
Parquet row
   ↓
image
   +
vn_prompt
   ↓
Qwen3-VL
   ↓
raw output
   ↓
answer parser
   ↓
ground_truth
   ↓
correct / wrong
```

Lưu cả raw output.

---

# 23. Prediction record chuẩn

```json
{
  "id": "...",
  "model": "Qwen/Qwen3-VL-8B-Instruct",
  "prompt_language": "vn",
  "raw_output": "...",
  "parsed_answer": "B",
  "ground_truth": "B",
  "correct": true
}
```

**Lưu `ground_truth` ở evaluator result, không đưa vào model input.**

---

# 24. Test 5 → 20 → 50 samples

Không full ngay.

```text
1
↓
5
↓
20
↓
50
↓
Full 2548
```

Mỗi bước phải pass trước khi tăng.

---

# 25. Model baseline — Qwen3-VL-8B-Instruct

Đây là **primary research backbone**, không phải “đề tài”.

Input:

```text
Image + Vietnamese prompt
```

Output:

```text
answer
```

Không sử dụng:

- OCR ngoài;
- crop tool;
- chart parser;
- agent;
- verification.

Mục tiêu là tạo **Direct VLM baseline sạch**.

---

# 26. Inference configuration

Khi benchmark theo cấu hình của Qwen3-VL Technical Report, ghi rõ:

```yaml
model: Qwen/Qwen3-VL-8B-Instruct

temperature: 1.0
top_p: 1.0
top_k: 40
presence_penalty: 2.0
max_output_tokens: 32768
```

### Cực kỳ quan trọng

Không gọi đây là “default universal setting”.

Ghi rõ:

> **Evaluation configuration derived from the Qwen3-VL Technical Report for small instruct models.**

Nếu official benchmark script dùng configuration khác, lưu cả configuration đó và ghi nguồn.

---

# 27. Reproducibility test

Chạy một sample lặp lại 3 lần.

Ghi:

| Run | Output | Parsed answer | Correct |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |

Nếu khác nhau:

- ghi sampling configuration;
- ghi seed nếu có;
- ghi backend;
- không tự kết luận lỗi model.

---

# 28. Evaluation output structure

Tạo:

```text
results/
└── w3_baseline_pilot/
    ├── raw_predictions.jsonl
    ├── parsed_predictions.json
    ├── scores.json
    └── run_config.yaml
```

---

# 29. Không benchmark full trước khi pilot pass

Điều kiện để chạy full VMMU:

- [ ] Dataset loader đúng
- [ ] Image loader đúng
- [ ] Prompt đúng
- [ ] Model runner đúng
- [ ] Answer parser đúng
- [ ] Ground truth evaluator đúng
- [ ] Không leakage
- [ ] 50-sample pilot pass

---

# 30. Sau khi pilot pass — Full VMMU

Chỉ khi mọi thứ trên pass:

```text
2548 questions
        ↓
Qwen3-VL-8B-Instruct
        ↓
Raw predictions
        ↓
Parsed answers
        ↓
Official-compatible score
```

Bắt đầu lưu:

- overall accuracy;
- domain accuracy;
- answer distribution;
- latency;
- token usage nếu backend cho phép.

---

# 31. Chuẩn bị cho W4 — Baseline Landscape

Sau W3, chúng ta sẽ có hạ tầng để chạy:

### Primary

`Qwen3-VL-8B-Instruct`

### Reasoning control

`Qwen3-VL-8B-Thinking`

### Small efficiency control

`Qwen3-VL-4B-Instruct`

### Optional strong reference

`Qwen3-VL-30B-A3B / 32B`

### Frontier reference

2 proprietary VLM tại thời điểm benchmark.

Nhưng **W3 chưa cần chạy toàn bộ nhóm này** nếu pipeline chưa ổn.

---

# 32. Research Diary — Findings cần ghi lại

Sau mỗi milestone, ghi 3 phần:

### Observation

> Tôi quan sát thấy gì?

### Evidence

> Tôi xác nhận điều đó bằng code/file nào?

### Decision

> Điều này thay đổi thesis/pipeline thế nào?

Ví dụ:

> **Observation:** `full_vqa.json` chứa 2.548 records nhưng local repo không có corresponding full images.
>
> **Evidence:** `image_path` trỏ tới `dataset/full/...`, `os.path.exists()` trả về False.
>
> **Decision:** dùng pre-built Hugging Face dataset làm source image/data cho evaluation; không tự reconstruct ảnh từ repo.

---

# 33. W3 Definition of Done

Tuần 3 chỉ được đánh dấu hoàn thành khi:

## Dataset

- [ ] Full VQA = 2.548 rows
- [ ] Schema documented
- [ ] Image source documented
- [ ] Subject distribution documented
- [ ] Ground-truth distribution documented
- [ ] Missing-value audit completed
- [ ] Duplicate audit completed
- [ ] Filename/metadata leakage audit completed

## Evaluation

- [ ] Official pipeline understood
- [ ] 1 sample evaluated
- [ ] 5 samples evaluated
- [ ] 20 samples evaluated
- [ ] 50 samples evaluated
- [ ] Raw output saved
- [ ] Answer parser verified
- [ ] Ground truth scoring verified

## Baseline

- [ ] Qwen3-VL-8B-Instruct runner works
- [ ] Inference config logged
- [ ] Reproducibility tested

## Documentation

- [ ] `W3_01_VMMU_Dataset_Audit.ipynb`
- [ ] `W3_02_VMMU_Evaluation_Reproduction.ipynb`
- [ ] `results/w3_dataset_audit.json`
- [ ] `results/w3_baseline_pilot/`
- [ ] Research diary updated

---

# 34. Những việc TUYỆT ĐỐI chưa làm trong W3

- ❌ Không xây Evidence-Seeking Agent
- ❌ Không viết OCR tool riêng
- ❌ Không viết Chart Parser riêng
- ❌ Không làm Grounding module
- ❌ Không làm Verification loop
- ❌ Không QLoRA
- ❌ Không fine-tune
- ❌ Không tối ưu prompt qua full benchmark
- ❌ Không đổi backbone liên tục

---

# 35. W3 → W4 checkpoint

Nếu W3 pass:

```text
VMMU Dataset
     ↓
Clean Input Contract
     ↓
Reproducible Evaluation
     ↓
Qwen3-VL Direct Baseline
     ↓
W4 — Baseline Landscape + Failure-oriented Evaluation
```

Nếu W3 chưa pass:

> Không chuyển sang agent.

---

# 36. Final mental model

```text
                  VMMU / ViExam
                        │
                  Dataset Audit
                        │
          ┌─────────────┴─────────────┐
          ▼                           ▼
      Data Integrity              Leakage
          │                           │
          └─────────────┬─────────────┘
                        ▼
                Evaluation Contract
                        │
                        ▼
              Qwen3-VL-8B-Instruct
                        │
                        ▼
                    Baseline
                        │
                        ▼
                 W4 / Diagnosis
```

> **W3 không phải tuần “làm AI cho nhiều”. W3 là tuần đảm bảo rằng mọi con số về sau đều đáng tin.**
