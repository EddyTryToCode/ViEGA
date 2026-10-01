# W4 Frontier API Baseline — Coding & Notebook Implementation Plan

## 0. Mục tiêu

Xây một pipeline API benchmark cho VMMU sao cho:

> Chỉ cần cấu hình API key/model trong config → mở notebook → Run All → có đầy đủ predictions, metrics, cost, latency, environment và presentation-ready results.

Pipeline phải tách biệt khỏi local Qwen3/32B artifacts, nhưng tái sử dụng hạ tầng benchmark/evaluation chung.

### Mục tiêu benchmark

1. Full VMMU = 2,548 câu.
2. Cùng locked manifest đã dùng cho baseline Qwen3-VL-8B.
3. Input contract giống baseline: chỉ gửi Vietnamese prompt + original image.
4. Không gửi ID, answer, subject hay metadata nội bộ cho model.
5. Deterministic settings ở mức provider cho phép.
6. Lưu raw response + normalized prediction + usage + cost + latency.
7. Resume an toàn.
8. Subject/domain breakdown trên toàn bộ 2,548 mẫu.
9. Checkpoint chỉ để theo dõi tiến độ, không dùng để kết luận benchmark.
10. Có thể thêm provider/model mới bằng config mà không sửa evaluator.

---

# 1. Phạm vi

## 1.1 Primary research backbone

Giữ nguyên:

- Qwen3-VL-8B-Instruct local trên L4.
- `results/w3_qwen3vl_baseline/` không được ghi đè.

## 1.2 Frontier API baseline

API frontier là reference benchmark, không phải backbone để extensive ablation.

Thiết kế provider-agnostic để hỗ trợ:

- Google Gemini
- OpenAI
- OpenRouter / OpenAI-compatible gateway
- provider khác trong tương lai

Published VMMU scores là external references, không chạy lại chỉ để tái tạo số liệu paper.

---

# 2. Experimental control

## 2.1 Locked manifest

Bắt buộc dùng:

`results/manifests/vmmu_full_vqa_manifest.csv`

Nếu file tồn tại:

- không tạo manifest mới;
- không shuffle;
- không reorder.

Manifest tối thiểu:

- `eval_index`
- `sample_id`
- `subject`
- `multiple_question`

## 2.2 Input contract

Model chỉ nhận:

```text
Vietnamese question prompt
+
original VMMU image
```

Model không nhận:

- sample ID
- filename
- ground truth
- subject/domain
- evaluation index
- internal metadata

## 2.3 Baseline restrictions

- web search = OFF
- external retrieval = OFF
- external tools = OFF
- function calling = OFF

Mục tiêu:

`VMMU image + Vietnamese prompt -> answer`

## 2.4 Answer protocol

Prompt yêu cầu output MCQ dạng:

```text
{A}
```

Shared scorer hiện có tiếp tục được dùng, không tạo scorer mới theo provider.

---

# 3. Code architecture

## 3.1 Provider-agnostic runner

Tạo:

`src/models/runners/api_runner.py`

Interface:

```python
class FrontierAPIRunner:
    def generate(self, model_input: dict) -> dict:
        ...
```

Return normalized record:

```python
{
    "content": str,
    "prompt_tokens": int | None,
    "completion_tokens": int | None,
    "total_tokens": int | None,
    "latency_ms": float,
    "provider": str,
    "model": str,
    "request_id": str | None,
    "raw_response": dict | None,
}
```

Evaluator không được biết provider-specific JSON schema.

---

# 4. Provider adapters

Structure:

```text
FrontierAPIRunner
    |
    +-- GeminiAdapter
    |
    +-- OpenAIAdapter
    |
    +-- OpenRouterAdapter
    |
    +-- GenericOpenAICompatibleAdapter
```

Ưu tiên SDK chính thức; HTTP fallback chỉ khi cần.

Không hard-code provider logic vào evaluator.

## 4.1 Gemini adapter

Hỗ trợ:

- API key từ environment variable
- exact model ID
- temperature
- max output tokens
- thinking/reasoning setting nếu model hỗ trợ
- timeout
- retry/backoff
- usage metadata
- request ID nếu có
- optional Batch API implementation sau P0

## 4.2 OpenAI adapter

Hỗ trợ:

- API key từ environment variable
- exact model ID/snapshot
- temperature nếu model hỗ trợ
- max output tokens
- reasoning setting nếu model hỗ trợ
- timeout
- retry/backoff
- usage metadata

## 4.3 OpenAI-compatible adapter

Cho OpenRouter hoặc gateway tương thích.

Config:

```yaml
base_url:
api_key_env:
model:
```

---

# 5. Cost accounting

Tạo:

`src/evaluation/cost.py`

Pricing phải nằm trong config/versioned file, không hard-code trong evaluator.

Ví dụ:

```yaml
pricing:
  input_usd_per_1m: 0.0
  output_usd_per_1m: 0.0
  cached_input_usd_per_1m: 0.0
  batch_multiplier: 1.0
```

Mỗi sample lưu:

```json
{
  "input_cost_usd": 0.0,
  "output_cost_usd": 0.0,
  "total_cost_usd": 0.0
}
```

Nếu provider không trả usage:

- không tự bịa token;
- lưu `null`;
- `cost_status = "unavailable"`.

Nếu có usage nhưng chưa có pricing config:

- lưu usage;
- cost = `null`.

---

# 6. Model registry

Tạo:

`configs/frontier_models.yaml`

Ví dụ:

```yaml
models:
  gemini_candidate:
    provider: gemini
    model_id: "<EXACT_MODEL_ID>"
    api_key_env: GEMINI_API_KEY
    temperature: 0.0
    max_output_tokens: 1024
    reasoning:
      enabled: true
      effort: null
    timeout_s: 180
    pricing:
      input_usd_per_1m: 0.0
      output_usd_per_1m: 0.0
      cached_input_usd_per_1m: 0.0

  openai_candidate:
    provider: openai
    model_id: "<EXACT_MODEL_ID>"
    api_key_env: OPENAI_API_KEY
    temperature: 0.0
    max_output_tokens: 1024
    reasoning:
      enabled: true
      effort: null
    timeout_s: 180
    pricing:
      input_usd_per_1m: 0.0
      output_usd_per_1m: 0.0
```

Không commit API key.

---

# 7. Secret management

Ưu tiên environment variables:

```bash
export GEMINI_API_KEY="..."
export OPENAI_API_KEY="..."
```

Không:

- hard-code key trong notebook;
- commit `.env`;
- commit secret files.

`.gitignore` phải bao gồm:

```text
.env
api_key/
*.key
```

---

# 8. API evaluator

Tạo:

`src/evaluation/evaluator_frontier_api.py`

Reuse shared infrastructure:

- `VMMUAdapter`
- `iter_vqa_records`
- `load_vqa_dataframe`
- `compute_overall_metrics`
- `compute_subject_metrics`
- `derive_checkpoint_metrics`
- `check_answer_correctness`
- `extract_answer_from_text`

Evaluator phải giữ:

- one-pass
- resume
- incremental JSONL flush
- manifest lock
- standardized metrics
- environment logging

---

# 9. Output structure

Mỗi model có thư mục riêng:

```text
results/
└── frontier/
    └── <provider>_<model_slug>/
        ├── predictions.jsonl
        ├── errors.jsonl
        ├── metrics.json
        ├── summary.csv
        ├── checkpoint_metrics.csv
        ├── run_config.yaml
        ├── environment.json
        ├── pricing.yaml
        ├── manifest_copy.csv
        └── tables/
            ├── subject_accuracy.csv
            ├── answer_distribution.csv
            ├── latency_summary.csv
            └── cost_summary.csv
```

Không ghi vào `results/w3_qwen3vl_baseline/`.

---

# 10. Prediction schema

Mỗi line trong `predictions.jsonl`:

```json
{
  "sample_id": "...",
  "eval_index": 123,
  "model": "...",
  "provider": "...",
  "prompt_language": "vn",
  "split": "full_vqa",
  "answer_raw": "...",
  "predicted_answer": "A",
  "ground_truth": "A",
  "is_correct": true,
  "prompt_tokens": 1234,
  "completion_tokens": 200,
  "total_tokens": 1434,
  "input_cost_usd": 0.001,
  "output_cost_usd": 0.0005,
  "estimated_cost_usd": 0.0015,
  "latency_ms": 1234.5,
  "request_id": "...",
  "timestamp": "...",
  "generation_config": {
    "temperature": 0.0,
    "max_output_tokens": 1024
  }
}
```

Ground truth chỉ xuất hiện trong local prediction record sau inference; không được gửi trong request.

Raw provider response có thể lưu ở record phụ hoặc field tùy kích thước, nhưng phải bảo đảm đủ auditability.

---

# 11. Retry / error policy

Phân loại:

```text
timeout
rate_limit
server_error
network_error
invalid_request
provider_error
parse_error
unknown
```

Retry:

- exponential backoff
- jitter
- finite retry count

Mỗi lỗi lưu `errors.jsonl`.

Resume dựa trên `sample_id`.

Một sample chỉ được coi là completed khi có valid prediction record.

---

# 12. Notebook

Tạo:

`W4_01_VMMU_Frontier_API_Baseline.ipynb`

Phong cách tương tự `W3_02_VMMU_Evaluation_Qwen25VL32B_Baseline_FIXED.ipynb` và evaluator Qwen3 hiện có.

## Cell 1 — Title

```text
# W4.01 — VMMU Frontier API Baseline
```

Nêu:

- purpose
- scientific role
- provider/model
- no external tools
- full VMMU

## Cell 2 — Experiment contract

```text
Benchmark: VMMU
Samples: 2548
Input: Vietnamese prompt + original image
Tools: OFF
Temperature: 0
Output: MCQ choice
Manifest: locked
```

## Cell 3 — User config

Đây là cell chính người dùng cần chỉnh:

```python
MODEL_KEY = "gemini_candidate"
OUTPUT_DIR = "results/frontier/gemini_candidate"
RUN_MODE = "full"
TARGET_N = 2548
MAX_BUDGET_USD = 25.0
```

API key không nằm trong notebook.

## Cell 4 — Environment check

In:

- Python
- package versions
- benchmark path
- provider
- exact model ID
- API key `FOUND/MISSING`
- manifest path
- output dir

Không in secret.

## Cell 5 — Load manifest

Print:

```text
Manifest: ...
Samples: 2548
Unique IDs: 2548
```

Assert:

```python
len(df) == 2548
df["sample_id"].is_unique
```

## Cell 6 — Distribution audit

Show subject distribution trước khi run.

Mục đích là đảm bảo dataset distribution được biết rõ; không sử dụng first-N sequential samples làm benchmark estimate.

## Cell 7 — Runner initialization

Khởi tạo theo `MODEL_KEY` từ registry.

## Cell 8 — Smoke test

Chạy 1 sample thật và kiểm tra:

- HTTP success
- image accepted
- response non-empty
- answer extractable
- token usage available/unavailable
- estimated cost
- latency

Smoke test không ghi vào final prediction file.

## Cell 9 — Optional 20–30 sample pilot

Cho model/config chưa lock.

Show:

- accuracy
- valid rate
- latency
- token usage
- cost
- subject distribution

## Cell 10 — Final configuration lock

Lưu `run_config.yaml` với:

- provider
- exact model ID
- endpoint
- generation parameters
- benchmark
- manifest SHA/hash
- git commit hash nếu có
- pricing version
- timestamp

## Cell 11 — Full run

```python
evaluator.run_one_pass(
    target_count=2548,
    checkpoints=[100, 300, 500, 1000, 2548],
)
```

Checkpoint chỉ là progress monitoring.

## Cell 12 — Reload results

Đọc results từ disk, không re-inference.

## Cell 13 — Final metrics

Show:

- N
- accuracy
- 95% CI
- valid rate
- mean latency
- mean completion tokens
- throughput
- total estimated cost
- cost/sample

## Cell 14 — Subject analysis

7 domain:

- Math
- Physics
- Chemistry
- Biology
- Geography
- Driving
- IQ

## Cell 15 — Quality checks

Assert:

- expected 2548 unique IDs
- no duplicates
- no missing IDs
- answer extraction rate
- errors
- token availability
- cost availability

## Cell 16 — Presentation summary

Tạo:

`presentation_summary.json`

```json
{
  "model": "...",
  "provider": "...",
  "n": 2548,
  "accuracy": 0.0,
  "ci_95": "...",
  "valid_rate": 0.0,
  "avg_latency_ms": 0.0,
  "avg_completion_tokens": 0.0,
  "total_cost_usd": 0.0,
  "subject_accuracy": {}
}
```

---

# 13. Full-run safety gate

Trước khi chạy full 2,548, notebook phải print:

```text
=== FINAL RUN CONFIRMATION ===

Model:
Provider:
Benchmark:
Samples: 2548
Manifest:
Temperature:
Max output tokens:
Tools: OFF
Projected cost:
Budget:

Type RUN_FULL = YES to continue.
```

Config:

```python
AUTO_CONFIRM_FULL = False
```

Full run chỉ tiếp tục khi:

```python
RUN_FULL == "YES"
```

và projected cost <= budget.

---

# 14. Cost preflight

Bắt buộc có preflight trên 20–30 samples để đo **actual** input/output usage của provider trên ảnh VMMU.

Tính:

```text
mean input tokens
mean output tokens
cost/sample
projected cost/2548
```

Không dùng text-only token estimate để quyết định budget cho multimodal run.

Nếu projected cost > `MAX_BUDGET_USD`:

```python
raise RuntimeError(...)
```

---

# 15. Model comparison notebook

Tạo:

`W4_02_VMMU_Frontier_Comparison.ipynb`

Notebook này KHÔNG gọi API.

Đọc:

- Qwen3-VL-8B local
- Frontier A
- Frontier B nếu chạy
- published VMMU references

Produce:

- overall accuracy comparison
- domain comparison
- latency comparison
- token/cost comparison
- gap vs Qwen3-8B
- gap vs published references

Published values phải có:

```text
source = "VMMU paper"
```

Our values:

```text
source = "our experiment"
```

Không trộn provenance.

---

# 16. Stratified development set

Không dùng first-500 sequential samples làm diagnostic conclusion.

Nếu cần development subset, tạo:

`results/manifests/vmmu_stratified_dev_manifest.csv`

Stratify ít nhất theo:

- subject

Có thể thêm:

- evidence/question type
- image-required/text-sufficient nếu metadata phù hợp.

Manifest phải được khóa trước khi dùng cho prompt/model selection.

Full benchmark vẫn là 2,548.

---

# 17. Reproducibility metadata

Mỗi run lưu:

```text
exact provider
exact model ID
endpoint
version/snapshot nếu có
benchmark
split
manifest hash
prompt hash
temperature
reasoning setting
max output tokens
timeout
retry policy
pricing version
code git hash
timestamp
```

Đặc biệt:

`model alias != exact model ID`

Luôn lưu exact model ID.

---

# 18. Compatibility with existing infrastructure

KHÔNG fork:

```text
src/benchmark/vmmu_adapter.py
src/data/loader.py
src/evaluation/metrics.py
src/evaluation/scorer.py
```

Chỉ thêm/refactor tối thiểu:

```text
src/models/runners/api_runner.py
src/models/providers/
src/evaluation/evaluator_frontier_api.py
src/evaluation/cost.py
configs/frontier_models.yaml
notebooks/W4_01_VMMU_Frontier_API_Baseline.ipynb
notebooks/W4_02_VMMU_Frontier_Comparison.ipynb
```

Không làm hỏng baseline Qwen3-VL-8B.

---

# 19. Optional CLI

Nên hỗ trợ:

```bash
python -m src.evaluation.evaluator_frontier_api \
  --model-key gemini_candidate \
  --manifest results/manifests/vmmu_full_vqa_manifest.csv \
  --output results/frontier/gemini_candidate \
  --n 2548
```

Notebook gọi cùng module này thay vì copy logic.

---

# 20. Tests bắt buộc

## Unit tests

- config loading
- API key detection
- image encoding
- provider response normalization
- token extraction
- cost calculation
- retry
- answer extraction

## Integration test

1 real VMMU image:

```text
image + Vietnamese prompt
→ provider
→ normalized response
→ scorer
→ saved prediction
```

## Resume test

- run 5
- interrupt
- rerun
- no duplicate IDs

## Manifest test

- exact 2548 IDs match Qwen3 baseline manifest

---

# 21. Scientific constraints

Không được:

- đổi prompt sau khi full run bắt đầu;
- đổi model ID giữa chừng;
- đổi generation config giữa chừng;
- trộn provider trong một output folder;
- bật web search/external retrieval trong direct baseline;
- đưa answer/subject metadata vào prompt;
- cherry-pick favorable outputs;
- dùng sequential checkpoint làm full-benchmark estimate;
- dùng model alias không versioned mà không lưu exact ID.

---

# 22. Definition of done

Một frontier model hoàn thành benchmark khi có đủ:

- [ ] exact provider/model ID
- [ ] fixed manifest
- [ ] smoke test pass
- [ ] cost preflight pass
- [ ] full 2,548 evaluation
- [ ] no unexplained missing samples
- [ ] predictions.jsonl
- [ ] errors.jsonl
- [ ] metrics.json
- [ ] subject_accuracy.csv
- [ ] latency_summary.csv
- [ ] cost_summary.csv
- [ ] environment.json
- [ ] run_config.yaml
- [ ] presentation_summary.json
- [ ] reproducibility metadata

---

# 23. Expected user workflow

Sau khi coding xong:

### Bước 1

Set API key:

```bash
export GEMINI_API_KEY="..."
```

### Bước 2

Mở:

`W4_01_VMMU_Frontier_API_Baseline.ipynb`

### Bước 3

Chọn:

```python
MODEL_KEY = "gemini_candidate"
```

### Bước 4

Run All.

### Bước 5

Notebook tự:

```text
load config
→ validate manifest
→ smoke test
→ cost preflight
→ full 2548
→ resume if needed
→ calculate metrics
→ save all artifacts
```

Đổi provider/model chỉ bằng cách đổi `MODEL_KEY` sang entry khác trong registry.

---

# 24. Relation to thesis

Frontier API experiment phục vụ:

> Performance landscape + diagnostic control

không trực tiếp chứng minh ViEGA.

Primary research chain vẫn là:

```text
Qwen3-VL-8B
→ Diagnosis
→ Intervention
→ ViEGA
→ Grounding
→ Verification
→ Adaptive stopping
```

Frontier results dùng để trả lời:

> “How strong are current frontier systems on the same VMMU task?”

và kiểm tra xem failure pattern có còn tồn tại ngoài một open-source backbone hay không.

---

# 25. Coding priority

## P0 — bắt buộc

1. API runner abstraction.
2. Gemini adapter.
3. Config + secret handling.
4. Cost accounting.
5. Frontier evaluator.
6. W4_01 notebook.
7. Smoke/pilot/full-run protocol.
8. Outputs + reproducibility.

## P1

9. OpenAI adapter.
10. Generic OpenAI-compatible adapter.
11. Comparison notebook.
12. Stratified development manifest utility.

## P2

13. Batch API support.
14. Multi-provider concurrent execution.
15. Advanced cost dashboard.

Không implement P2 trước khi P0 end-to-end pass.

---

# 26. Acceptance test

Coding agent phải chứng minh:

```text
MODEL_KEY = "<one configured model>"

Run notebook

→ provider connection OK
→ smoke test OK
→ cost preflight OK
→ full 2548
→ resume safe
→ final accuracy
→ domain accuracy
→ latency
→ token usage
→ cost
→ reproducibility files
```

Sau đó đổi:

```python
MODEL_KEY = "another_configured_model"
```

và có thể chạy provider/model khác mà không sửa evaluator core.
