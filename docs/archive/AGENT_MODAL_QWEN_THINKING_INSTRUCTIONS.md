# AGENT INSTRUCTION — Qwen3-VL-8B-Thinking via Modal

## Mục tiêu

Tự động khảo sát workspace VMMU hiện tại, tìm đúng pipeline Qwen/llama.cpp đang dùng, tạo một wrapper Modal riêng để chạy Qwen3-VL-8B-Thinking trên GPU cloud, và đưa toàn bộ output/results cần thiết trở lại đúng workspace local.

Agent KHÔNG được phá hoặc sửa pipeline baseline hiện tại.

Ưu tiên:
1. Reuse code hiện có.
2. Giữ nguyên input contract, prompt template và output format hiện tại.
3. Chỉ thay backend compute từ local GPU/CPU sang Modal GPU.
4. Kết quả cuối cùng phải nằm ở máy local.
5. Bắt đầu bằng pilot nhỏ trước khi full benchmark.

---

# 1. BẮT BUỘC SCAN WORKSPACE TRƯỚC

Không được hỏi người dùng đường dẫn nếu có thể tự tìm.

Hãy scan từ thư mục project hiện tại và xác định:

- root project
- git root nếu có
- manifest VMMU
- thư mục image/data
- script inference Qwen hiện tại
- script khởi động llama-server
- script/client gọi llama-server
- scorer/evaluator hiện tại
- config/model config
- thư mục results/predictions/logs
- requirements/pyproject/environment
- bất kỳ script nào có:
  - llama-server
  - llama.cpp
  - Qwen3-VL
  - Qwen2.5-VL
  - VMMU
  - predictions.jsonl
  - scorer
  - manifest

Các lệnh được phép sử dụng:

- pwd
- git rev-parse --show-toplevel
- find
- rg
- grep
- ls
- tree nếu có
- python để đọc metadata/file structure

Không được đọc toàn bộ dataset/image nếu chỉ cần xác định structure.

---

# 2. LẬP INVENTORY

Sau khi scan, tạo inventory nội bộ dạng:

PROJECT_ROOT=
MANIFEST=
IMAGE_ROOT=
INFERENCE_SCRIPT=
LLAMA_SERVER_COMMAND=
CLIENT_SCRIPT=
SCORER=
RESULTS_ROOT=
MODEL_CONFIG=
DEPENDENCY_FILE=

Ngoài ra xác định:

- model hiện tại
- quantization hiện tại
- context size
- max tokens
- temperature
- GPU layers
- flash attention
- multimodal image format
- prompt template
- resume mechanism
- output JSONL schema

Nếu có nhiều candidate, chọn file đang thực sự được pipeline hiện tại sử dụng dựa trên references/imports/commands, không chọn theo tên file một cách mù quáng.

---

# 3. KHÔNG THAY ĐỔI BASELINE

Tuyệt đối không:

- sửa scorer hiện tại
- sửa manifest hiện tại
- đổi answer extraction
- đổi prompt baseline
- đổi input preprocessing
- đổi output schema của baseline
- overwrite predictions cũ
- overwrite results cũ
- đổi model baseline

Mọi file mới phải có tên riêng, ví dụ:

modal_qwen_thinking.py

hoặc:

scripts/modal_qwen_thinking.py

Các output mới phải vào thư mục riêng:

results/qwen3-vl-8b-thinking-modal/

Không ghi đè:

results/qwen3-vl-8b-instruct/

---

# 4. XÁC ĐỊNH BACKEND HIỆN TẠI

Mục tiêu là hiểu chính xác pipeline hiện tại:

Local runner
→ llama-server
→ Qwen
→ predictions
→ scorer

Nếu hiện tại đang sử dụng llama.cpp/llama-server:

PHẢI duy trì llama-server.

Modal chỉ thay môi trường compute:

Local:
runner → localhost llama-server → model

Modal:
runner → localhost llama-server → model

Không được chuyển sang Transformers/vLLM/API model khác nếu mục tiêu là controlled experiment.

---

# 5. MODAL ARCHITECTURE

Tạo wrapper:

Local workspace
        |
        | selected code/data
        v
Modal GPU container
        |
        +-- llama-server
        |     |
        |     +-- Qwen3-VL-8B-Thinking
        |
        +-- Python runner/client
        |
        +-- temporary/persistent output
        |
        v
predictions.jsonl
        |
        | automatic download
        v
Local workspace
        |
        v
existing scorer

Không upload toàn bộ workspace một cách mặc định.

Chỉ đưa các file/thư mục thực sự cần thiết:

- manifest
- image directory
- inference/client code cần thiết
- config cần thiết

Không upload:

- .git
- venv
- __pycache__
- old results
- checkpoints không liên quan
- slides
- docs
- secrets
- API keys
- credentials

---

# 6. MODEL

Mục tiêu:

Qwen3-VL-8B-Thinking

Ưu tiên chạy GGUF qua llama.cpp.

Nếu workspace đã có convention về Hugging Face/GGUF, reuse convention đó.

Nếu cần chọn quantization để pilot:

Ưu tiên Q4_K_M.

Không tự ý dùng model khác.

Model phải được cache/persist ở cloud nếu Modal Volume được dùng.

Không download lại model mỗi invocation nếu có thể tránh.

---

# 7. GPU

Ưu tiên:

L4

Sau đó nếu không fit hoặc tốc độ không đủ:

A10

Sau đó mới cân nhắc A100.

Không thuê H100/A100 chỉ để pilot 20–100 mẫu nếu L4 đủ.

GPU phải được khai báo trực tiếp trong Modal function.

Ví dụ:

@app.function(gpu="L4", ...)

Nhưng hãy dùng API syntax tương thích với version Modal đang cài.

---

# 8. MODAL STORAGE

Thiết kế 2 lớp storage:

A. Temporary runtime

Dùng cho container đang chạy.

B. Persistent Modal Volume

Dùng nếu cần giữ:

- downloaded model
- dataset cache
- intermediate results
- checkpoints/logs

Volume path nên rõ ràng, ví dụ:

/models
/data
/results

Không lưu API secrets trong volume.

---

# 9. LOCAL RESULT SYNC — BẮT BUỘC

Người dùng yêu cầu:

"Mọi results phải tự lưu về đúng workspace local."

Do đó wrapper phải tự động copy/download:

predictions.jsonl

và các metadata/log cần thiết về:

<PROJECT_ROOT>/results/qwen3-vl-8b-thinking-modal/

Ví dụ:

results/
└── qwen3-vl-8b-thinking-modal/
    ├── predictions.jsonl
    ├── run_metadata.json
    ├── summary.json
    └── logs/
        └── llama_server.log

Không được yêu cầu người dùng tự mò file trong Modal dashboard.

Nếu Modal runtime/file API không tự push trực tiếp được, script phải:

1. hoàn tất remote run
2. lấy file remote về local
3. verify local file tồn tại
4. print absolute local paths

---

# 10. DATA TRANSFER

Không nên upload 2,548 image mỗi lần chạy nếu có thể tránh.

Thiết kế:

FIRST RUN:
Local dataset
→ Modal Volume

SUBSEQUENT RUNS:
Modal Volume
→ inference

Tuy nhiên pilot đầu tiên có thể dùng local mount/copy nếu đó là cách đơn giản và ổn định hơn.

Agent phải lựa chọn cách ít rủi ro nhất.

---

# 11. INPUT CONTRACT

Đây là controlled experiment.

Phải giữ nguyên:

- image
- question
- options
- language
- prompt
- system instruction
- answer format

Chỉ thay:

Qwen3-VL-8B-Instruct

thành

Qwen3-VL-8B-Thinking

và compute environment.

Không được accidentally thêm:
- ground truth
- sample_id
- subject
- answer key
- extra explanations
- manually crafted hints

---

# 12. OUTPUT SCHEMA

Nếu existing runner có output schema, REUSE nó.

Nếu không thể reuse trực tiếp, output record mới ít nhất phải có:

{
  "sample_id": "...",
  "image_path": "...",
  "prompt": "...",
  "model": "Qwen3-VL-8B-Thinking",
  "raw_output": "...",
  "finish_reason": "...",
  "latency_ms": ...,
  "usage": {...},
  "status": "ok/error"
}

Raw output phải luôn được lưu.

Không chỉ lưu extracted answer.

Lý do:
- scorer có thể thay đổi
- parser có thể được audit
- reasoning/failure analysis cần raw response
- experiment phải re-score được offline

---

# 13. RESUME

Pilot/full benchmark phải hỗ trợ resume.

Nếu:

20 samples đã chạy

và job chết ở sample 17:

rerun không được chạy lại 1–16 nếu predictions đã tồn tại và valid.

Nhưng resume logic không được làm thay đổi scoring.

---

# 14. PILOT FIRST

KHÔNG chạy full 2,548 ngay.

Tạo commands:

modal run ... --limit 10

modal run ... --limit 20

modal run ... --limit 50

modal run ... --limit 100

modal run ... --limit 2548

Pilot đầu tiên:

20 samples.

Mục tiêu kiểm tra:

- model loads
- llama-server starts
- image input works
- prompt works
- Thinking output works
- GPU is actually used
- latency reasonable
- raw output saved
- local result sync works
- scorer can read predictions

Chỉ khi 20 samples pass mới chạy 50/100.

---

# 15. PRE-FLIGHT VALIDATION

Trước khi inference:

1. Check `nvidia-smi`.
2. Check CUDA.
3. Check llama-server executable.
4. Start llama-server.
5. Poll `/health`.
6. Check model loaded.
7. Run ONE known VMMU sample.
8. Check response.
9. Check output file.
10. Download output locally.
11. Run existing scorer on that one output if possible.

Nếu một bước fail, STOP và fix trước.

---

# 16. GPU-OFFLOAD VALIDATION

Log phải cho phép xác nhận:

- GPU model
- VRAM
- GPU layers
- whether layers are offloaded
- flash attention status if enabled
- context size
- quantization
- model loading time

Không được claim "full GPU" chỉ vì có GPU.

Trong log phải kiểm tra actual offload.

---

# 17. PERFORMANCE LOGGING

Mỗi sample hoặc batch phải lưu:

- latency_ms
- prompt tokens nếu llama-server cung cấp
- completion tokens nếu có
- total tokens nếu có
- finish_reason

Cuối run tính:

- average latency
- p50
- p95
- average generation tokens
- error count
- valid rate
- throughput nếu đo được

---

# 18. ERROR HANDLING

Phân biệt rõ:

A. Model error

B. Server error

C. HTTP error

D. Timeout

E. Invalid output

F. Parser error

G. Infrastructure error

Không đánh dấu infrastructure failure thành model wrong answer.

Nếu request fail:

retry có giới hạn.

Ví dụ:

3 retries.

Sau đó ghi:

status="error"

và tiếp tục sample kế tiếp nếu safe.

---

# 19. COST CONTROL

Agent phải hỗ trợ dry-run/pilot.

Không được tự động chạy 2,548 mẫu.

Không được tự động tạo nhiều GPU instances.

Không được tự động retry vô hạn.

Không được tự động chạy full nếu pilot chưa được user xác nhận.

---

# 20. SCORING

Sau khi predictions được download về local:

KHÔNG viết scorer mới nếu scorer hiện tại đã dùng được.

Hãy gọi scorer hiện tại.

Mục tiêu controlled comparison:

Qwen Instruct predictions
vs
Qwen Thinking predictions

cùng scorer.

Output cần có:

- accuracy
- valid rate
- per-domain accuracy
- answer distribution
- latency
- tokens
- failure overlap

---

# 21. DIAGNOSTIC OUTPUT

Sau khi có Thinking results, tạo thêm:

results/qwen3-vl-8b-thinking-modal/
    thinking_predictions.jsonl
    thinking_summary.json

Và nếu có Qwen Instruct predictions đã tồn tại:

error_analysis/
    qwen_instruct_vs_thinking.csv

Các cột nên gồm:

sample_id
domain
ground_truth
qwen_instruct_answer
qwen_thinking_answer
instruct_correct
thinking_correct

Đặc biệt tạo các nhóm:

- both wrong
- instruct wrong → thinking correct
- instruct correct → thinking wrong
- both correct

---

# 22. QUAN TRỌNG: SHARED FAILURES

Nếu pipeline hiện tại đã có:

both_wrong_hard_samples.csv

thì agent phải có khả năng chạy subset 162 shared failures trước.

Đây là experiment ưu tiên.

Command cần hỗ trợ input subset/list.

Ví dụ:

--subset results/error_analysis/both_wrong_hard_samples.csv

Mục tiêu:

Qwen Instruct wrong
+
Gemini wrong
→ Qwen Thinking?

Đây là test trực tiếp cho hypothesis:

"Reasoning capability may recover a fraction of shared failures."

---

# 23. KHÔNG ĐƯỢC OVERINTERPRET

Agent chỉ được report raw findings.

Ví dụ:

"Thinking corrected 31/162 shared failures."

Không tự kết luận:

"Therefore reasoning is the bottleneck."

Chỉ được viết:

"This result is consistent with the hypothesis that reasoning capability contributes to a subset of shared failures."

Causal attribution cần diagnostic controls.

---

# 24. FILES TO CREATE

Tối thiểu:

1. modal_qwen_thinking.py

2. README_MODAL_QWEN_THINKING.md

Nếu cần:

3. scripts/run_modal_qwen_thinking.ps1

4. scripts/run_modal_qwen_thinking.sh

5. results/qwen3-vl-8b-thinking-modal/

Không sửa baseline files nếu không cần.

---

# 25. CLI UX

Thiết kế command đơn giản:

Pilot:

python / hoặc modal run:
    --limit 20

Diagnostic subset:

    --subset both_wrong_hard_samples.csv

Full:

    --limit 2548

Các option nên có:

--limit
--offset
--subset
--max-tokens
--gpu
--output-dir
--resume

Default:

--limit 20
--gpu L4
--resume true

---

# 26. AUTOMATIC LOCAL PATH DISCOVERY

Agent không được hardcode:

C:\Users\...
/home/...
/mnt/...

trừ khi đó là path phát hiện được.

Phải resolve:

PROJECT_ROOT

từ script location hoặc git root.

Từ đó xây:

RESULTS_DIR =
PROJECT_ROOT / "results" / "qwen3-vl-8b-thinking-modal"

Nếu existing project có naming convention tốt hơn, reuse convention đó.

---

# 27. FINAL VALIDATION CHECKLIST

Trước khi báo "DONE", agent phải kiểm tra:

[ ] Project root xác định đúng.

[ ] Existing Qwen pipeline được phát hiện.

[ ] Existing llama-server command được phát hiện.

[ ] Existing scorer được phát hiện.

[ ] Manifest đúng.

[ ] Image root đúng.

[ ] Modal script chạy syntax/import check.

[ ] Modal authentication available hoặc báo rõ cần `modal setup`.

[ ] L4 function config hợp lệ.

[ ] llama-server chạy trong Modal.

[ ] Qwen3-VL-8B-Thinking loaded.

[ ] GPU offload verified.

[ ] 1 sample end-to-end PASS.

[ ] 20-sample pilot PASS.

[ ] Predictions tồn tại remote.

[ ] Predictions được tải về local.

[ ] Local output path được in bằng absolute path.

[ ] Existing scorer đọc được predictions.

[ ] Không file baseline nào bị overwrite.

[ ] Run metadata được lưu.

---

# 28. FINAL REPORT TO USER

Sau khi hoàn thành, agent phải báo cáo chính xác:

Project root:
...

Detected baseline:
...

Detected llama-server:
...

Modal script:
...

Remote GPU:
...

Model:
...

Quantization:
...

Pilot samples:
...

Successful:
...

Failed:
...

Local predictions:
...

Local logs:
...

Local summary:
...

Scorer result:
...

Latency:
...

GPU utilization/offload:
...

Nếu chưa chạy được, KHÔNG nói "done".

Phải nói chính xác bước nào fail và command/log liên quan.

---

# 29. PHILOSOPHY

Đây là một controlled experiment.

Mục tiêu không phải:
"Modal hóa toàn bộ project."

Mục tiêu là:

"Giữ nguyên VMMU protocol + prompt + scorer + output semantics, chỉ thay compute backend và backbone từ Qwen3-VL-8B-Instruct sang Qwen3-VL-8B-Thinking."

Sau experiment:

Qwen Instruct
    ↓
baseline

Qwen Thinking
    ↓
reasoning control

Cùng benchmark
    +
Cùng evaluator
    +
Cùng input contract

→ so sánh công bằng.

Sau đó mới quyết định có chạy full benchmark, Gemini 3.1 Pro hay chuyển sang phase ViEGA.

---

# 30. KẾT QUẢ KỲ VỌNG

Artifact cuối cùng phải cho phép người dùng làm:

1. `modal run ... --limit 20`
2. Model tự tải/cache trên Modal.
3. llama-server tự khởi động trong Modal.
4. VMMU subset tự chạy.
5. predictions tự lưu cloud runtime/Volume.
6. predictions tự download về local.
7. local scorer hiện tại chấm kết quả.
8. error-analysis script tạo Instruct vs Thinking matrix.
9. Không cần thao tác thủ công trong Modal dashboard.

Nếu có bất kỳ bước nào cần user thao tác thủ công, agent phải ghi rõ lý do và giữ nó ở mức tối thiểu.
