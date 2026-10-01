# Recovery & Local Re-run Plan — Qwen3-VL-8B-Thinking + Gemini 3.8 Flash
## Pre-Diagnosis Data Integrity Gate for ViEGA / VMMU

**Purpose:** repair all incomplete/null benchmark records before starting Failure Diagnosis.

**Target research model:** Qwen3-VL-8B-Thinking  
**Reference model:** Gemini 3.8 Flash  
**Benchmark:** VMMU, 2,548 questions  
**Current Qwen Thinking result:** ~65.1%  
**Current Gemini 3.8 Flash result:** ~91.13%

---

# 0. WHY THIS MUST HAPPEN BEFORE FAILURE DIAGNOSIS

Failure Diagnosis must operate on a **complete and clean baseline**.

The purpose of this recovery stage is deliberately narrow:

> **Make every affected benchmark record produce a valid final answer that the existing parser can read.**

At this stage we do **not** need to determine whether a null came from a server error, truncation, formatting issue, or model non-commitment. Those distinctions are not part of the research question of the recovery stage.

The recovery stage only asks:

```text
Can we obtain a valid final answer from the same model
for this specific benchmark sample?
```

Current known target set:

```text
Qwen3-VL-8B-Thinking: 62 null/problematic samples
Gemini 3.8 Flash:       1 null/problematic sample
```

These counts should still be confirmed automatically from the final prediction files before rerun, but **62 is the current Qwen recovery target**, not 6.

The original benchmark outputs remain untouched. Recovery is an isolated repair pass over only the affected sample IDs.

---
# 1. IMPORTANT CLARIFICATION ABOUT "OUT OF CONTEXT"

Do not use:

```text
"total tokens > context window"
```

as the automatic explanation.

There are three different quantities:

```text
input/context window
generated thinking tokens
visible candidate/final tokens
```

For Gemini 3.8 Flash, current Google documentation states:

- context window: 1,048,576 tokens;
- max output tokens: 65,536;
- thinking levels: low / medium / high.

Google also documents that `max_output_tokens` is a hard cap on **combined thinking + visible response tokens**. If the model reaches that cap while reasoning, the result can be incomplete/truncated/empty. Therefore a result around 17k tokens with `MAX_TOKENS` is consistent with an **output-generation cap**, not a model context-window overflow. citeturn170225search0turn170225search4

This distinction is critical.

---

# 2. RECOVERY GOAL

The recovery notebook must produce a parseable answer for each affected sample whenever the model can provide one under a controlled rerun.

For recovery, define success as:

```text
raw model output
      ↓
existing answer parser
      ↓
valid option / option set
```

A non-empty reasoning trace is **not** enough.
A long response is **not** enough.
A response that cannot be parsed into the benchmark answer format is **not** a successful recovery.

Target:

```text
Qwen Thinking: 62 cases
Gemini 3.8 Flash: 1 case
```

The full VMMU benchmark must not be rerun. Only these target sample IDs are rerun.

The recovery stage is complete when the recovered outputs have been parsed and can be merged into the benchmark prediction table without ambiguity.

---
# 3. TWO DIFFERENT RECOVERY PATHS

## Path A — Qwen Thinking

Run locally using:

```text
llama.cpp
Qwen3-VL-8B-Thinking-GGUF
```

This is appropriate for a small targeted rerun set because the model is open-weight.

Official Qwen GGUF artifacts currently include:

```text
Qwen3VL-8B-Thinking-Q4_K_M.gguf   ~5.03 GB
Qwen3VL-8B-Thinking-Q8_0.gguf     ~8.71 GB
mmproj-Qwen3VL-8B-Thinking-F16.gguf ~1.16 GB
mmproj-Qwen3VL-8B-Thinking-Q8_0.gguf ~752 MB
```

Qwen's official model page documents llama.cpp usage and Windows installation options. citeturn800507search0turn800507search2

## Path B — Gemini 3.8 Flash

Gemini 3.8 Flash is proprietary/API-based.

It cannot be reproduced locally with llama.cpp.

Therefore its affected sample(s) must be retried through the existing Gemini API adapter with corrected generation parameters.

Current official documentation says Gemini 3.8 Flash supports:

```text
1M context
64K max output
thinking: low / medium / high
```

and recommends using `thinking_level` rather than an unnecessarily small `max_output_tokens` when reducing cost/latency. citeturn170225search0turn170225search4

---

# 4. FILES / NOTEBOOK POLICY

Do NOT rewrite the full benchmark runner.

Create one of:

```text
W3_03_Recovery_Null_Cases.ipynb
```

or:

```text
append a clearly isolated recovery section/cell
```

Recommended:

```text
separate notebook
```

because:

- it prevents accidental changes to the frozen benchmark runner;
- it makes recovery reproducible;
- it isolates exceptional settings;
- it is easy to rerun only selected sample IDs.

The recovery notebook must import/reuse:

```text
same dataset adapter
same image preprocessing
same question formatting
same answer parser
same evaluator
same seed policy
```

used in the baseline benchmark wherever possible.

---

# 5. STEP 1 — DISCOVER ALL INCOMPLETE CASES AUTOMATICALLY

Before any rerun, load the original prediction files and build the recovery target list.

Find records where:

```text
parsed_answer == null
OR
raw_output == ""
OR
record is explicitly marked failed/incomplete
```

For the current experiment, the expected target set is:

```text
Qwen3-VL-8B-Thinking: 62
Gemini 3.8 Flash: 1
```

Create:

```text
recovery_targets.csv
```

Minimum schema:

```text
sample_id
model
original_status
original_finish_reason
raw_output
parsed_answer
ground_truth
image_path
```

The `ground_truth` column is for **post-inference evaluation only**. Never send it to the model during recovery.

No failure-cause taxonomy is needed here.

---
# 6. STEP 2 — PREPARE THE RECOVERY SET

Do **not** spend time classifying why each null happened.

For each target sample, only preserve enough metadata to reproduce and audit the rerun:

```text
sample_id
model
original raw output
original parsed answer
original finish reason
original request configuration (when available)
```

The recovery notebook should then run the same sample through a controlled sequence of prompts/configurations until a parseable answer is obtained or the fixed retry budget is exhausted.

The only decision during recovery is:

```text
Did the existing parser obtain a valid final answer?
```

This keeps recovery separate from Failure Diagnosis.

---
# 7. GEMINI 3.8 FLASH RECOVERY

## 7.1 Problem

The observed case has:

```text
finish_reason = MAX_TOKENS
prompt tokens ~1.1k
candidate tokens ~655
total usage ~17.5k
```

The key issue is that `max_output_tokens` includes thinking + visible output.

Therefore:

```text
16k budget
```

may be insufficient for the model's internal reasoning on that sample.

The API currently permits:

```text
max_output_tokens <= 65,536
```

for Gemini 3.8 Flash. citeturn170225search0

## 7.2 Recovery policy

For ONLY the affected sample(s):

### Attempt 1

```text
thinking_level = medium
max_output_tokens = 32768
```

### Attempt 2

If incomplete:

```text
thinking_level = high
max_output_tokens = 65536
```

### Attempt 3

If still incomplete:

```text
thinking_level = medium
max_output_tokens = 65536
```

Do not use arbitrary temperature/top-p settings that differ from the frozen benchmark unless required by the current SDK/API.

Gemini 3 generation docs currently instruct users to use `thinking_level` rather than the deprecated `thinking_budget` for recent models. citeturn170225search1

## 7.3 If still incomplete

Record:

```text
technical_failure = true
recovery_status = unresolved
```

Do NOT endlessly retry.

The point is to repair the benchmark record, not optimize one sample indefinitely.

---

# 8. QWEN 8B THINKING LOCAL INSTALLATION

## 8.1 Recommended environment

Use:

```text
Windows
  |
  v
WSL2
  |
  v
Ubuntu
  |
  v
NVIDIA CUDA
  |
  v
llama.cpp
```

This follows the existing development preference for Linux/WSL.

If Windows has a working native `llama.cpp` CUDA binary, native Windows can also be used.

---

# 9. CHECK HARDWARE FIRST

Run:

```bash
nvidia-smi
```

Record:

```text
GPU model
VRAM
driver version
CUDA version
```

Recommended baseline for comfortable Qwen Thinking recovery:

```text
>= 12 GB VRAM
```

16 GB+ is preferable for larger context/budget combinations.

If the local machine has less VRAM, first test Q4_K_M with conservative context.

Do not assume that the instance settings from the 2×3090/48GB environment can be copied directly to a personal machine.

---

# 10. INSTALL LLAMA.CPP

## Option A — Windows package

Official llama.cpp documentation currently provides:

```powershell
winget install llama.cpp
```

citeturn800507search3

## Option B — conda-forge

```bash
conda create -n qwen-vlm python=3.11 -y
conda activate qwen-vlm

conda install -c conda-forge llama.cpp
```

llama.cpp documents conda-forge builds for Windows/Linux/macOS, including CUDA-capable distributions. citeturn800507search3

## Option C — build from source in WSL

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release
```

Official llama.cpp build instructions use `-DGGML_CUDA=ON` for CUDA builds. citeturn800507search7

Verify:

```bash
./build/bin/llama-server --version
```

or, with an installed binary:

```bash
llama-server --version
```

The installed binary MUST have CUDA support.

---

# 11. DOWNLOAD QWEN 3 VL 8B THINKING

Use the official Qwen GGUF repository:

```text
Qwen/Qwen3-VL-8B-Thinking-GGUF
```

Recommended recovery weights:

```text
Qwen3VL-8B-Thinking-Q4_K_M.gguf
mmproj-Qwen3VL-8B-Thinking-F16.gguf
```

The official repository currently provides those files and documents llama.cpp usage. citeturn800507search0turn800507search2

Create:

```text
models/
└── qwen3-vl-8b-thinking/
    ├── Qwen3VL-8B-Thinking-Q4_K_M.gguf
    └── mmproj-Qwen3VL-8B-Thinking-F16.gguf
```

Do not download random third-party quantizations unless there is a specific reason.

---

# 12. INITIAL QWEN SERVER

Start conservative first.

```bash
llama-server \
  -m models/qwen3-vl-8b-thinking/Qwen3VL-8B-Thinking-Q4_K_M.gguf \
  --mmproj models/qwen3-vl-8b-thinking/mmproj-Qwen3VL-8B-Thinking-F16.gguf \
  -ngl 999 \
  --ctx-size 32768 \
  --parallel 1 \
  --host 127.0.0.1 \
  --port 8080
```

Why:

```text
parallel = 1
```

First, because a 32K total context with multiple parallel slots can divide available context between slots and produce accidental truncation.

Do NOT start with:

```text
--parallel 2
```

during recovery.

Only increase parallelism after the single-slot configuration is proven stable.

---

# 13. QWEN CACHE POLICY

For baseline fidelity, first use the safer/default KV precision supported by the installed build.

If VRAM becomes the limiting factor, test:

```text
--cache-type-k q8_0
--cache-type-v q8_0
```

before moving to more aggressive KV quantization.

Do not change multiple memory-related parameters simultaneously during recovery.

The recovery goal is:

```text
stable + sufficiently large context
```

not maximum tokens/sec.

---

# 14. QWEN REQUEST CONFIGURATION

The recovery notebook must explicitly log:

```text
model
ctx_size
max_tokens
temperature
seed
thinking_budget if supported by current wrapper
prompt token count
completion token count
finish reason
```

Important:

```text
max_tokens
```

inside the OpenAI-compatible request is NOT automatically equivalent to the server's context size.

Therefore both must be recorded.

Start with:

```text
max_tokens = 16384
```

for ordinary recovery.

For known long-thinking failures:

```text
max_tokens = 24576
```

then:

```text
max_tokens = 32768
```

if necessary and if the personal hardware remains stable.

Do NOT jump directly to 64K without checking memory.

---

# 15. QWEN RECOVERY PROMPT POLICY

For all **62 Qwen null cases**, preserve the original benchmark prompt as the primary recovery prompt.

The recovery logic is:

```text
Prompt A
= frozen benchmark prompt
```

If that still does not produce a parseable answer, use a minimal format/commitment instruction that does not reveal the ground truth:

```text
After completing your reasoning, select one of the
displayed answer options and output the final option.
```

This is a recovery instruction, not a reasoning intervention. It exists only to force the model to emit the answer in a form that the existing parser can consume.

Record:

```text
recovery_prompt_variant
```

Do not reveal:

```text
correct answer
answer key
ground-truth label
```

Do not change the prompt for samples that already have valid baseline outputs.

---
# 16. QWEN RECOVERY REQUEST STRATEGY

Run the **62 target cases only**.

For each sample:

### Attempt 1 — Frozen baseline request

```text
same benchmark prompt
same image
same answer format
controlled local server
parallel = 1
adequate context
```

Then immediately run the **existing parser**.

```text
if parsed_answer is valid:
    SUCCESS
    stop
```

### Attempt 2 — Minimal final-answer instruction

If Attempt 1 is not parseable:

```text
same benchmark prompt
+
minimal instruction to select and output one displayed option
```

Then parse again.

```text
if parsed_answer is valid:
    SUCCESS
    stop
```

### Attempt 3 — More output budget / controlled server adjustment

If still not parseable, increase the output allowance and/or adjust the local server only within the validated hardware limits.

Then parse again.

```text
if parsed_answer is valid:
    SUCCESS
    stop
else:
    UNRESOLVED
```

Use a strict maximum of **3 attempts per sample**.

The important metric is not whether the model generated more text. It is whether the final output becomes parseable.

---
# 17. THE 62 QWEN NULL CASES

The current recovery target is:

```text
62 Qwen3-VL-8B-Thinking samples
```

All 62 are treated uniformly during recovery.

We do **not** need to label them as:

```text
server error
truncation
format failure
parser failure
non-commitment
etc.
```

unless such information is useful for debugging the local runner. It is not a required research output of this stage.

For the thesis, the recovery record only needs to establish:

```text
original output was not parseable
        ↓
controlled rerun
        ↓
parseable answer obtained / not obtained
```

This is sufficient for the purpose of obtaining a clean benchmark baseline before diagnosis.

---
# 18. PRESERVE ORIGINAL RECORDS

Before recovery:

```text
predictions.jsonl
```

must be backed up:

```text
predictions.jsonl.before_recovery
```

The notebook must write a separate:

```text
recovery_predictions.jsonl
```

FIRST.

Only after manual/automated verification should a final merged file be generated.

Recommended:

```text
predictions.jsonl
recovery_predictions.jsonl
predictions.recovered.jsonl
```

Never destroy the original baseline.

---

# 19. MERGE POLICY

For every recovery target:

```text
sample_id unique
```

Replace only the affected record in the final merged output.

Preserve:

```text
original_prediction
recovered_prediction
recovery_method
recovery_attempt
recovery_config
```

Example:

```json
{
  "sample_id": "...",
  "original_status": "null",
  "recovered_status": "valid",
  "original_answer": null,
  "recovered_answer": "C",
  "recovery_method": "local_llama_cpp",
  "recovery_attempt": 1
}
```

This provenance is important for thesis reproducibility.

---

# 20. GEMINI RECOVERY PROVENANCE

For the Gemini case:

```json
{
  "sample_id": "...",
  "original_finish_reason": "MAX_TOKENS",
  "recovery_finish_reason": "STOP",
  "original_output_tokens": "...",
  "recovery_output_tokens": "...",
  "thinking_level": "medium",
  "max_output_tokens": 32768,
  "recovery_status": "valid"
}
```

Do not silently substitute it into the original benchmark file without preserving this information.

---

# 21. ACCEPTANCE CRITERIA

The recovery stage is complete when:

```text
1. The 62 Qwen target sample IDs have been rerun.
2. The affected Gemini sample has been rerun.
3. Every recovered output has been processed by the existing answer parser.
4. Every successful recovery has a valid parsed option / option set.
5. No ground-truth answer was provided to the model.
6. Original benchmark outputs remain archived and unchanged.
7. Recovery provenance is recorded for each target.
8. The merged prediction file contains one record per VMMU sample.
9. Final accuracy is recomputed after the merge.
```

A recovery is successful only when the parser returns a valid benchmark answer.

---
# 22. IMPORTANT: DO NOT CHANGE THE BASELINE SCORE RETROACTIVELY WITHOUT REPORTING IT

There are two numbers:

```text
Original benchmark:
~65.1%
```

and:

```text
Recovered-clean benchmark:
new accuracy after resolving technical/incomplete cases
```

The original score must remain reproducible.

If recovery changes the score:

```text
report both
```

and state explicitly why.

The cleaned score becomes the **final baseline for downstream diagnosis** only after the recovery protocol is frozen.

---

# 23. WHAT HAPPENS IF A QWEN CASE STILL DOES NOT PARSE

If one of the 62 cases is still not parseable after the fixed 3-attempt recovery sequence:

```text
recovery_status = unresolved
parsed_answer = null
```

Do not invent an answer.
Do not use the ground truth.
Do not manually choose an option because it appears obvious.

Keep the original and all recovery outputs for audit.

For the clean baseline, an unresolved case is **not counted as a model-correct/model-wrong prediction** until a policy is explicitly fixed. It is reported separately as an unresolved recovery case.

The normal target remains:

```text
62 / 62 Qwen cases recovered to a parseable answer
```

---
# 24. DO NOT USE GROUND TRUTH DURING RECOVERY

The recovery prompt must never contain:

```text
correct answer = ...
```

The GT is used only by the evaluator after inference.

The only acceptable extra instruction is format/commitment related, e.g.:

```text
select one displayed option
```

---

# 25. LOCAL RE-RUN NOTE FOR THE TARGETED SUBSET

The user intends to move a small targeted rerun set to a personal machine rather than rent another GPU instance.

This is appropriate **only after checking local hardware**.

The local run is not a replacement for the full original benchmark environment.

It is a controlled recovery operation for a small target set.

Recommended:

```text
one local llama.cpp server
parallel = 1
adequate ctx
explicit max_tokens
strict retry limit
```

This is scientifically cleaner than rebuilding the entire cloud benchmark environment.

---

# 26. TOOL/AGENT IMPLEMENTATION REQUIREMENT

Build exactly one recovery notebook:

```text
W3_03_Recovery_Null_Cases.ipynb
```

Sections:

```text
1. Load experiment config
2. Discover null/failed cases
3. Print recovery targets
4. Qwen local health check
5. Qwen server configuration
6. Qwen targeted rerun
7. Gemini targeted rerun
8. Parse + evaluate recovered outputs
9. Merge with original predictions
10. Verify no duplicate sample IDs
11. Recompute accuracy
12. Export clean baseline
```

Do not touch the original benchmark notebook except to reuse imports/configs where safe.

---

# 27. QWEN LOCAL HEALTH-CHECK CELL

Before inference:

```text
[ ] nvidia-smi works
[ ] llama-server --version works
[ ] CUDA build confirmed
[ ] model file exists
[ ] mmproj exists
[ ] server starts
[ ] health endpoint responds
[ ] one known-good sample gives a valid answer
[ ] context is actually configured to intended value
[ ] finish_reason and token usage are logged
```

Only then run the target failures.

---

# 28. GEMINI HEALTH-CHECK CELL

Before recovery:

```text
[ ] model ID confirmed: gemini-3.8-flash
[ ] current SDK/API accepts thinking_level
[ ] max_output_tokens >= 32768
[ ] prompt unchanged
[ ] no deprecated thinking_budget parameter
[ ] finish reason logged
[ ] usage metadata logged
```

Google's current migration guidance for Gemini 3.8 Flash specifically calls for the model ID `gemini-3.8-flash`, `thinking_level`, and removal of deprecated sampling parameters such as temperature/top-p/top-k for recent Gemini 3 usage. citeturn170225search1

---

# 29. EXPECTED RECOVERY REPORT

At the end, report the recovery in terms of **parseability**, not failure causes.

```text
Recovery Summary
================

Total benchmark samples: 2548

Original valid predictions:
    correct: ...
    wrong:   ...

Recovery targets:
    Qwen Thinking: 62
    Gemini 3.8 Flash: 1

Recovered to valid parsed answer:
    Qwen Thinking: ... / 62
    Gemini 3.8 Flash: ... / 1

Still unresolved:
    ...

Clean final baseline:
    accuracy: ...
```

Also produce:

```text
recovery_cases.csv
```

with:

```text
sample_id
model
original_status
recovery_status
attempts
recovery_prompt_variant
recovery_config
finish_reason
original_answer
recovered_answer
final_answer
```

No `failure_type` column is required.

If a technical note is useful for debugging, store it as an optional field such as:

```text
recovery_note
```

but this is not part of the thesis diagnosis taxonomy.

---
# 30. EXIT GATE — START FAILURE DIAGNOSIS ONLY AFTER THIS

Failure Diagnosis begins only after the recovery output has been parsed and merged.

```text
Original predictions
        +
Recovered predictions for 62 Qwen + 1 Gemini cases
        ↓
existing parser
        ↓
clean prediction table
        ↓
recompute baseline accuracy
        ↓
Failure Diagnosis
```

For the downstream diagnosis population, use the **clean Qwen Thinking baseline**:

```text
valid correct cases
valid wrong cases
```

Any unresolved recovery cases, if they remain, are kept outside the primary reasoning-failure analysis and reported separately.

Then proceed to:

```text
Qwen failures
   ↓
automated diagnostic probes
   ↓
human gold
   ↓
counterfactual validation
   ↓
Failure → Capability → Intervention
   ↓
ViEGA
```

---
# 31. FINAL RESEARCH PRINCIPLE

The recovery stage is **not** a diagnosis experiment.

Its job is simply to repair incomplete benchmark records so that the downstream study operates on valid model outputs.

Therefore the recovery question is:

```text
Can the model produce a final answer that
the benchmark parser can read?
```

not:

```text
Why did the original request become null?
```

The latter can be investigated later only if it becomes scientifically useful. It is not necessary for the current pipeline.

The research pipeline is therefore:

```text
RECOVERY
  ↓
valid parseable baseline
  ↓
DIAGNOSIS
  ↓
capability gap
  ↓
minimum intervention
  ↓
ViEGA
```

This keeps the recovery operation simple, reproducible, and directly aligned with the next experimental stage.

---
# 32. Sources used for current implementation details

- Official Qwen3-VL-8B-Thinking GGUF repository: model files and llama.cpp usage. citeturn800507search0turn800507search2
- Official llama.cpp installation documentation: Windows/conda installation. citeturn800507search3
- Official llama.cpp build documentation: CUDA build. citeturn800507search7
- Official Gemini 3.8 Flash model documentation: 1M input context, 65,536 output limit, thinking levels. citeturn170225search0
- Official Gemini thinking documentation: `max_output_tokens` includes thinking tokens and can produce truncated/incomplete output when reached. citeturn170225search4
- Official Gemini 3.8 Flash migration guidance: current model ID and `thinking_level` usage. citeturn170225search1
