# W3.02 FULL VMMU BASELINE — ONE-PASS RUN + CHECKPOINT ANALYSIS

## Objective

Because real Qwen3-VL-8B-Instruct inference through the local `llama-server` is already working and the observed inference speed is fast, do NOT repeatedly rerun the same prefixes:

```text
5 → 20 → 50 → 100 → 300
```

Instead:

```text
ONE REAL RUN
VMMU full_vqa
2,548 samples
        ↓
append predictions incrementally
        ↓
derive checkpoints offline
5 / 20 / 50 / 100 / 300 / 500 / 1000 / 2548
```

This is the preferred execution design for the baseline experiment.

---

# 1. Scientific goal

Primary result:

> A reproducible zero-shot Qwen3-VL-8B-Instruct baseline on the complete VMMU `full_vqa` benchmark.

The experiment must report:

- Accuracy
- Valid Answer Rate
- Invalid Answer Rate
- Per-subject Accuracy
- Ground-truth vs prediction distribution
- Prompt tokens
- Completion tokens
- Total tokens
- Average latency
- Throughput
- Failure cases

Do NOT call the checkpoint curve a training/learning curve. It is a:

> **Cumulative Evaluation Curve**

because model parameters never change during this run.

---

# 2. Before the full run — mandatory preflight

Do these checks once before launching 2,548 samples.

## 2.1 Environment

Record:

```text
GPU
VRAM
CUDA
Python
llama.cpp version
server URL
model path
model file
mmproj
```

Save:

```text
results/w3_qwen3vl_baseline/environment.json
```

## 2.2 Server

Check:

```text
GET /health
GET /v1/models
```

Assertions:

```python
assert health["status"] == "ok"
assert model is present
assert multimodal capability is present
```

## 2.3 Runner

Must use:

```python
mode="llama_cpp"
```

Never use implicit MockRunner fallback.

Required:

```python
assert runner.mode == "llama_cpp"
assert not runner.is_mock
```

## 2.4 Input contract

For every record before sending:

```python
model_input = {
    "image": ...,
    "prompt": ...
}
```

Never send:

```text
ID
image_path
filename
ground_truth
subject
```

These remain evaluator-only.

## 2.5 Smoke test

Run one sample and verify:

```text
HTTP 200
content exists
prompt_tokens exists
completion_tokens exists
latency exists
```

Do not manually change incorrect predictions.

---

# 3. Lock an evaluation manifest

Before the full run, create:

```text
results/manifests/vmmu_full_vqa_manifest.csv
```

Columns:

```text
eval_index
sample_id
subject
multiple_question
```

The manifest fixes sample order for every later experiment.

Example:

```csv
eval_index,sample_id,subject,multiple_question
0,...,IQTest,False
1,...,IQTest,False
...
```

Important:

- Every later baseline/control/agent experiment must reuse the same manifest.
- Do not rely on dataframe ordering alone.
- All comparisons must be joinable by `sample_id`.

---

# 4. One-pass inference

Run exactly one sequential full evaluation.

Recommended target:

```text
N = 2,548
```

For each sample:

```text
load record
    ↓
build clean input
    ↓
send to llama-server
    ↓
receive response
    ↓
parse answer
    ↓
score
    ↓
record metrics
    ↓
append to JSONL
```

The runner/evaluator must append immediately after each completed sample.

Do NOT wait until all 2,548 samples finish before writing results.

---

# 5. Required tqdm monitoring

Install tqdm in the research environment:

```bash
pip install tqdm
```

Then use:

```python
from tqdm.auto import tqdm
```

Recommended loop:

```python
for record in tqdm(
    records,
    total=len(records),
    desc="VMMU Qwen3-VL Baseline",
    unit="sample",
):
    ...
```

Progress display should expose useful runtime statistics where possible:

```text
VMMU Qwen3-VL Baseline: 37%|███████▍      | 941/2548
elapsed: ...
remaining: ...
rate: ... sample/s
```

Prefer updating postfix with:

```text
accuracy_so_far
avg_latency
avg_tokens
errors
```

Example:

```python
pbar.set_postfix({
    "acc": f"{running_accuracy:.3f}",
    "lat": f"{avg_latency_ms:.0f}ms",
    "tok": f"{avg_completion_tokens:.1f}",
    "err": error_count,
})
```

Do NOT print one huge verbose block per sample because tqdm becomes unreadable.

---

# 6. Resume support is mandatory

Full run must survive:
- notebook restart
- Lightning interruption
- temporary server error
- network/request timeout
- kernel restart

Use:

```text
results/w3_qwen3vl_baseline/predictions.jsonl
```

as the progress ledger.

At startup:

```python
completed_ids = load_completed_sample_ids(predictions_path)
```

Then:

```python
remaining_records = [
    r for r in records
    if r["ID"] not in completed_ids
]
```

Never duplicate an existing sample.

Save failures separately:

```text
results/w3_qwen3vl_baseline/errors.jsonl
```

A transient request failure should be retried.

A persistent failure should be recorded and skipped without corrupting the run.

At the end report:

```text
Completed: 2548
Failed: 0
Duplicates: 0
```

If failures remain, do NOT claim 2,548/2,548 completed.

---

# 7. Prediction record schema

Every successful record should contain at least:

```json
{
  "sample_id": "...",
  "subject": "...",
  "model": "Qwen3-VL-8B-Instruct",
  "backend": "llama.cpp",
  "condition": "multimodal",
  "raw_output": "...",
  "parsed_answer": "B",
  "ground_truth": "A",
  "is_correct": false,
  "prompt_tokens": 1176,
  "completion_tokens": 4,
  "total_tokens": 1180,
  "latency_ms": 74.7
}
```

For evaluator records, `ground_truth` is allowed.

For model input, it is forbidden.

---

# 8. Do NOT rerun the model for checkpoint statistics

After the full run completes, calculate:

```text
N = 5
N = 20
N = 50
N = 100
N = 300
N = 500
N = 1000
N = 2548
```

by taking prefixes of the already-saved prediction sequence.

Example:

```python
checkpoints = [5, 20, 50, 100, 300, 500, 1000, 2548]

checkpoint_rows = []

for n in checkpoints:
    subset = predictions[:n]
    metrics = compute_overall_metrics(subset)

    checkpoint_rows.append({
        "N": n,
        **metrics,
    })
```

This creates the cumulative evaluation curve without any repeated inference.

---

# 9. Core final metrics

## 9.1 Overall

Calculate:

```text
total_samples
correct
accuracy
valid_answer_rate
invalid_answer_rate
avg_completion_tokens
avg_total_tokens
avg_latency_ms
throughput_tokens_per_sec
```

Accuracy definition:

```text
Accuracy = Correct Predictions / Total Evaluated Samples
```

Do not silently exclude invalid outputs from the denominator unless that is explicitly specified as a separate metric.

Report both:

```text
Accuracy
Valid Answer Rate
```

---

# 10. Subject-level analysis

Calculate for all 7 VMMU subjects:

```text
Geography
Math
DrivingTest
Physics
Biology
Chemistry
IQTest
```

Output:

```text
results/w3_qwen3vl_baseline/tables/subject_accuracy.csv
```

Columns:

```text
subject
N
correct
accuracy
valid_rate
avg_latency_ms
avg_completion_tokens
```

Sort by accuracy for presentation.

---

# 11. Answer-position analysis

Compare:

```text
Ground Truth Distribution
vs
Model Prediction Distribution
```

At minimum for:

```text
A
B
C
D
```

Do not mix numeric/multi-answer labels into the ABCD chart without explaining them.

Output:

```text
results/w3_qwen3vl_baseline/tables/answer_distribution.csv
results/w3_qwen3vl_baseline/figures/gt_vs_pred_answer_distribution.png
```

Potential research finding:

> systematic answer-position bias

But only claim bias if the observed distribution supports it.

---

# 12. Cumulative evaluation curve

Create:

```text
results/w3_qwen3vl_baseline/figures/cumulative_accuracy_curve.png
```

X-axis:

```text
evaluated samples
```

Y-axis:

```text
accuracy
```

Checkpoints:

```text
5, 20, 50, 100, 300, 500, 1000, 2548
```

Optional second figure:

```text
cumulative_latency_curve.png
```

and:

```text
cumulative_token_curve.png
```

Do not interpret these as model learning.

They only show how the estimated benchmark metric evolves as more of the fixed benchmark is evaluated.

---

# 13. Confidence intervals

For accuracy, include a 95% binomial confidence interval.

At minimum produce:

```text
N
Accuracy
CI lower
CI upper
```

Example format:

| N | Accuracy | 95% CI |
|---:|---:|---:|
| 50 | ... | [...] |
| 100 | ... | [...] |
| 300 | ... | [...] |
| 1000 | ... | [...] |
| 2548 | ... | [...] |

The confidence interval is more informative than claiming that the metric is “stable” merely because several prefix values are similar.

---

# 14. Runtime monitoring

During the full run, continuously monitor:

```text
completed
remaining
samples/sec
ETA
current accuracy
rolling average latency
average completion tokens
request failures
```

Also monitor the GPU in a separate terminal:

```bash
watch -n 2 nvidia-smi
```

Look for:
- VRAM growth
- GPU utilization
- unexpected memory accumulation
- process crashes

Do not change the model configuration mid-run unless the run is explicitly aborted and restarted under a new experiment ID.

---

# 15. Experiment immutability

Once full inference starts, do not modify:

```text
model
quantization
prompt
temperature
seed
context
server configuration
sample order
```

If something genuinely needs changing:

```text
EXP-W3-02-QWEN3VL-REPRO-001
```

becomes a new experiment ID, e.g.

```text
EXP-W3-02-QWEN3VL-REPRO-002
```

Do not overwrite old artifacts.

---

# 16. Final artifact structure

Use:

```text
results/w3_qwen3vl_baseline/
├── predictions.jsonl
├── errors.jsonl
├── metrics.json
├── summary.csv
├── environment.json
├── run_config.yaml
├── checkpoint_metrics.csv
├── tables/
│   ├── subject_accuracy.csv
│   ├── answer_distribution.csv
│   └── latency_summary.csv
└── figures/
    ├── cumulative_accuracy_curve.png
    ├── cumulative_latency_curve.png
    ├── cumulative_token_curve.png
    ├── accuracy_by_subject.png
    └── gt_vs_pred_answer_distribution.png
```

---

# 17. Definition of DONE

The W3.02 full baseline is COMPLETE only when:

```text
[ ] All 2,548 manifest samples evaluated
[ ] No duplicate predictions
[ ] No unresolved transient failures
[ ] Raw predictions saved
[ ] Accuracy computed
[ ] Valid/invalid rate computed
[ ] Subject metrics computed
[ ] Answer distribution computed
[ ] Latency/token statistics saved
[ ] Checkpoint metrics derived offline
[ ] 95% CI computed
[ ] Figures generated
[ ] Environment/config archived
[ ] Results are reproducible from saved artifacts
```

Strong milestone:

> `2,548 / 2,548` real Qwen3-VL multimodal predictions completed with reproducible artifacts.

---

# 18. W3.03 should start ONLY after W3.02 is complete

W3.03 must NOT rerun inference.

It reads:

```text
results/w3_qwen3vl_baseline/predictions.jsonl
```

and produces:

```text
overall performance
subject breakdown
answer bias
invalid-output analysis
human-validated failure taxonomy
representative cases
```

Important correction:

> Do not automatically infer root-cause failure types from only `prediction != ground_truth`.

Failure taxonomy must be manually validated or supported by sufficient evidence.

---

# 19. W3.04 must be redesigned before execution

Do NOT implement text-only as simply:

```python
image=None
```

while leaving the prompt:

```text
"Trả lời câu hỏi trắc nghiệm trong hình..."
```

That does not provide the textual question content.

The proper text-only comparison requires a defined text source, such as:
- the benchmark's validated text-only variant, or
- text extracted from the original image under a documented extraction procedure.

Both conditions must use the exact same sample manifest.

The comparison should be paired by `sample_id`.

---

# 20. Presentation outputs for 10/09

The full run should make it possible to show:

### Slide A — Real baseline

```text
Qwen3-VL-8B-Instruct
VMMU full_vqa
2548 samples
Accuracy = XX.X%
```

### Slide B — Subject breakdown

Use:

```text
accuracy_by_subject.png
```

### Slide C — Answer bias

Use:

```text
gt_vs_pred_answer_distribution.png
```

### Slide D — Runtime

Show:

```text
avg latency
avg completion tokens
throughput
```

### Slide E — Failure examples

Use 3–5 real prediction cases.

Do not use hypothetical values.

---

# 21. Immediate execution commands

Install tqdm:

```bash
pip install tqdm
```

Then restart the notebook kernel.

Verify:

```python
import tqdm
print(tqdm.__version__)
```

Next:

```text
1. Fix runner/model ID/config if still needed.
2. Upgrade W3_02 evaluator to one-pass + resume.
3. Create the fixed manifest.
4. Run 10-sample preflight.
5. Verify JSONL/artifacts.
6. Launch the full 2,548-sample run.
7. Derive checkpoints offline.
8. Inspect metrics.
9. Proceed to W3_03.
```

The key rule for this run is:

> **One inference pass, incremental persistence, offline checkpoint analysis.**
