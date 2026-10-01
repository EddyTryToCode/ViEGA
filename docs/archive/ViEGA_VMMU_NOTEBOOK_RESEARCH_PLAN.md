# ViEGA / VMMU — Notebook & Experiment Plan
## Rush Plan for Progress Presentation on 10/09/2026

## 0. Current status

The project has already completed the foundational dataset/evaluation work and has successfully reached the first **real multimodal inference milestone**.

Current status:

- VMMU `full_vqa`: 2,548 samples loaded.
- 7 subjects audited.
- Missing-value and duplicate-ID/image-path checks passed.
- Answer-related filename/ID leakage pattern detected in 2,523/2,548 samples (99.02%).
- Clean Input Contract established:
  - Model input: `image` + Vietnamese prompt only.
  - Never pass `ID`, `image_path`, `ground_truth`, or answer-bearing filename metadata to the model.
- Official VMMU scoring logic reproduced in `src/evaluation/scorer.py`.
- `llama.cpp` built with CUDA on Lightning AI Cloud.
- Qwen3-VL-8B-Instruct Q4_K_M GGUF + F16 multimodal projector loaded successfully.
- `llama-server` is running at `127.0.0.1:8080`.
- `/health` returns `{"status":"ok"}`.
- `/v1/models` exposes the Qwen3-VL model with multimodal capability.
- A real VMMU image + Vietnamese prompt has already produced a real model response.
- Previous `mode="auto"` / silent MockRunner fallback must not be used for research evaluation.

Important principle:

> Notebooks are for orchestration, visualization, inspection, and presentation.
> All reusable evaluation/model/agent logic stays in `src/`.

---

# 1. Research pipeline

The experimental pipeline must evolve as follows:

```text
VMMU Dataset
    ↓
Dataset Integrity / Leakage Audit
    ↓
Direct VLM Baseline
    ↓
Baseline Diagnosis
    ↓
Visual Dependency / Text-only Control
    ↓
Evidence Acquisition
    ↓
Grounding
    ↓
Verification
    ↓
Adaptive Evidence Acquisition
    ↓
Efficiency / Cost Analysis
    ↓
Final Benchmark
```

Core research question:

> How can a multimodal agent acquire the minimum sufficient visual evidence needed to produce a grounded and verified answer under limited inference cost?

The thesis contribution is NOT simply:
- tool use,
- crop/zoom,
- visual grounding,
- verification,
- iterative agent loops.

These capabilities already exist in recent multimodal-agent literature.

The main research focus should be:

> Adaptive Evidence Acquisition / Minimum Sufficient Evidence under a cost constraint.

---

# 2. Notebook architecture

Recommended notebook set:

```text
notebooks/
├── W3_01_VMMU_Dataset_Audit.ipynb
├── W3_02_VMMU_Evaluation_Reproduction.ipynb
├── W3_03_VMMU_Baseline_Analysis.ipynb
├── W3_04_VMMU_Visual_Dependency.ipynb
├── W4_01_Evidence_Acquisition_Prototype.ipynb
├── W4_02_Grounding_Verification_Ablation.ipynb
├── W4_03_ViEGA_Adaptive_Evidence.ipynb
└── W4_04_Final_Benchmark.ipynb
```

Current notebooks:
- `W3_01` = already completed as dataset audit.
- `W3_02` = existing notebook; upgrade rather than replace.

---

# 3. W3_01 — VMMU Dataset Audit

File:

```text
notebooks/W3_01_VMMU_Dataset_Audit.ipynb
```

Status: DONE / maintenance only.

Purpose:
- Verify dataset integrity.
- Document schema.
- Check subject distribution.
- Check answer distribution.
- Check missing values and duplicates.
- Detect answer leakage.
- Establish Clean Input Contract.
- Inventory dataset variants.

Important existing findings:

```text
Total samples = 2,548

Subjects:
Geography      481 (18.88%)
Math           456 (17.90%)
DrivingTest    367 (14.40%)
Physics        361 (14.17%)
Biology        341 (13.38%)
Chemistry      302 (11.85%)
IQTest         240 ( 9.42%)
```

ABCD distribution among basic ABCD answers:

```text
C = 26.98%
B = 25.77%
A = 24.37%
D = 22.88%
```

Data quality:

```text
Missing values = 0
Duplicate ID = 0
Duplicate image_path = 0
```

Leakage finding:

```text
2523 / 2548 = 99.02%
```

This should NOT be presented as “99.02% of the benchmark is unusable.”

Correct interpretation:

> Answer-related metadata leakage is widespread in the source metadata, therefore the benchmark must enforce a zero-leakage model-input contract.

Presentation outputs:
1. Dataset overview table.
2. Subject distribution bar chart.
3. Answer distribution chart.
4. Leakage finding card.
5. Clean Input Contract diagram.

Do not spend more time polishing this notebook before the 10/09 presentation unless a bug is discovered.

---

# 4. W3_02 — VMMU Evaluation Reproduction + Real Qwen Baseline

File:

```text
notebooks/W3_02_VMMU_Evaluation_Reproduction.ipynb
```

Priority: CRITICAL / NOW.

Goal:

> Turn the current evaluation pipeline into a reproducible real-model benchmark runner.

The existing notebook already contains:
- VMMUAdapter
- official scoring logic
- Clean Input Contract check
- single-sample end-to-end evaluation
- reproducibility section
- 5 → 20 → 50 pilot progression
- result artifact check

Do NOT duplicate these components elsewhere. Upgrade this notebook.

## 4.1 Notebook sections

### Section 1 — Experiment metadata

Create:

```python
EXPERIMENT = {
    "experiment_id": "W3_QWEN3VL_BASELINE_001",
    "dataset": "VMMU/full_vqa",
    "prompt_language": "vn",
    "model": "Qwen3-VL-8B-Instruct",
    "backend": "llama.cpp",
    "quantization": "Q4_K_M",
    "mmproj": "F16",
    "temperature": 0.0,
    "seed": 3407,
}
```

Do NOT label Qwen parameters as “VMMU official” unless directly supported by VMMU code.
Keep:
- VMMU protocol settings
- Qwen model/inference settings

as separate provenance fields.

### Section 2 — Environment audit

Record:

```text
GPU
VRAM
CUDA
driver
llama.cpp version
model path
model file size
mmproj file
server URL
```

Produce a dataframe:

| Component | Value |
|---|---|
| GPU | ... |
| VRAM | ... |
| CUDA | ... |
| llama.cpp | ... |
| Model | Qwen3-VL-8B-Instruct |
| Quantization | Q4_K_M |
| Vision projector | F16 |
| Backend | llama.cpp |
| Endpoint | localhost:8080 |

### Section 3 — Server/model health

Programmatically verify:

```text
GET /health
GET /v1/models
```

Assertions:

```python
assert health["status"] == "ok"
assert model_is_multimodal
```

### Section 4 — Clean Input Contract

Use the existing `VMMUAdapter.build_model_input()`.

Assertions:

```python
assert "ID" not in model_input
assert "image_path" not in model_input
assert "ground_truth" not in model_input
```

### Section 5 — Single real inference

One VMMU image:

```text
image + vn_prompt
        ↓
Qwen3-VL
        ↓
raw output
        ↓
parse answer
        ↓
score
```

Display:

| Field | Value |
|---|---|
| ID | ... |
| Subject | ... |
| Prediction | ... |
| Ground truth | ... |
| Correct | ... |
| Prompt tokens | ... |
| Completion tokens | ... |
| Total tokens | ... |
| Latency | ... |
| Tokens/sec | ... |

Also display the image above/beside the record for visual verification.

Important:
- A wrong answer is still a valid inference result.
- Never replace a wrong prediction manually.
- Never expose `ground_truth` to the model.

### Section 6 — Reproducibility test

Run the same sample 3 times.

Store:

```text
run_id
prediction
raw_output
latency
tokens
```

Only use this to assess stability, not benchmark performance.

### Section 7 — Pilot progression

Run sequentially:

```text
N = 5
N = 20
N = 50
N = 100
N = 300
```

Do not jump directly to 2,548.

At each N:
- save raw predictions
- save parsed predictions
- calculate accuracy
- calculate invalid answer rate
- calculate average latency
- calculate average completion tokens
- calculate throughput

Create:

| N | Accuracy | Valid Rate | Avg Latency | Avg Output Tokens | Throughput |
|---:|---:|---:|---:|---:|---:|
| 5 | | | | | |
| 20 | | | | | |
| 50 | | | | | |
| 100 | | | | | |
| 300 | | | | | |

### Section 8 — Required figures

Figure 1:
`accuracy_vs_sample_size.png`

Figure 2:
`latency_vs_sample_size.png`

Figure 3:
`output_tokens_vs_sample_size.png`

### Section 9 — Save artifacts

```text
results/w3_qwen3vl_baseline/
├── predictions.jsonl
├── scores.json
├── summary.csv
├── environment.json
├── run_config.yaml
└── figures/
    ├── accuracy_vs_sample_size.png
    ├── latency_vs_sample_size.png
    └── output_tokens_vs_sample_size.png
```

---

# 5. W3_03 — Baseline Analysis & Diagnostics

File:

```text
notebooks/W3_03_VMMU_Baseline_Analysis.ipynb
```

Priority: HIGH / immediately after W3_02 reaches 50–100 samples.

Purpose:

> Turn raw baseline predictions into research evidence.

This notebook does NOT call the model again unless explicitly needed.

## 5.1 Overall performance

Table:

| Model | Samples | Accuracy | Valid Answer Rate | Avg Tokens | Avg Latency |
|---|---:|---:|---:|---:|---:|
| Qwen3-VL-8B-Instruct | | | | | |

Figure:
- overall accuracy bar chart.

## 5.2 Accuracy by subject

Table:

| Subject | N | Correct | Accuracy |
|---|---:|---:|---:|
| Geography | | | |
| Math | | | |
| DrivingTest | | | |
| Physics | | | |
| Biology | | | |
| Chemistry | | | |
| IQTest | | | |

Figure:

```text
accuracy_by_subject.png
```

Sort by accuracy, not alphabetically.

## 5.3 Ground-truth vs prediction distribution

Compare:

```text
Ground truth A/B/C/D
vs
Model prediction A/B/C/D
```

Table:

| Answer | Ground Truth % | Prediction % |
|---|---:|---:|
| A | | |
| B | | |
| C | | |
| D | | |

Figure:
`gt_vs_pred_answer_distribution.png`

Goal:
Detect systematic answer-position bias.

## 5.4 Invalid output analysis

Count:
- missing answer
- malformed output
- multiple answers
- unsupported format

Figure:
`invalid_output_distribution.png`

## 5.5 Failure taxonomy

Classify manually/semi-automatically a small sample of failures.

Initial categories:

```text
OCR / Text
Visual Perception
Chart / Table Reading
Spatial Reasoning
Calculation
Multi-step Reasoning
Distractor Confusion
Insufficient Evidence
Other
```

Table:

| Failure Type | Count | % |
|---|---:|---:|
| | | |

Figure:
`failure_taxonomy.png`

## 5.6 Case-study gallery

Select:
- 3 correct examples
- 5 representative failures

Each case must show:

```text
image
question
ground truth
prediction
failure category
short diagnosis
```

This becomes presentation material.

---

# 6. W3_04 — Visual Dependency / Text-only Control

File:

```text
notebooks/W3_04_VMMU_Visual_Dependency.ipynb
```

Priority: HIGH / before or immediately after 10/09.

Research question:

> How much does the model actually benefit from the visual input?

Compare the same backbone under controlled conditions:

```text
Condition A:
Image + Vietnamese prompt

Condition B:
Text-only input / controlled text condition
```

Use the VMMU text-only dataset variant where appropriate and document exactly what is removed from the model input.

## Required table

| Condition | Samples | Accuracy | Avg Tokens | Avg Latency |
|---|---:|---:|---:|---:|
| Multimodal | | | | |
| Text-only | | | | |
| Δ | | | | |

## Required figure

`multimodal_vs_textonly.png`

Main interpretation:

- Positive Δ: visual input contributes.
- Small Δ: possible textual shortcut.
- Negative Δ: investigate OCR/prompt/image processing or dataset characteristics.

Do NOT overinterpret a pilot with very small N.

---

# 7. Presentation package for 10/09

The presentation should NOT show all notebooks.

Use only 7 core slides/blocks.

## Slide 1 — Benchmark

```text
VMMU / ViExam
2548 multimodal Vietnamese questions
7 domains
```

Show subject distribution.

## Slide 2 — Data integrity

```text
0 missing
0 duplicate IDs
2523/2548 (99.02%) answer-bearing metadata detected
```

Headline:

> Zero-Leakage Evaluation Protocol

Show Clean Input Contract diagram:

```text
Metadata
 ├── ID
 ├── image_path
 ├── ground_truth
 └── subject
       ↓
   evaluator only

Model input:
 ├── image
 └── Vietnamese prompt
```

## Slide 3 — Real baseline

Show:

```text
Qwen3-VL-8B-Instruct
Q4_K_M
llama.cpp
Lightning AI GPU
```

and:

```text
N = 50 / 100 / 300
Accuracy = XX.X%
```

## Slide 4 — Subject diagnosis

Show `accuracy_by_subject.png`.

## Slide 5 — Visual dependency

Show multimodal vs text-only.

## Slide 6 — Failure analysis

Show 3–5 image case studies.

## Slide 7 — Research transition

```text
Observed errors
      ↓
Evidence acquisition appears to be a bottleneck
      ↓
Next phase:
Adaptive Evidence Acquisition
      ↓
ViEGA
```

Do NOT claim that the agent has already improved accuracy before it is actually tested.

---

# 8. W4_01 — Evidence Acquisition Prototype

File:

```text
notebooks/W4_01_Evidence_Acquisition_Prototype.ipynb
```

Goal:

> Build the first agent that decides whether more visual evidence is required.

Pipeline:

```text
Question + Image
      ↓
Initial VLM answer
      ↓
Need more evidence?
    /       \\
  no         yes
  ↓           ↓
answer    crop / zoom
              ↓
          re-read
              ↓
            answer
```

The reusable implementation goes in:

```text
src/agent/
├── controller.py
├── evidence.py
├── tools.py
└── state.py
```

Notebook only orchestrates experiments.

## Compare

```text
Direct
Static Crop/Zoom
Evidence Agent
```

Required table:

| Method | Accuracy | Tool Calls | Avg Tokens | Avg Latency |
|---|---:|---:|---:|---:|
| Direct | | 0 | | |
| Static | | | | |
| Evidence Agent | | | | |

Required figure:

`accuracy_vs_tool_calls.png`

---

# 9. W4_02 — Grounding + Verification Ablation

File:

```text
notebooks/W4_02_Grounding_Verification_Ablation.ipynb
```

Purpose:

> Isolate the contribution of evidence acquisition, grounding, and verification.

Use ablations:

```text
A = Direct
B = + Evidence
C = + Evidence + Grounding
D = + Evidence + Grounding + Verification
```

Required table:

| Variant | Evidence | Grounding | Verification | Accuracy | Avg Cost |
|---|---|---|---|---:|---:|
| Direct | no | no | no | | |
| Evidence | yes | no | no | | |
| Evidence + Grounding | yes | yes | no | | |
| Full | yes | yes | yes | | |

Required figure:

`ablation_accuracy.png`

Do not attribute every improvement to the final agent; the ablation must isolate where gains come from.

---

# 10. W4_03 — ViEGA Adaptive Evidence Acquisition

File:

```text
notebooks/W4_03_ViEGA_Adaptive_Evidence.ipynb
```

This is the core research notebook.

Compare:

```text
Direct
Fixed-K evidence
Static tool sequence
Adaptive ViEGA
```

The central objective is:

> Acquire minimum sufficient evidence rather than always using a fixed number of tools.

Track:

```text
accuracy
tool calls
image operations
prompt/input tokens
output tokens
total tokens
latency
verification count
stopping step
```

Required table:

| Method | Accuracy | Avg Tool Calls | Avg Tokens | Avg Latency |
|---|---:|---:|---:|---:|
| Direct | | | | |
| Fixed-K | | | | |
| Adaptive ViEGA | | | | |

## Most important figure

`accuracy_cost_frontier.png`

X-axis:
- total inference cost / tokens / tool calls

Y-axis:
- accuracy

Desired result pattern:

```text
Accuracy
  ↑
  │                ● ViEGA
  │        ● Fixed-K
  │
  │    ● Direct
  └────────────────────→ Cost
```

The exact metric used for “cost” must be fixed before the final benchmark.

---

# 11. W4_04 — Final Benchmark

File:

```text
notebooks/W4_04_Final_Benchmark.ipynb
```

Purpose:
- Run final locked experiments.
- No architecture exploration.
- Produce final thesis tables/figures.

Suggested final methods:

```text
Direct VLM
Static Tools
Evidence Agent
Evidence + Grounding
Evidence + Grounding + Verification
ViEGA Adaptive Evidence
```

Final benchmark target:

```text
VMMU full_vqa = 2,548 samples
```

Final output:

```text
results/final/
├── direct.jsonl
├── static_tools.jsonl
├── evidence_agent.jsonl
├── grounded.jsonl
├── verified.jsonl
├── viega.jsonl
├── summary.csv
├── subject_breakdown.csv
├── efficiency.csv
└── figures/
```

Final tables:

1. Overall performance.
2. Subject-level performance.
3. Ablation.
4. Efficiency.
5. Error/failure categories.

Final figures:

1. Accuracy by method.
2. Accuracy by subject.
3. Accuracy-cost frontier.
4. Failure taxonomy.
5. Tool-call distribution.
6. Stopping-step distribution.

---

# 12. Python / Notebook separation

All reusable logic belongs in `src/`.

Recommended structure:

```text
src/
├── benchmark/
│   └── vmmu_adapter.py
│
├── evaluation/
│   ├── scorer.py
│   ├── evaluator.py
│   └── metrics.py
│
├── models/
│   └── runners/
│       └── qwen_runner.py
│
├── analysis/
│   ├── baseline.py
│   ├── diagnostics.py
│   └── failure_analysis.py
│
└── agent/
    ├── controller.py
    ├── evidence.py
    ├── grounding.py
    ├── verification.py
    ├── stopping.py
    └── tools.py
```

Notebook responsibilities:
- load config
- call `src`
- inspect results
- display tables
- create figures
- save artifacts
- document experiment interpretation

Never implement the main agent/evaluation logic as duplicated notebook cells.

---

# 13. Experiment artifact standard

Every experiment should save:

```text
results/<experiment_name>/
├── predictions.jsonl
├── metrics.json
├── summary.csv
├── run_config.yaml
├── environment.json
├── logs/
└── figures/
```

Every prediction record should ideally contain:

```text
sample_id
model
raw_output
parsed_answer
ground_truth
subject
is_correct
prompt_tokens
completion_tokens
total_tokens
latency_ms
tool_calls
```

For agent experiments add:

```text
evidence_steps
grounding_steps
verification_steps
stopping_reason
```

Never place evaluator-only metadata into the model input.

---

# 14. Rush schedule around 10/09

## Phase A — Before 10/09

Priority order:

```text
1. W3_02 real inference
2. 5 → 20 → 50 → 100 → 300
3. W3_03 subject analysis
4. W3_03 failure analysis
5. W3_04 text-only control
6. presentation figures
```

Minimum viable presentation success:

```text
Real Qwen3-VL inference
+
N >= 50
+
accuracy
+
subject breakdown
+
at least 3 failure cases
```

Strong presentation:

```text
N >= 100–300
+
multimodal vs text-only
+
latency/token statistics
+
failure taxonomy
```

Do NOT delay presentation for:
- QLoRA
- full 2,548 baseline
- multi-agent debate
- learned policy
- final ViEGA architecture

## Phase B — Immediately after 10/09

```text
W4_01
Evidence acquisition prototype
        ↓
W4_02
Grounding/verification ablation
        ↓
W4_03
Adaptive evidence acquisition
```

Rush these ahead of schedule when:
- W3_02 is stable,
- baseline results are saved,
- failure analysis already identifies evidence-seeking bottlenecks.

---

# 15. Definition of “done” for each stage

W3_02 done when:

```text
[ ] Real model only
[ ] No mock fallback
[ ] 50+ valid predictions
[ ] predictions saved
[ ] accuracy computed
[ ] token/latency metrics saved
[ ] figures generated
```

W3_03 done when:

```text
[ ] subject table
[ ] subject figure
[ ] answer distribution
[ ] failure taxonomy
[ ] representative failure gallery
```

W3_04 done when:

```text
[ ] same backbone
[ ] controlled text-only condition
[ ] multimodal vs text-only table
[ ] comparison figure
```

W4_01 done when:

```text
[ ] evidence tool works
[ ] agent decides whether to seek evidence
[ ] evidence trajectory logged
[ ] direct/static/agent comparison
```

W4_02 done when:

```text
[ ] grounding implemented
[ ] verification implemented
[ ] ablation table
[ ] ablation figure
```

W4_03 done when:

```text
[ ] adaptive stopping implemented
[ ] minimum-sufficient-evidence metric defined
[ ] accuracy-cost comparison
[ ] stopping behavior analyzed
```

W4_04 done when:

```text
[ ] all final methods locked
[ ] full VMMU run complete
[ ] final tables
[ ] final figures
[ ] reproducible run configuration
```

---

# 16. Rules for the research agent working on this project

1. Never silently replace real inference with MockRunner.
2. Never include ID, image_path, filename, or ground_truth in model input.
3. Never alter wrong predictions to make examples look better.
4. Never claim a result from a sample as a benchmark result.
5. Always record model/backend/config/environment for a reported experiment.
6. Keep VMMU protocol settings separate from model-specific settings.
7. Do not add a new notebook when the current notebook can be cleanly extended.
8. Keep core Python logic in `src/`.
9. Every research notebook must generate at least one reusable table and one figure.
10. Save raw predictions before aggregation.
11. Preserve experiment IDs and immutable result folders.
12. Do not run full 2,548-sample experiments before the pilot pipeline is validated.
13. Use failure analysis to motivate later agent components instead of inventing agent components first.
14. Treat efficiency as a first-class metric, not just accuracy.
15. The central novelty target is adaptive evidence acquisition / minimum sufficient evidence, not generic tool use.

---

# 17. Immediate next action

DO THIS NOW:

```text
1. Modify src/models/runners/qwen_runner.py
   - explicit local mode
   - no auto → mock fallback
   - connect to llama-server localhost:8080
   - collect token/latency metadata

2. Upgrade W3_02_VMMU_Evaluation_Reproduction.ipynb

3. Run:
   1 → 5 → 20 → 50

4. Save:
   predictions.jsonl
   summary.csv
   figures

5. Only after 50 is clean:
   100 → 300

6. Build W3_03 analysis notebook

7. Build W3_04 text-only control if time permits before 10/09
```

Current success criterion for the next milestone:

> A reproducible real Qwen3-VL-8B-Instruct baseline on at least 50 VMMU samples, with accuracy + latency + token statistics and presentation-ready charts.
