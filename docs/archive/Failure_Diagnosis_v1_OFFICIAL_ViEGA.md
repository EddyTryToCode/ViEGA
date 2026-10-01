# Failure Diagnosis v1 — Official Implementation Plan
## ViEGA / VMMU / Qwen3-VL-8B-Thinking

**Status:** Official diagnostic plan for implementation  
**Target model:** Qwen3-VL-8B-Thinking  
**Current benchmark result:** ~65.1% on VMMU  
**Core objective:** improve the target model by identifying what information/capability it lacks on its failures, then translating the diagnosis into the smallest justified intervention for ViEGA.

---

# 0. Executive decision

The thesis is **not** trying to find the strongest model. The target is the Qwen3-VL-8B-Thinking backbone.

```text
Qwen3-VL-8B-Thinking
        |
        | ~65.1%
        v
     failures
        |
        v
 Failure Diagnosis
        |
        v
 missing evidence / capability
        |
        v
 minimal intervention
        |
        v
      ViEGA
        |
        v
Qwen3-VL-8B-Thinking + intervention
```

Therefore:

> **The primary diagnostic population is the valid failure set of Qwen3-VL-8B-Thinking.**

Other models are controls/reference signals only:

```text
Qwen3-VL-8B non-thinking -> reasoning-depth control
Gemini 3.8 Flash         -> external reference / capability signal
Gemini 3.1 Pro           -> deferred unless a specific later hypothesis needs it
```

The diagnosis stage must answer:

> **What does Qwen 8B Thinking actually need to solve the cases it currently gets wrong?**

---

# 1. Why this stage is the highest-leverage part of the thesis

VMMU has 2,548 questions across Mathematics, Physics, Chemistry, Biology, Geography, Driving Test, and IQ Test. It is primarily an Integrated-MM benchmark where Vietnamese question text, options, and required non-text visual evidence appear together in the image.

The VMMU paper reports strong Vietnamese OCR performance and argues that major remaining failures are multimodal grounding and downstream reasoning rather than OCR alone. It also reports gains when text/question and visual evidence are disentangled and shows residual performance after removing visual evidence, suggesting that language priors and heuristics can sometimes substitute for real visual grounding.

Therefore the diagnostic chain should be:

```text
Perception
   ->
Localization
   ->
Evidence Selection
   ->
Evidence Interpretation
   ->
Reasoning
   ->
Answer Mapping
   ->
Verification
```

The thesis master plan explicitly places Failure Diagnosis before Counterfactual Evaluation and before the Visual Tool Layer.

---

# 2. Human strategy: Human-validated, machine-scaled

The previous plan was too manual. The official plan deliberately separates three things:

```text
behavioral measurement      -> machine
semantic diagnosis          -> human gold set
scale-up                    -> machine + targeted human audit
```

The objective is:

> **Maximum scientific information per unit of human effort.**

Do not annotate every failure on every dimension.

---

# 3. What we will NOT do

## 3.1 No per-case “human solvable?” gate

VMMU reports **99.60% best-human performance overall**, estimated from official Vietnamese national high-school exam score distributions. The benchmark is curated and human-validated.

Therefore the standard pipeline does **not** ask every annotator:

> “Can a human solve this?”

That would add labor without much information.

Use only an exception flag for unusual benchmark issues:

```text
item_issue = none
item_issue = ambiguous
item_issue = defective_visual
item_issue = questionable_ground_truth
```

## 3.2 No full student survey in the core diagnosis

A THPT survey is optional and must not determine E1–E7 labels because student ability, prior exposure, subject specialization, and item-subset composition introduce confounding.

## 3.3 No full Gemini 3.1 Pro run yet

It is an optional external diagnostic reference and not necessary to begin improving Qwen.

## 3.4 No automatic tool inflation

Do not add OCR/crop/parser/calculator/verifier simply because those tools exist in the literature.

The diagnosis must justify each module.

---

# 4. Data populations

## 4.1 Qwen-WRONG — core population

All valid Qwen Thinking failures:

```text
valid inference
+ non-null answer
+ evaluator-confirmed mismatch
```

Exclude technical failures from the reasoning taxonomy:

```text
HTTP 500
timeout
empty output caused by infrastructure
missing image
parser-only failure
evaluator bug
```

Keep them in a separate technical-failure table.

## 4.2 Qwen-CORRECT — matched controls

Use a smaller matched control set to detect regression.

Recommended:

```text
~56 controls for the human-gold study
```

Match on:

```text
domain
visual type
question type
approximate difficulty/complexity
```

Controls are not the main diagnostic population.

## 4.3 Qwen non-thinking

Only use existing predictions as an auxiliary signal:

```text
normal wrong -> thinking correct
```

This is evidence that reasoning depth may matter; it is not itself an E1–E7 diagnosis.

## 4.4 Gemini 3.8 Flash

Keep:

```text
gemini_flash_correct
```

Use as an external reference signal:

```text
Qwen wrong + Flash correct -> externally recoverable/capability-gap candidate
Qwen wrong + Flash wrong   -> shared-hard candidate
```

Never infer the root cause from these combinations alone.

---

# 5. Canonical failure taxonomy

For the direct Qwen baseline use:

```text
E1 — Perception Error
E2 — Localization Error
E3 — Evidence Selection Error
E4 — Evidence Interpretation Error
E5 — Reasoning Error
E6 — Answer Mapping Error
E7 — Verification Failure
```

E8/E9 are reserved for later ViEGA tool behavior:

```text
E8 — Tool Selection Error
E9 — Tool Execution Error
```

## E1 — Perception

The model misreads or misses the required visual fact.

Examples:

```text
3 -> 8
2 objects -> 3 objects
wrong symbol
missed visual cue
```

## E2 — Localization

The required evidence exists but the model fails to identify the relevant region.

## E3 — Evidence Selection

The model has multiple possible evidence sources but chooses an irrelevant or insufficient subset.

## E4 — Evidence Interpretation

The model accesses the correct evidence but assigns the wrong semantic meaning/relation.

## E5 — Reasoning

Relevant evidence is available and understood, but the logical/mathematical inference is wrong.

## E6 — Answer Mapping

The underlying conclusion is correct but the final option/label is wrong.

## E7 — Verification

The answer is unsupported/contradicted/insufficiently evidenced, but the model commits without detecting the problem.

---

# 6. High-level pipeline

```text
                         VMMU
                           |
                           v
                  Qwen 8B Thinking
                       ~65.1%
                           |
                           v
                  VALID FAILURES
                       ~890*
                           |
                  Stage 1: AUTO FREEZE
                           |
                           v
                  Stage 2: AUTO PROBES
                           |
                           v
                 Stage 3: HUMAN GOLD
                    168 failures
                     56 controls
                           |
                           v
               Stage 4: COUNTERFACTUALS
                           |
                           v
              Stage 5: DIAGNOSTIC MAPPING
                           |
                           v
                  300–500 formal cases
                           |
                           v
                Stage 6: HUMAN AUDIT
                           |
                           v
               Failure -> Capability
                           |
                           v
                    Intervention
                           |
                           v
                         ViEGA

*Use the actual final valid count; do not hard-code ~890 if the final audit differs.
```

---

# 7. Stage 1 — Automated failure universe

## Objective

Create a clean, reproducible failure population.

## Agent tasks

1. Load final Qwen Thinking predictions.
2. Validate record integrity.
3. Normalize answer labels.
4. Re-check against the official evaluator.
5. Separate technical failures.
6. Attach benchmark metadata.
7. Attach Flash/Qwen-normal metadata.
8. Generate counts by domain and visual type.

## Output

```text
diagnosis/data/failure_universe.jsonl
diagnosis/data/failure_universe.csv
diagnosis/reports/quality_report.json
```

## Minimum record

```text
sample_id
domain
question_type
visual_type
image_path

ground_truth
qwen_answer
qwen_raw_output
qwen_valid
technical_failure

qwen_latency
qwen_tokens

gemini_flash_correct
qwen_normal_correct
```

## Success condition

The failure count must reconcile with the final Qwen benchmark score and all technical failures must be separately accounted for.

No human annotation yet.

---

# 8. Stage 2 — Automated stratification

## Primary strata

```text
Mathematics
Physics
Chemistry
Biology
Geography
Driving
IQ
```

## Secondary strata

```text
chart
table
diagram
map
traffic_scene
photo
symbolic_or_abstract
multi_region
```

## Reasoning/task tags

```text
lookup
comparison
numerical
spatial
trend
multi_step
rule_based
```

## External comparison tags

```text
Qwen wrong + Flash correct
Qwen wrong + Flash wrong
Qwen wrong + Qwen-normal correct
Qwen wrong + Qwen-normal wrong
```

These are prioritization signals only.

---

# 9. Stage 3 — Automated diagnostic probes

The first goal is to generate **behavioral evidence** before asking humans to explain the case.

## P0 — Original

Already available:

```text
Integrated-MM
```

Record the baseline prediction.

---

## P1 — Split-MM

Use VMMU's existing Split-MM representation where available:

```text
Question + Options as text
+
Visual evidence separately
```

Record:

```text
split_answer
split_correct
split_recovery
```

### Interpretation

```text
Original WRONG
Split-MM CORRECT
```

This creates a candidate for:

```text
layout/integration/evidence-access/localization
```

Do not automatically call it E2.

---

## P2 — Structured reasoning

Use a fixed observable output format:

```text
Relevant evidence:
Key fact(s):
Reasoning summary:
Final option:
```

Do not request hidden chain-of-thought.

Record:

```text
structured_correct
structured_recovery
```

### Interpretation

If structured reasoning recovers the case while the image/input remains unchanged, reasoning/output scaffolding becomes a candidate signal.

---

## P3 — Neutral evidence description

Provide a concise, neutral description of relevant evidence **without revealing the answer**.

Good:

```text
The blue bar for 2023 has value 42.
The arrow points from A to B.
```

Bad:

```text
Therefore option C is correct.
```

Record:

```text
evidence_description_correct
evidence_description_recovery
```

### Interpretation

```text
Original WRONG
Neutral evidence CORRECT
```

is evidence for an evidence-access/integration/interpretation bottleneck.

---

## P4 — Relevant-evidence removal

Only run when a candidate relevant region is known.

Remove/occlude the relevant region.

Record:

```text
removal_correct
```

Compute:

```text
Drop_important = Acc(original) - Acc(relevant_removed)
```

---

## P5 — Irrelevant-region perturbation

Perturb an irrelevant region.

Record:

```text
irrelevant_perturbed_correct
```

Compute:

```text
Drop_irrelevant = Acc(original) - Acc(irrelevant_perturbed)
```

A grounded model should generally be much more sensitive to relevant evidence than irrelevant regions.

---

## P6 — Evidence replacement

Replace relevant evidence with a plausible alternative.

Observe whether the answer changes appropriately or the model detects inconsistency.

---

## P7 — Chart/value perturbation

For chart/table cases, modify a relevant value or mapping while preserving unrelated content.

This tests whether the model behavior actually responds to the relevant visual evidence.

---

# 10. How the probes are used

Do not collapse probe results into hard labels immediately.

Maintain:

```text
probe_signature
```

Example:

```text
split_recovery = true
evidence_recovery = true
structured_recovery = false
```

Then assign:

```text
candidate_family = evidence/integration
```

Another:

```text
split_recovery = false
evidence_recovery = false
structured_recovery = true
```

Then:

```text
candidate_family = reasoning/scaffolding
```

The raw probe outputs must always be preserved.

---

# 11. Stage 4 — Human gold annotation

This is the only major mandatory manual stage.

## Gold set size

Recommended:

```text
168 Qwen failures
56 Qwen-correct controls
```

Initial target:

```text
7 domains × ~24 failures/domain
```

Redistribute if a domain contains too few failures.

Controls:

```text
~8/domain
```

Match them as closely as practical on domain, visual type, task type, and complexity.

---

# 12. Human gold annotation: five fields only

## H1 — Required evidence

Write a concise description:

```text
"2023 blue-bar value"
"traffic sign on right"
"arrow direction between A and B"
"relative position of two objects"
```

Optional bounding box only when spatial localization is important or disputed.

Do NOT require exact bbox for every case.

---

## H2 — Primary failure

Choose one:

```text
E1 Perception
E2 Localization
E3 Evidence Selection
E4 Evidence Interpretation
E5 Reasoning
E6 Answer Mapping
E7 Verification
UNCERTAIN
```

A secondary label is optional.

---

## H3 — Evidence dependency

```text
ED1 = clearly evidence-dependent
ED2 = probably evidence-dependent
ED3 = primarily reasoning/text/rule based
ED0 = uncertain
```

---

## H4 — Minimal intervention hypothesis

```text
NONE
OCR
CROP_ZOOM
EVIDENCE_LOCALIZATION
EVIDENCE_SELECTION
STRUCTURED_EVIDENCE
CHART_TABLE_PARSER
CALCULATOR
REASONING_RETRY
VERIFICATION
RE_SEEK
MULTI_TOOL
UNKNOWN
```

This is a hypothesis, not the final causal conclusion.

---

## H5 — Confidence

```text
HIGH
MEDIUM
LOW
```

No essay required.

---

# 13. Why humans are still necessary

Automatic probes measure:

```text
what changes Qwen behavior
```

They do not always explain the semantic mechanism.

For example:

```text
Split-MM -> correct
```

could mean:

```text
better layout
better text accessibility
better evidence localization
less clutter
prompt-format effect
```

The human gold set provides the semantic interpretation needed to map behavior to a failure class.

Therefore:

> **Automation generates evidence; human gold adjudicates semantic diagnosis.**

---

# 14. Stage 5 — Gold counterfactual experiments

Only after the human identifies the relevant evidence should we perform the most targeted counterfactuals.

## C1 — Targeted crop

```text
question + options + human-identified evidence crop
```

Compare with original.

Recovery:

```text
original WRONG
crop CORRECT
```

supports an evidence/localization/integration bottleneck.

---

## C2 — Oracle evidence

Create neutral evidence from human-validated required evidence.

Example:

```text
Evidence:
The 2023 value is 42.
The arrow points from A to B.
```

Never expose:

```text
The answer is C.
```

Compare:

```text
original
vs
oracle evidence
```

---

## C3 — Relevant evidence removal

Remove the human-identified relevant evidence.

This tests visual dependence.

---

## C4 — Evidence replacement

Replace human-identified relevant evidence.

This tests whether the model follows the evidence or relies on a shortcut.

---

## C5 — Structured evidence

Convert human-validated evidence into a compact structured representation.

Example:

```json
{
  "type": "chart",
  "x_axis": ["2022", "2023"],
  "series": {"A": [35, 42]}
}
```

Test whether structured evidence removes an interpretation bottleneck.

---

# 15. Counterfactual interpretation rules

These are **evidence rules**, not absolute causal proofs.

## Pattern A

```text
Original WRONG
Oracle evidence CORRECT
```

Supports:

```text
evidence acquisition / integration / interpretation bottleneck
```

## Pattern B

```text
Original WRONG
Oracle evidence WRONG
Structured reasoning CORRECT
```

Supports:

```text
reasoning/scaffolding bottleneck
```

## Pattern C

```text
Relevant evidence removal -> large drop
Irrelevant perturbation -> little/no change
```

Supports:

```text
meaningful visual dependence
```

## Pattern D

```text
Relevant evidence changes
Answer does not change
```

Suggests:

```text
shortcut / weak grounding / prior dependence
```

Never write “proved” unless the experimental design genuinely supports a causal claim.

---

# 16. Stage 6 — Diagnostic mapping

After the gold set, construct an **interpretable rule system first**.

Do not start with a complicated learned classifier.

Example:

```text
IF split_recovery = true
AND evidence_recovery = true
AND structured_recovery = false
THEN candidate_family = evidence/integration
```

```text
IF split_recovery = false
AND evidence_recovery = false
AND structured_recovery = true
THEN candidate_family = reasoning/scaffolding
```

```text
IF important_perturbation_sensitive = true
AND irrelevant_perturbation_sensitive = false
THEN candidate_family = grounding-sensitive
```

Compare automated candidates against human gold labels.

Measure:

```text
precision
recall
macro-F1
confusion matrix
```

If the mapping is poor, **do not force automation**. Add more gold cases or redesign probes.

---

# 17. Stage 7 — Formal diagnostic set

After the mapping stabilizes:

```text
300–500 Qwen-WRONG cases
```

Process automatically.

For every case save:

```text
candidate_failure
candidate_intervention
confidence
probe_signature
```

The formal set must remain stratified.

---

# 18. Stage 8 — Targeted human audit

Humans inspect only:

```text
LOW confidence
contradictory probe results
rare visual categories
unexpected recoveries
high-impact intervention classes
benchmark anomalies
```

Suggested audit:

```text
~60–100 cases
```

This is active selection, not random annotation.

If audit disagreement is systematic, return to Stage 6.

---

# 19. Human reliability study

## Calibration

Jointly inspect:

```text
15–20 cases
```

Focus on:

```text
E2 vs E3
E4 vs E5
E6 vs E7
```

Freeze the guideline afterward.

## Independent annotation

Second annotator:

```text
56 failures
14 controls
```

No access to annotator A labels.

## Adjudication

Only disagreements require discussion.

Store:

```text
annotator_A
annotator_B
adjudicated_label
adjudication_reason
```

Use Cohen's kappa where appropriate.

As an internal go/no-go target, aim for approximately:

```text
>= 0.80 exact primary-label agreement
```

and investigate low agreement rather than hiding it.

---

# 20. Optional THPT student study

This is **not required for the core diagnosis**.

Only run it if the final diagnosis contains a clearly defined human-behavior question that the expert gold set cannot answer.

Possible study:

```text
50–80 selected VMMU items
5–8 appropriate students/item
```

Record only:

```text
answer
difficulty 1–5
which visual information was used
```

No chain-of-thought.

Use student data for:

```text
human accuracy
human difficulty
human evidence-use behavior
```

Do not use it as the sole source for E1–E7 labels.

---

# 21. Failure -> capability -> intervention matrix

| Failure | Missing capability | Candidate intervention |
|---|---|---|
| E1 Perception | visual reading | OCR / crop |
| E2 Localization | relevant-region discovery | locator / crop |
| E3 Selection | useful evidence choice | evidence pool + ranking |
| E4 Interpretation | semantic visual understanding | structured evidence / parser |
| E5 Reasoning | inference/calculation | reasoning retry / calculator |
| E6 Mapping | option mapping | deterministic normalization |
| E7 Verification | unsupported-answer detection | verifier + re-seeking |

Use **minimum sufficient intervention**.

Example:

```text
Diagnosis: E2 Localization
Candidate: crop
Test: targeted crop recovery
```

Only add OCR/parser/verifier if the evidence says crop is insufficient.

---

# 22. Evidence pool for later ViEGA

Do not store only raw OCR text.

Each evidence item should have provenance and confidence:

```json
{
  "id": "E3",
  "type": "chart_region",
  "bbox": [x1, y1, x2, y2],
  "content": "...",
  "source_tool": "chart_parser",
  "confidence": 0.87,
  "provenance": "...",
  "relevance": 0.91
}
```

Ranking dimensions:

```text
relevance
confidence
redundancy
sufficiency
source reliability
question compatibility
```

This follows the evidence-pool/grounding design in the existing ViEGA master plan and the reviewed literature.

---

# 23. Later ViEGA tool layer

Potential tools:

## OCR

For:

```text
text
numbers
labels
annotations
axis text
```

## Crop / Zoom

For:

```text
fine details
small labels
dense diagrams
traffic signs
```

## Evidence Locator

For:

```text
find the relevant chart region
find a legend
find a traffic sign
```

## Chart / Table Parser

For:

```text
structured numeric extraction
comparison
trend analysis
```

## Calculator

For:

```text
arithmetic
ratio
relative change
numerical verification
```

Only implement after diagnosis justifies the module.

---

# 24. Later ViEGA agent

```text
Image + Vietnamese Question
          |
          v
     Task Analyzer
          |
          v
   Estimate evidence need
          |
          v
  Select minimum-sufficient action
          |
    +-----+------+------+------+
    |     |      |      |      |
   OCR  Crop  Locate  Chart  Calc
    |     |      |      |      |
    +-----+------+------+------+
          |
          v
     Evidence Pool
          |
          v
    Evidence Ranking
          |
          v
   Grounded Reasoning
          |
          v
    Candidate Answer
          |
          v
      Verification
          |
      +---+---+
      |       |
     PASS    FAIL
      |       |
      v       v
    STOP   Re-seek
              |
              v
        new evidence
              |
              v
         reason again
```

Initial maximum iterations:

```text
2–3
```

---

# 25. Adaptive stopping

Stop when:

```text
Evidence sufficient
AND
Answer supported
AND
confidence above threshold
```

or:

```text
max_iterations reached
```

The objective is **minimum sufficient evidence**, not maximum tool use.

---

# 26. Main post-diagnosis experimental ladder

The existing master plan defines:

```text
B0 Direct VLM
B1 Structured Prompting
B2 Static Tool Pipeline
B3 Evidence-Seeking Agent
B4 Agent + Grounding
B5 Agent + Verification
B6 ViEGA + Adaptive Efficiency
```

This isolates contribution:

```text
B0 -> B1 : reasoning scaffolding
B1 -> B2 : tools themselves
B2 -> B3 : adaptive evidence seeking
B3 -> B4 : grounding/evidence structure
B4 -> B5 : verification/re-seeking
B5 -> B6 : adaptive stopping/efficiency
```

---

# 27. Diagnosis metrics

## Failure distribution

Report:

```text
E1–E7 frequency overall
frequency by domain
frequency by visual type
frequency by question type
```

## Co-occurrence

Examples:

```text
E2 + E5
E4 + E7
E1 + E6
```

## Probe recovery

```text
Split recovery
Structured recovery
Evidence-description recovery
Crop recovery
Oracle recovery
```

## Robustness

```text
Drop_important
Drop_irrelevant
```

## Human reliability

```text
primary-label agreement
intervention agreement
Cohen's kappa where appropriate
```

---

# 28. Intervention evaluation

For each targeted intervention measure:

```text
baseline accuracy
intervention accuracy
recovered baseline-wrong cases
newly broken baseline-correct controls
net gain
```

## Recovery rate

```text
Recovery Rate
=
# baseline-wrong cases fixed
/
# baseline-wrong cases targeted
```

## Regression rate

```text
Regression Rate
=
# baseline-correct controls made wrong
/
# baseline-correct controls targeted
```

These two numbers are central to proving that ViEGA helps rather than merely changes model behavior.

---

# 29. Statistical protocol

For paired classifications on the same items, use appropriate paired tests such as:

```text
McNemar test
```

For uncertainty on accuracy/recovery:

```text
paired bootstrap
```

Report:

```text
point estimate
confidence interval
effect size
```

Never write “statistically significant” without actually performing the test.

---

# 30. Benchmark discipline

Do not:

```text
train directly on VMMU answers
cherry-pick prompts on the final test set
choose checkpoints by final VMMU score
repeat experiments until one looks best and report only it
```

Use a locked development subset when needed.

The final VMMU evaluation must remain a clean final test.

---

# 31. Required artifacts

```text
diagnosis/
├── README.md
├── data/
│   ├── failure_universe.jsonl
│   ├── failure_universe.csv
│   ├── gold_failures.csv
│   ├── gold_controls.csv
│   └── formal_diagnostic_set.csv
├── probes/
│   ├── split_mm/
│   ├── structured/
│   ├── evidence_description/
│   ├── removal/
│   ├── replacement/
│   └── chart_perturbation/
├── annotations/
│   ├── gold_annotations.csv
│   ├── annotator_A.csv
│   ├── annotator_B.csv
│   └── adjudication.csv
├── schemas/
│   ├── failure_schema.json
│   ├── probe_schema.json
│   └── evidence_schema.json
├── reports/
│   ├── diagnosis_summary_v1.md
│   ├── failure_distribution.csv
│   ├── probe_recovery.csv
│   ├── agreement_report.md
│   └── failure_to_intervention.csv
└── scripts/
    ├── build_failure_universe.py
    ├── stratify_cases.py
    ├── run_probes.py
    ├── build_gold_set.py
    ├── analyze_probe_signatures.py
    ├── evaluate_diagnosis.py
    └── generate_report.py
```

---

# 32. Canonical schemas

## Failure record

```json
{
  "sample_id": "...",
  "domain": "...",
  "visual_type": "...",
  "question_type": "...",
  "ground_truth": "C",
  "qwen_answer": "A",
  "qwen_valid": true,
  "technical_failure": false,
  "qwen_raw_output": "...",
  "gemini_flash_correct": true,
  "qwen_normal_correct": false
}
```

## Probe record

```json
{
  "sample_id": "...",
  "probe": "split_mm",
  "answer": "C",
  "correct": true,
  "recovered": true,
  "latency": 0.0,
  "tokens": 0
}
```

## Human gold

```json
{
  "sample_id": "...",
  "required_evidence": "...",
  "primary_failure": "E2",
  "evidence_dependency": "ED1",
  "minimal_intervention": "CROP_ZOOM",
  "confidence": "HIGH"
}
```

---

# 33. Exact Day-1 execution order

## Block 1 — Freeze the baseline

```text
1. Locate final Qwen predictions.
2. Re-run/verify evaluator on the final outputs.
3. Build failure_universe.
4. Separate technical failures.
5. Print domain/visual/task counts.
6. Save the manifest.
```

**Stop condition:** counts reconcile with the final benchmark result.

---

## Block 2 — Implement minimal probes

Implement first:

```text
P1 Split-MM
P2 Structured reasoning
P3 Neutral evidence description
```

Do not begin with every perturbation.

**Stop condition:** 10 manually inspected examples produce valid outputs, no ground-truth leakage, and reproducible logs.

---

## Block 3 — Probe pilot

Run on:

```text
50–80 failures
```

covering multiple domains and visual types.

Goal:

> determine which behavioral signatures are informative enough to justify human annotation.

Do not scale to all failures before checking the pilot.

---

## Block 4 — Human calibration

Jointly annotate:

```text
15–20 cases
```

using only H1–H5.

Resolve:

```text
E2 vs E3
E4 vs E5
E6 vs E7
```

Freeze the guideline.

---

## Block 5 — Gold set

Construct:

```text
168 failures
56 matched controls
```

Run human gold annotation.

---

## Block 6 — Targeted counterfactuals

Using human-identified evidence, run:

```text
crop
oracle evidence
removal
replacement
```

Add chart/value perturbation where relevant.

---

## Block 7 — Validate automated diagnosis

Compare:

```text
automatic probe signature
vs
human gold
```

Build an interpretable decision tree/rule system.

**Go/no-go:** if the rules do not reproduce the gold diagnosis adequately, revise probes/gold labels before scaling.

---

## Block 8 — Scale

Only after validation:

```text
300–500 formal diagnostic failures
```

Then conduct targeted human audit.

---

# 34. Final go/no-go criteria

Do not start full ViEGA implementation until all are true:

```text
[ ] Qwen failure universe is clean and reproducible.
[ ] Technical failures are separated from reasoning failures.
[ ] Human gold guideline is stable.
[ ] Primary-failure agreement is acceptable.
[ ] Probe signatures have useful predictive value.
[ ] Counterfactuals support important bottleneck hypotheses.
[ ] Each major intervention has a clear recovery test.
[ ] Matched correct controls exist for regression testing.
```

If one of these is false, remain in diagnosis.

---

# 35. Final scientific story

The diagnosis should produce evidence in this exact chain:

```text
Qwen failure
     |
     v
behavioral probe
     |
     v
candidate mechanism
     |
     v
human semantic validation
     |
     v
counterfactual test
     |
     v
recoverable failure class
     |
     v
minimum intervention
     |
     v
ViEGA module
     |
     v
measured recovery on Qwen
```

The thesis should ultimately be able to say something stronger than:

> “ViEGA improves the accuracy.”

It should be able to show:

> **“We diagnosed recurring Qwen failures, identified the evidence/capability bottleneck, introduced the corresponding minimum intervention, and measured how many baseline failures it recovered while monitoring regression and efficiency.”**

---

# 36. Literature-to-implementation map

| Source | Idea adopted | Where implemented |
|---|---|---|
| VMMU | Integrated-MM / Split-MM, visual-removal and text/visual ablations | Stage 2–5 diagnosis |
| Grounded Chain-of-Thought | answer/evidence consistency, grounded evidence representation | human gold, oracle evidence, later grounding |
| See It, Say It, Sorted | dynamic evidence seeking, evidence pool, uncertainty-triggered intervention | probe design, later adaptive agent |
| ARM-Thinker | think-act-observe, crop/retrieval, evidence memory, verification | later ViEGA loop |
| VISTA-Gym / VISTA-R1 | explicit tool/action/observation interfaces and conditional tool use | later tool layer/agent |
| ChartR | reasoning/error analysis and visual perturbation | counterfactual stage |
| ORCA | routing/verification can fail; conditional verification | later router/verifier ablation |
| ChartNet / ViInfographicVQA | structured chart/document evidence | evidence schema / parser |
| ToolsRL | tool-use objective design | later tool-policy work |
| MACT | adaptive test-time computation | later efficiency stage |

These are **methodological inspirations**. Do not claim agentic visual grounding, evidence verification, or tool use as novel by themselves.

---

# 37. Final operating principle

> **Do not build a tool because a paper used the tool. Build a tool because Qwen's failure diagnosis shows a recurring missing capability, a controlled experiment supports the hypothesis, and the tool has a measurable recovery criterion.**

The output of Failure Diagnosis v1 is therefore not merely a table of errors. It is a **validated map from Qwen failure -> missing capability -> intervention**, which becomes the evidence-based specification for ViEGA.
