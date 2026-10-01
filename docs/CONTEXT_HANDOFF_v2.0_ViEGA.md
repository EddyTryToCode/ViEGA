# CONTEXT HANDOFF v2.0 — ViEGA / VMMU
## Post-Progress-Report State, Methodological Problems, Research Reframing, and Next-Step Plan

**Status date:** 2026-09-28  
**Latest formal progress report:** 2026-09-23  
**Language:** Vietnamese  
**Project:** Vietnamese Multimodal Reasoning — Failure Diagnosis and Adaptive Intervention  
**Framework:** ViEGA — Vietnamese Evidence-Grounded Agent / Diagnosis-driven Adaptive Intervention  
**Benchmark:** VMMU  
**Current primary model:** Qwen3-VL-8B-Thinking  
**External reference model:** Gemini 3.8 Flash  
**Researcher:** Hoàng Minh Quyền — 23020421 — UET / Viện Trí tuệ Nhân tạo

---

# 0. PURPOSE OF THIS HANDOFF

This document is the canonical continuation context after the previous long conversation reached the practical chat-length boundary and after the researcher completed an important progress-report presentation.

The new conversation should treat this file as the current project state and should **not reset the project to the original motivation stage**.

The project has already progressed through:

```text
Research framing
    ↓
Literature / novelty mapping
    ↓
VMMU reproduction + evaluation infrastructure
    ↓
Qwen baseline(s)
    ↓
Frontier reference
    ↓
Evaluation audit / parser corrections
    ↓
Failure universe
    ↓
Human annotation
    ↓
Benchmark-quality audit
    ↓
Failure taxonomy
    ↓
Diagnostic probe design
    ↓
P2 Structured Reasoning pilot
    ↓
Progress report presentation
    ↓
IMPORTANT FEEDBACK:
    generalize the research problem
    strengthen literature grounding
    ↓
CURRENT PHASE:
    reframe the problem before blindly adding experiments
```

The most important immediate instruction for the next conversation is:

> **Do not respond to the lecturer's “make the problem more general” feedback by blindly adding more models, more tools, RL, multi-agent systems, or datasets. First reframe the research question and rebuild the literature/benchmark/experimental map around the general problem.**

---

# 1. CORE RESEARCH IDEA — CURRENT FORM

## 1.1 Original framing

The project initially centered on a practical diagnosis-and-intervention question around VMMU:

> When a VLM fails on a Vietnamese multimodal task, what does it actually need to solve it?

The intended loop was:

```text
Baseline
  ↓
Failure Diagnosis
  ↓
Capability Gap
  ↓
Minimum Useful Intervention
  ↓
Intervention
  ↓
Verification
  ↓
Adaptive Controller (ViEGA)
```

The central methodological principle remains:

> **Do not assume the remedy before diagnosing the failure.**

ViEGA is an **intervention hypothesis / systems framework**, not an assumption that every failure requires OCR, cropping, more reasoning, a stronger model, or another tool.

---

## 1.2 NEW IMPORTANT FEEDBACK FROM PROGRESS PRESENTATION

After the latest progress presentation, the supervising lecturer explicitly advised:

1. **Make the problem more general.**
2. **Reference the literature more strongly.**
3. The lecturer also directly told the researcher that the current attempt at novelty was not yet strong enough / mature enough.

This feedback should be treated as a **research-framing problem**, not as proof that the entire project is invalid.

The correct response is to elevate the research question from:

> “How do we improve Qwen3-VL-8B-Thinking on VMMU?”

or a similarly VMMU-specific statement,

to a more general multimodal-reasoning problem such as:

> **When a multimodal reasoning model fails, how can we diagnose the missing capability and select the minimum effective intervention?**

VMMU should then be positioned as:

> **a primary testbed / case study / controlled benchmark for the general problem**

rather than:

> **the definition of the research problem itself.**

---

# 2. CURRENT GENERAL RESEARCH FRAMING TO INVESTIGATE

A promising generalized structure is:

```text
GENERAL PROBLEM
Multimodal reasoning models fail for heterogeneous reasons
                    ↓
Need failure diagnosis
                    ↓
Identify capability gap
                    ↓
Select minimum effective intervention
                    ↓
Measure recovery + reliability + cost
                    ↓
Learn / design an adaptive controller
```

Potential generic capability families:

```text
Perception
Localization
Evidence selection
Evidence interpretation / representation
Reasoning
Answer mapping
Verification
Tool selection / tool execution
```

Potential generic intervention families:

```text
OCR
Crop / zoom
Evidence localization
Evidence selection / retrieval
Structured evidence
Chart/table parsing
Calculator
Structured reasoning
Stronger reasoning model
Verification
Re-seeking
Multi-tool escalation
```

The scientific object of interest is therefore:

```text
MODEL FAILURE
    ↓
WHAT CAPABILITY IS MISSING?
    ↓
WHAT IS THE SMALLEST USEFUL ACTION?
    ↓
DOES THAT ACTION RECOVER THE ANSWER?
    ↓
CAN THE SYSTEM LEARN TO CHOOSE THAT ACTION?
```

This mapping is the most important conceptual asset of the project.

---

# 3. WHY THE GENERALIZATION FEEDBACK MATTERS

The current project risks being interpreted as:

```text
one benchmark
+
one main model
+
one taxonomy
+
one intervention prompt
```

A skeptical reviewer could reasonably ask:

- Does the taxonomy generalize beyond VMMU?
- Are these failures specific to Qwen3-VL-8B-Thinking?
- Are the “interventions” merely benchmark-specific prompt tricks?
- Would the same diagnostic patterns appear on charts, documents, diagrams, or other visual QA settings?
- Is ViEGA actually a general decision framework, or just a pipeline tuned to VMMU?
- Is the novelty a combination of already-known agentic components rather than a new scientific insight?

The next stage must answer these questions.

---

# 4. VMMU: BENCHMARK FACTS TO PRESERVE

The current VMMU description from the project's source material:

- 2,548 questions
- 7 domains:
  - Mathematics
  - Physics
  - Chemistry
  - Biology
  - Geography
  - Driving Test
  - IQ
- Primarily Integrated-MM
- Vietnamese question text, options, and visual evidence are integrated in the task image
- Multiple-choice throughout, with a small (~1%) multi-answer portion
- Scoring must correctly handle single-answer and set-based multi-answer questions
- Do not infer answer from option-label frequency/content
- Ignore LaTeX braces when normalizing labels

The VMMU paper source used by the project is:

```text
2508.13680v4(1).pdf
```

The source material reports:

- Human Average: 66.54%
- Human Best: 99.60%
- These figures are estimated from official Vietnamese national high-school graduation-exam score distributions rather than direct testing of every VMMU item
- Vietnamese OCR was reported as already strong:
  - mean BLEU 89.01%
  - F1 94.30%
  - CER 6.59%
  - WER 9.33%
- The paper argues remaining failure is substantially related to multimodal grounding and downstream reasoning, not OCR alone
- Splitting question/options from visual evidence improves performance by roughly 6 points on average
- English translation reduces accuracy by roughly 2 points
- Removing visual evidence reduces accuracy but leaves performance above random, suggesting text priors / exam heuristics can sometimes substitute for actual visual grounding

Important conceptual interpretation:

```text
OCR is a useful tool,
but:
“OCR is the whole problem”
is NOT the project hypothesis.
```

---

# 5. CRITICAL SOURCE / CITATION ISSUE

During the progress presentation, several people criticized the use of VMMU without clear citation.

This is an actionable and legitimate presentation/research-documentation issue.

Current requirement:

- Every slide using VMMU benchmark facts should visibly cite the source.
- The thesis should include the VMMU paper in References.
- Numerical claims about benchmark composition or reported human/model results must be traceable to the source.
- Do not state that the VMMU benchmark is “wrong” globally unless a systematic benchmark audit has actually been performed.
- Distinguish:
  - benchmark-source claims,
  - project-generated evaluation results,
  - project-generated annotation/audit findings,
  - external claims from literature.

Recommended slide notation:

```text
VMMU [Author(s), 2025; arXiv:2508.13680]
```

and a full bibliography entry in the thesis.

---

# 6. IMPORTANT BASELINE NUMBER HISTORY — DO NOT MIX

There are several generations of reported scores in the project history. They must be treated as separate states until a final baseline ledger is frozen.

## Earlier deck

The first progress deck contained:

```text
Qwen3-VL-8B = 46.82%
Gemini 3.8 Flash = 91.13%
```

This was shown in the original presentation.

The same deck also contains an older audit-related comparison:

```text
Qwen 8B: 43.21% → 46.82%
Gemini 3.8: 46.27% → 85.13%
```

and says 996 predictions changed after rescoring.

These numbers are **historical deck values** and must not be mixed into the current headline baseline without provenance.

---

## Previous handoff state

The earlier handoff described:

```text
Qwen3-VL-8B-Thinking ≈ 65.1%
Gemini 3.8 Flash ≈ 91.13%
```

with a recovery gate for null/problematic cases.

This is also historical relative to the latest progress report.

---

## Latest progress-report state

The latest formal progress report states:

```text
Qwen3-VL-8B-Thinking = 66.25%
VMMU = 2,548 samples
Valid rate = 100%
Avg completion tokens = 5,249.5
```

Domain accuracy:

```text
Math          84.0%
Geography     75.9%
Chemistry     68.2%
DrivingTest   59.1%
Physics       58.5%
Biology       55.1%
IQTest        49.2%
```

The latest report is therefore the current working baseline for the progress-report narrative.

However:

> **Before thesis publication, build a single baseline ledger containing exact model checkpoint/version, prompt, generation settings, parser/evaluator version, run ID, recovery status, and exact prediction artifact for every headline number.**

Do not silently merge 46.82, 65.1, and 66.25 into one “baseline story.”

---

# 7. CURRENT EXTERNAL REFERENCE STATUS

The latest progress report states:

```text
Gemini 3.8 Flash ≈ 91.2%
Full VMMU run: 2,548
```

The earlier deck used 91.13%.

Treat these as historical variants until the exact final Gemini artifact and evaluator version are frozen.

The project also previously considered Gemini 3.1 Pro:

```text
~70.3% on ~101 samples
```

but:

> **Gemini 3.1 Pro full benchmark should NOT be launched simply to add another number.**

It should only be used if a clearly defined scientific question requires a stronger reasoning reference.

Gemini must NOT be treated as:

```text
diagnosis ground truth
```

Gemini should remain:

```text
external reference
cross-model capability signal
auxiliary evidence
```

Do not infer failure mechanism from cross-model agreement/disagreement alone.

---

# 8. FAILURE UNIVERSE — CURRENT NUMBERS

Current failure-universe report:

```text
Total VMMU samples = 2,548
Qwen failures = 860
Error rate = 33.75%
```

Current domain composition:

```text
Biology       153  = 17.79%
DrivingTest   150  = 17.44%
Physics       150  = 17.44%
IQTest        122  = 14.19%
Geography     116  = 13.49%
Chemistry      96  = 11.16%
Math           73   = 8.49%
Total         860  = 100%
```

Current visual composition:

```text
diagram                  266  = 30.93%
symbolic_or_abstract    208  = 24.19%
chart                    162  = 18.84%
table                    134  = 15.58%
traffic_scene             54  =  6.28%
multi_region              29  =  3.37%
photo                      7  =  0.81%
Total                    860
```

Current question-type composition:

```text
rule_based      411 = 47.79%
multi_step      369 = 42.91%
comparison       25 =  2.91%
trend            19 =  2.21%
spatial          14 =  1.63%
numerical        14 =  1.63%
lookup            8 =  0.93%
Total            860
```

Current domain × visual matrix:

```text
Biology:
  chart 25
  diagram 97
  multi_region 6
  photo 0
  symbolic_or_abstract 1
  table 24
  traffic_scene 0
  total 153

Chemistry:
  chart 20
  diagram 29
  multi_region 3
  photo 1
  symbolic_or_abstract 14
  table 29
  traffic_scene 0
  total 96

DrivingTest:
  chart 0
  diagram 9
  multi_region 0
  photo 5
  symbolic_or_abstract 82
  table 0
  traffic_scene 54
  total 150

Geography:
  chart 52
  diagram 0
  multi_region 0
  photo 0
  symbolic_or_abstract 1
  table 63
  traffic_scene 0
  total 116

IQTest:
  chart 0
  diagram 8
  multi_region 1
  photo 0
  symbolic_or_abstract 110
  table 3
  traffic_scene 0
  total 122

Math:
  chart 2
  diagram 56
  multi_region 0
  photo 0
  symbolic_or_abstract 0
  table 15
  traffic_scene 0
  total 73

Physics:
  chart 63
  diagram 67
  multi_region 19
  photo 1
  symbolic_or_abstract 0
  table 0
  traffic_scene 0
  total 150
```

Important methodological note:

> These are **failure composition statistics**, not failure-rate comparisons across categories.

For a true domain failure rate:

```text
Failure Rate(domain)
    =
# Qwen failures in domain
/
# all benchmark samples in domain
```

The denominator must be the full population.

Do not claim that “Biology is harder than Math” merely because Biology contributes more failures.

Also note:

> Domain and visual type are partly confounded in VMMU. Examples:
> DrivingTest strongly maps to traffic_scene / symbolic cases;
> Geography strongly maps to chart/table;
> IQTest heavily maps to symbolic/abstract.

Therefore domain and visual type must be disentangled carefully in statistical interpretation.

---

# 9. CROSS-MODEL COMPARISON — CURRENT FAILURE SET

Current 860-failure comparison table:

```text
qwen_wrong_flash_correct = 691
qwen_wrong_flash_wrong   = 169
total                     = 860
```

Thus:

```text
Qwen wrong + Gemini correct ≈ 80.35%
Qwen wrong + Gemini wrong   ≈ 19.65%
```

Domain breakdown:

```text
Biology       119 / 34 / 153
Chemistry      75 / 21 / 96
DrivingTest   136 / 14 / 150
Geography     100 / 16 / 116
IQTest         87 / 35 / 122
Math           52 / 21 / 73
Physics       122 / 28 / 150
```

Interpretation:

```text
Useful as cross-model capability signal.
Not diagnosis ground truth.
```

Do NOT say:

```text
Gemini correct => Qwen perception failure
Gemini wrong   => Qwen reasoning failure
```

That causal inference is not valid.

---

# 10. IMPORTANT OVERLAP DISCREPANCY

The older handoff / older deck reported full-benchmark overlap:

```text
Both correct                      1129
Qwen correct + Gemini wrong         64
Qwen wrong + Gemini correct       1193
Both wrong                         162
Total                             2548
```

The current 860-failure table has:

```text
Qwen wrong + Gemini wrong = 169
```

This is a discrepancy of 7 cases.

Possible causes may include:

- evaluator/version change,
- recovered outputs,
- different Gemini run,
- different filtering,
- different benchmark snapshot,
- changed parser behavior,
- changed prediction artifact.

Do NOT silently reconcile this.

Before publication, create a **prediction provenance ledger** and identify the exact artifact/config behind:

```text
162
vs
169
```

The thesis should use only one clearly defined frozen version.

---

# 11. PREVIOUS NULL/RECOVERY CONTEXT

Earlier project state identified:

```text
Qwen3-VL-8B-Thinking:
62 null/problematic cases

Gemini 3.8 Flash:
1 null/problematic case
```

Recovery policy:

```text
do not diagnose null technical causes as E1-E7
do not manually guess answers
do not reveal ground truth
success = existing parser can extract valid answer
```

Recovery strategy:

```text
same image
same benchmark prompt
same answer format
retry only affected cases
parse immediately
stop once valid answer is obtained
preserve provenance
merge only affected records
recompute clean baseline
```

Qwen local recovery preferred:

```text
WSL2
Ubuntu
NVIDIA CUDA
llama.cpp
Qwen3-VL-8B-Thinking Q4_K_M
single slot
adequate context
```

The old handoff suggested max 3 attempts/sample, but importantly:

> **Three attempts is a ceiling, not a requirement.**

Operationally:

```text
Attempt 1
  ↓
parser success?
  yes → stop
  no
  ↓
Attempt 2
  ↓
parser success?
  yes → stop
  no
  ↓
Attempt 3 (last resort)
```

If the current 66.25% baseline is already a clean, exact, post-recovery baseline, do not re-run this recovery process merely because it exists in historical context.

First inspect the current prediction artifacts.

---

# 12. HUMAN GOLD ANNOTATION — CURRENT STATE

Current progress report:

```text
224 annotated cases
168 failure
56 control
7 domains × 32 samples/domain
single annotator = thesis author
```

Annotation fields:

```text
H1 — Required Evidence
H2 — Primary / Secondary Failure
H3 — Evidence Dependency
H4 — Minimal Intervention
H5 — Confidence
```

Supporting tool:

```text
annotation_viewer.html
```

Capabilities:

- load images from local folder
- display model answer / GT / comparison tag
- inspect reasoning output
- modal for long output
- CSV import/export
- sample navigation

The research principle:

> **Human-validated, machine-scaled diagnosis.**

Do NOT manually annotate every failure in the entire 860 set unless a strong reason emerges.

---

# 13. BENCHMARK QUALITY FINDING

Within the 224 annotated subset:

```text
questionable_ground_truth = 22 / 224 = 9.8%
```

Within the 168 cases initially treated as failures:

```text
CORRECT_CONTROL / benchmark-questionable = 20 / 168 = 11.9%
```

For the annotated Math subset:

```text
11 / 24 = 45.8%
```

This means:

> Among the 24 Math items selected into the annotated failure subset, 11 were judged to have benchmark/ground-truth issues.

It does NOT mean:

> 45.8% of the full Math benchmark is wrong.

This distinction must be preserved everywhere.

After removing those questionable cases:

```text
168 initial failure cases
-
20 benchmark-questionable cases
=
148 real model failures
```

The project then reported preliminary error labels for the 148 real failures:

```text
UNCERTAIN        108 = 73.0%
E5 Reasoning      27 = 18.2%
E4 Interpretation  7 =  4.7%
E1 Perception      5 =  3.4%
E2 Localization    1 =  0.7%
```

Important:

> This is not yet a definitive taxonomy of all 860 failures.

> 73% of the 148 real annotated cases remain UNCERTAIN.

---

# 14. CURRENT FAILURE TAXONOMY E1-E7

Use the following taxonomy for direct baseline failures:

```text
E1 — Perception Error
E2 — Localization Error
E3 — Evidence Selection Error
E4 — Evidence Interpretation Error
E5 — Reasoning Error
E6 — Answer Mapping Error
E7 — Verification Failure
```

Definitions:

### E1 — Perception
Required visual fact is misread or missed.

Examples:

```text
3 → 8
2 objects → 3 objects
wrong symbol
missed visual cue
```

### E2 — Localization
Required evidence exists, but model fails to locate/focus on relevant region.

### E3 — Evidence Selection
Model chooses irrelevant or insufficient evidence.

### E4 — Evidence Interpretation
Model accesses correct evidence but misunderstands its meaning/relation.

### E5 — Reasoning
Relevant evidence is available and understood, but logical/mathematical inference is wrong.

### E6 — Answer Mapping
Underlying conclusion is correct but final option/label is wrong.

### E7 — Verification
Answer is unsupported or contradictory, but model fails to detect this before committing.

Primary-label rule:

> The primary failure should be the earliest plausible bottleneck in the causal chain.

Allow:

```text
UNCERTAIN
```

when evidence is insufficient.

Do not force E1-E7.

---

# 15. CRITICAL DIAGNOSIS STATUS

Current reported pattern:

```text
E5 Reasoning = largest definitive label among currently resolved real failures
```

BUT:

```text
108 / 148 = 73.0%
```

are still UNCERTAIN.

Therefore:

> **The project has not yet established the final failure distribution.**

This is a key scientific limitation and should be stated openly.

Do NOT say:

```text
“Reasoning causes most of the 860 failures.”
```

Say:

```text
“E5 is the largest category among the currently definitive annotated real failures, while most annotated cases remain unresolved.”
```

Next task:

```text
CoT / output deep-dive
→ resolve UNCERTAIN
→ improve taxonomy reliability
```

---

# 16. P2 STRUCTURED REASONING PILOT — CURRENT RESULT

P2:

> Re-submit a failure case to Qwen-Thinking with a structured reasoning scaffold and measure whether the model can recover.

Pilot:

```text
n = 50 random failure cases
recovered = 15
not recovered = 35

Observed recovery rate = 30.0%
```

Approximate exact-binomial 95% CI:

```text
17.9% – 44.6%
```

Important:

> The 30.0% is an observed pilot proportion, not “a score compared to another model.”

It estimates the recovery probability for a similar failure population, but uncertainty is large because n=50.

The 19%-44% interval used in an earlier draft was not tied explicitly to a calculation method and should not be reused without specifying the interval method.

Recommended reporting:

> **Observed recovery: 30.0% (15/50), 95% CI 17.9%–44.6% using the exact binomial / Clopper–Pearson interval.**

---

# 17. P2 DOMAIN RESULTS

Pilot P2 recovery by domain:

```text
Chemistry       4/6 = 66.7%
Biology         4/8 = 50.0%
Math            2/5 = 40.0%
Physics         2/8 = 25.0%
Geography       1/7 = 14.3%
DrivingTest     1/8 = 12.5%
IQTest          1/8 = 12.5%
```

Interpretation:

```text
Signal only.
Do not over-interpret due to tiny per-domain n.
```

Potential hypothesis:

> Structured reasoning may help more on certain task types where sufficient evidence is already present but conversion of evidence into a solution is difficult.

However:

> P2 recovery DOES NOT equal E5 diagnosis.

Structured prompting can also improve:

- evidence organization,
- attention,
- self-checking,
- answer commitment,
- output formatting.

This is a major threat to causal interpretation.

---

# 18. IMPORTANT P2 VALIDITY ISSUE TO ADDRESS NEXT

The current P2 needs an ablation / decomposition.

Possible explanation of recovery:

```text
A. actual reasoning scaffold effect
B. better evidence organization
C. forced answer commitment
D. output-format/parser effect
E. retry/randomness effect
F. hidden interaction among A-E
```

Therefore, before treating P2 as a clean causal intervention, consider controlled variants:

```text
P2-A: neutral retry / same prompt, no added structure
P2-B: final-answer commitment instruction only
P2-C: structured reasoning scaffold
P2-D: structured reasoning + explicit verification
```

The exact design must be based on the current P2 prompt and inference settings.

The scientific question becomes:

> **Is the gain caused by structured reasoning itself, or simply by retry / output commitment / formatting?**

This is especially important because the project's scientific claim is about minimum useful intervention.

---

# 19. DIAGNOSTIC PROBES — CURRENT FRAMEWORK

Candidate automated probes:

```text
P0 — original Integrated-MM condition
P1 — Split-MM condition
P2 — structured observable reasoning output
P3 — neutral evidence description without answer leakage
P4 — relevant evidence removal
P5 — irrelevant-region perturbation
P6 — evidence replacement
P7 — chart/value perturbation
```

Broader experimental ladder:

```text
C0 = Direct Image + Question
C1 = Text-only Question
C2 = Relevant evidence crop / relevant region
C3 = Structured neutral visual evidence
C4 = Oracle relevant evidence, no answer leakage
C5 = Knowledge control
C6 = Stronger reasoning
```

Do NOT blindly run expensive oracle evidence experiments on all 860 failures.

Preferred order:

```text
lower-cost behavioral probes
    ↓
human gold validation
    ↓
targeted counterfactuals
    ↓
intervention tests
```

---

# 20. DIAGNOSTIC LOGIC

Examples:

```text
Direct wrong + oracle correct
→ evidence / grounding / representation becomes a strong candidate
```

```text
Direct wrong + oracle wrong + stronger reasoner correct
→ reasoning becomes a stronger candidate
```

```text
Direct wrong + all controls wrong
→ unresolved / mixed / difficult
```

These are **hypothesis generators**, not automatic labels.

A probe signature must be validated against human gold and intervention outcomes.

---

# 21. DIAGNOSTIC MAPPING — CURRENT DESIGN PRINCIPLE

Build an interpretable rule system first.

Do NOT begin with a learned classifier.

Example:

```text
IF split_recovery = true
AND evidence_recovery = true
AND structured_recovery = false
THEN candidate_family = evidence/integration
```

Another:

```text
IF split_recovery = false
AND evidence_recovery = false
AND structured_recovery = true
THEN candidate_family = reasoning/scaffolding
```

Another:

```text
IF important_perturbation_sensitive = true
AND irrelevant_perturbation_sensitive = false
THEN candidate_family = grounding-sensitive
```

Then compare automated candidate labels against human gold with:

```text
precision
recall
macro-F1
confusion matrix
```

If poor:

```text
add gold
or
redesign probes
```

Do not force a bad mapping merely to scale.

---

# 22. FORMAL DIAGNOSTIC SET — PREVIOUS PLAN

After calibration:

```text
300–500 Qwen-WRONG cases
```

Each record:

```text
sample_id
candidate_failure
secondary_candidate
candidate_intervention
confidence
probe_signature
```

The cases should be stratified by:

```text
domain
visual type
question/task type
```

Do not just take the first 500 failures.

After machine scaling, targeted human audit:

```text
~60–100 cases
```

Prioritize:

```text
low confidence
probe conflicts
human-machine disagreement
rare failure families
high-impact intervention candidates
unexpected behavior
```

---

# 23. STATIC INTERVENTION LIBRARY

Candidate mapping:

```text
Perception / OCR
→ crop / zoom / OCR

Evidence / grounding
→ relevant crop / evidence retrieval

Representation
→ structured description / table / graph representation

Knowledge
→ domain retrieval / knowledge augmentation

Reasoning
→ Thinking / stronger reasoner / structured reasoning

Modality conflict
→ evidence reconciliation / contradiction check

Verification
→ second opinion / verifier
```

Core scientific comparison:

> Samples diagnosed as failure type X should benefit more from intervention X than from unrelated/random interventions.

That is stronger than:

> “Intervention improved overall accuracy.”

---

# 24. VIEGA ARCHITECTURE

Current target concept:

```text
Input: Vietnamese question + image
           |
           v
      Task Analyzer
           |
           v
  Evidence-Seeking Agent
      /    |     |      \
    OCR   Crop Locator Parser
                    \
                  Chart/Table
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
         /       \
        /         \
   supported      fail
      |             |
     STOP       Re-seek / Retry
```

Evidence Pool is NOT a raw OCR dump.

Suggested fields:

```text
id
type
bbox
content
source_tool
confidence
provenance
relevance
```

Potential action space:

```text
ANSWER
SEARCH_EVIDENCE
LOCATE
OCR
CROP
PARSE_CHART
PARSE_TABLE
CALCULATE
VERIFY
STOP
```

Adaptive stopping:

```text
evidence sufficient
AND
answer supported
AND
confidence high enough
```

or controlled intervention budget exhausted.

---

# 25. LITERATURE / NOVELTY PROBLEM — NOW A HIGH PRIORITY

The lecturer specifically requested broader framing and more references.

The project has already reviewed several recent agentic multimodal papers. These must not be claimed as novel.

Previously discussed literature:

### Grounded Chain-of-Thought (CVPR 2026)
Useful:
- step-wise grounded reasoning
- visual cue localization
- bounding boxes
- answer/grounding consistency

Do NOT claim grounded CoT or answer-grounding consistency as project novelty.

### See It, Say It, Sorted (CVPR 2026)
Useful:
- uncertainty-triggered tool calls
- dynamic evidence pool
- iterative evidence seeking
- adaptive extraction
- re-seeking / stopping

Do not simply rebrand these as new.

### ARM-Thinker
Useful:
- think-act-observe loop
- crop / zoom
- retrieval
- memory / provenance map
- verification
- re-seeking

Do not claim agentic multimodal reasoning itself as novel.

### VISTA-Gym / VISTA-R1
Useful:
- standardized tool APIs
- explicit action space
- tool-integrated VLM loop
- trajectory logging

RL / GRPO should remain optional.

### ChartR
Useful:
- chart reasoning robustness
- evidence/value perturbation
- error propagation

### ORCA
Useful:
- router / specialist / verification
- warning that routing and verification can fail
- over-refinement can hurt

### ChartNet / ViInfographicVQA
Useful for structured intermediate chart/infographic evidence.

### ToolsRL / MACT
Potentially useful later for adaptive test-time compute/tool selection.

---

# 26. REVISED NOVELTY POSITION — WORKING HYPOTHESIS, NOT YET PROVEN

Do NOT claim:

```text
agentic visual grounding
visual evidence verification
grounded CoT
adaptive tool use
```

as standalone novel concepts.

A more defensible potential contribution framing:

1. **Failure-diagnosis formulation** for multimodal reasoning models.
2. Empirical characterization of what capability is missing on model failures.
3. Controlled mapping from diagnosis to the **minimum effective intervention**.
4. Adaptive evidence-seeking/intervention in visual reasoning settings.
5. An evaluation protocol measuring:
   - accuracy
   - recovery
   - diagnostic validity
   - reliability
   - latency
   - cost
   - selective computation
6. Optional domain/model adaptation only after a concrete capability gap is identified.

However:

> This contribution framing still needs a new literature map and broader empirical validation before being presented as established novelty.

---

# 27. WHAT “GENERALER PROBLEM” COULD MEAN — NEXT RESEARCH TASK

Do not arbitrarily add datasets.

First identify possible dimensions of generality:

### Axis A — Across benchmarks
Example:
- VMMU
- another multimodal reasoning benchmark
- chart/document/diagram QA benchmark

Question:
> Does the failure taxonomy / intervention mapping transfer?

### Axis B — Across models
Example:
- Qwen3-VL-8B-Thinking
- Qwen3-VL-8B-Instruct
- another open-weight multimodal model

Question:
> Are the same capability gaps observable across models?

### Axis C — Across task types
Example:
- educational VQA
- chart reasoning
- document reasoning
- diagram reasoning

Question:
> Is diagnosis tied to VMMU or general multimodal reasoning?

### Axis D — Across intervention types
Question:
> Does diagnosis predict the intervention that is useful?

This may be more scientifically important than simply adding more model scores.

The next conversation should decide which axis(es) can be added with realistic time/compute.

---

# 28. MOST IMPORTANT STRATEGIC REFRAME

Potential thesis structure:

```text
GENERAL RESEARCH PROBLEM
Failure diagnosis for multimodal reasoning
            |
            +-----------------------------+
            |                             |
      VMMU case study               Cross-setting validation
            |                             |
      860 failure universe        another model or benchmark
            |
      human gold
            |
      counterfactual probes
            |
      diagnosis → intervention
            |
          ViEGA
```

This is likely a much stronger response to the lecturer than simply:

```text
VMMU
+
more models
+
more tools
```

---

# 29. CURRENT SUCCESS CLAIMS THAT ARE SAFE TO PRESENT

Safe current claims:

```text
1. A full VMMU evaluation pipeline exists.
2. A current Qwen3-VL-8B-Thinking full evaluation reports 66.25%.
3. An 860-case Qwen failure universe has been constructed.
4. Failure population is heterogeneous by domain, visual type, and question type.
5. A 224-case human annotation set has been created.
6. Benchmark-quality issues were detected in a nontrivial annotated subset.
7. An E1-E7 taxonomy exists and has been operationalized.
8. P2 Structured Reasoning recovered 15/50 pilot cases.
9. P2 therefore provides an intervention signal worth testing further.
10. The project is moving from benchmark optimization toward diagnosis-driven intervention.
```

---

# 30. CLAIMS THAT ARE NOT YET SAFE

Do NOT claim yet:

```text
1. E5 causes most of the 860 failures.
2. 9.8% of the full VMMU dataset is incorrect.
3. P2 has a 30% true recovery rate for all 860 failures.
4. Structured reasoning itself causes the 30% gain.
5. ViEGA has already been validated.
6. ViEGA is superior to existing agentic multimodal systems.
7. The taxonomy generalizes beyond VMMU.
8. The taxonomy generalizes beyond Qwen.
9. Gemini is a diagnosis oracle.
10. The remaining gap to Gemini is entirely due to reasoning/grounding.
```

---

# 31. REPORT PRESENTATION — WHAT HAPPENED

The second progress report was presented successfully on/around 2026-09-24.

The new deck was intentionally shortened from the previous 29-slide deck.

The latest progress-report content emphasized:

```text
baseline
→ failure universe
→ benchmark audit
→ human annotation
→ preliminary diagnosis
→ P2
→ next phase
```

The presentation feedback from the lecturer is now part of the project's strategic state:

> Make the problem more general.
> Strengthen literature grounding.
> Novelty framing is not yet sufficiently mature.

Several interns on the committee also mocked / criticized the use of VMMU without citations and the existence of benchmark problems.

Important emotional / practical context:

> The researcher is currently under significant stress following this feedback.

Do not convert this into a judgment of research ability.

The practical lesson is:

```text
citation issue → fix directly
benchmark issue → audit and document
narrow framing → generalize
novelty weakness → literature map + stronger experimental question
```

Do NOT react by exploding project scope without a plan.

---

# 32. HOW TO RESPOND TO THE CRITICISM

## Citation criticism

Correct response:

> “Đúng, citation của VMMU trong phần trình bày/thesis chưa đủ rõ. Em sẽ chuẩn hóa source traceability.”

## Benchmark criticism

Correct response:

> “Trong quá trình human audit em cũng phát hiện một số benchmark-quality issues. Vì vậy em sẽ tách benchmark errors khỏi model failures và không dùng raw evaluator output như unquestionable ground truth.”

## Generality criticism

Correct response:

> “Em đồng ý rằng VMMU hiện đang đóng vai trò quá lớn trong framing. Em sẽ nâng câu hỏi lên failure diagnosis cho multimodal reasoning và dùng VMMU như primary testbed, sau đó kiểm chứng transfer ở model/task/benchmark khác ở mức phù hợp.”

## Novelty criticism

Do NOT respond with:

> “Em sẽ thêm nhiều tool/model.”

Respond by building:

```text
literature gap
→ precise hypothesis
→ controlled experiment
→ evidence
→ contribution
```

---

# 33. CURRENT DOCUMENTS / ARTIFACTS

## Current conversation uploads

```text
/mnt/data/CONTEXT_HANDOFF(1).md
/mnt/data/progress_report.md
/mnt/data/Slide.pptx.pdf
```

### `progress_report.md`
Latest progress report content includes:

- Qwen 66.25%
- 860 failures
- human annotation 224
- benchmark audit
- preliminary E1-E7 distribution
- P2 pilot
- next-week priorities

### `Slide.pptx.pdf`
29-page first progress report / previous deck.

Important pages from the first deck:

- p2–p5: research question / problem framing
- p6: VMMU overview
- p7: literature-reported benchmark landscape
- p8: old Qwen / Gemini headline scores
- p9: hypothesis shift
- p10–p12: diagnostic rationale / counterfactual logic
- p13: frontier comparison
- p14–p16: completed work / experimental difficulty / evaluator audit
- p17–p20: research evolution / ViEGA / experimental ladder / metrics
- p21–p25: future direction / applications / research story
- p26–p27: older cross-model overlap example
- p28–p29: older diagnostic probes

### Previous project files referred to in the old handoff

```text
/mnt/data/Recovery_and_Local_Rerun_Plan_ViEGA.md
/mnt/data/Failure_Diagnosis_v1_OFFICIAL_ViEGA.md
/mnt/data/Failure_Diagnosis_v1_optimized_ViEGA.md
/mnt/data/Failure_Diagnosis_v1_ViEGA.md
ViEGA_Master_Plan.pdf
2508.13680v4(1).pdf
W3_02_VMMU_Evaluation_Qwen3VL_Thinking_retry_fixed_v2.ipynb
```

Before relying on any of these as current, inspect the actual file/version.

---

# 34. SOURCE TRACEABILITY PRIORITY

The next project stage should establish a source registry:

```text
source_id
source_type
title
authors
year
url / DOI / arXiv
what claim it supports
exact page/table/section
used_in_thesis?
used_in_slide?
```

At minimum include:

```text
VMMU source paper
Qwen model source / official repo
Gemini source / official docs
llama.cpp source/docs if used
all key multimodal reasoning / grounding / agentic papers
```

The goal:

> Every external factual claim in thesis/presentation can be traced to an identifiable source.

---

# 35. CURRENT NEXT STEP — DO NOT RUN LARGE EXPERIMENTS YET

The highest-priority activity immediately after the lecturer feedback is:

## PHASE 0 — REFRAME + LITERATURE RESET

Do NOT first run:

```text
P2 on all 860
Gemini on all 1,688 correct
full Gemini Pro
RL / GRPO
multi-agent
large fine-tuning
multiple new tools
```

Instead:

### Step 0.1
Collect the exact lecturer feedback.

### Step 0.2
Rewrite the research problem at a general multimodal-reasoning level.

### Step 0.3
Build a literature matrix.

Suggested columns:

```text
paper
year
benchmark(s)
model(s)
failure type
diagnostic mechanism
intervention
adaptive routing?
verification?
cost / compute awareness?
human validation?
counterfactual evaluation?
what is actually novel?
limitations
relation to ViEGA
```

### Step 0.4
Map where ViEGA is genuinely different.

### Step 0.5
Choose one external generalization axis:

```text
another model
OR
another benchmark
OR
another task setting
```

based on feasibility and scientific value.

---

# 36. PHASE 1 — CLEAN BASELINE / DATA LEDGER

Before new experiments:

Create:

```text
baseline_ledger.csv
prediction_provenance.json
evaluation_config.yaml
```

Fields:

```text
run_id
date
model
checkpoint
prompt_version
generation_config
parser_version
evaluator_version
recovery_applied
input_manifest
prediction_file
accuracy
valid_rate
notes
```

Resolve:

```text
46.82 vs 65.1 vs 66.25
91.13 vs 91.2
162 vs 169
```

Do not write the paper around unresolved baseline provenance.

---

# 37. PHASE 2 — COMPLETE HUMAN DIAGNOSIS

Current population:

```text
148 real failures
108 UNCERTAIN
```

Immediate task:

```text
CoT / reasoning-output deep dive
→ resolve UNCERTAIN cases as far as evidence permits
→ allow UNCERTAIN when not resolvable
→ record adjudication rules
```

Recommended later:

```text
second annotator subset
~56 failures
~14 controls
```

If feasible, compute:

```text
Cohen's kappa
```

for two annotators.

This strengthens the diagnosis methodology substantially.

---

# 38. PHASE 3 — P2 VALIDITY CHECK

Before blindly scaling P2:

Run a small ablation.

Suggested:

```text
A = retry baseline
B = final-answer commitment only
C = structured reasoning scaffold
D = structured reasoning + verification
```

Questions:

```text
Does structured reasoning improve over simple retry?
Does output commitment alone explain a large part of gain?
Is verification additive?
```

This experiment is potentially much more valuable than simply scaling 50 → 860.

---

# 39. PHASE 4 — COUNTERFACTUAL DIAGNOSIS

Use targeted counterfactuals based on human gold.

Potential:

```text
Original direct image
↓
Text-only
↓
Relevant crop
↓
Neutral structured evidence
↓
Oracle relevant evidence
↓
Knowledge control
↓
Stronger reasoning
```

For a failure case:

```text
baseline wrong
+
oracle evidence correct
=
evidence-side candidate

baseline wrong
+
oracle evidence wrong
+
stronger reasoner correct
=
reasoning-side candidate
```

Do not treat these as self-proving causal statements.

---

# 40. PHASE 5 — GENERALIZATION EXPERIMENT

After the diagnosis method is reasonably calibrated, pick one manageable generalization axis.

Best conceptual choices:

### Option A — model transfer

Run the diagnosis/probe framework on another open-weight VLM.

Question:

> Does the failure taxonomy / diagnostic signature transfer across models?

### Option B — benchmark transfer

Run a compact version on another multimodal benchmark.

Question:

> Does the diagnosis-to-intervention framework survive outside VMMU?

### Option C — task transfer

Use a small curated set of charts/documents/diagrams beyond VMMU.

Question:

> Does intervention selection remain meaningful outside Vietnamese educational exam images?

The choice should be based on time, compute, access, and the strongest literature gap.

---

# 41. PHASE 6 — STATIC INTERVENTION VALIDATION

For each candidate failure family:

```text
diagnosed group
     ↓
targeted intervention
     ↓
random/unrelated intervention control
     ↓
recovery comparison
```

This creates the key causal bridge:

```text
Diagnosis
→ predicted intervention
→ measured recovery
```

That is a stronger scientific contribution than “agent got higher accuracy.”

---

# 42. PHASE 7 — VIEGA V0

Only after static interventions are shown to have selective value:

Build deterministic ViEGA V0:

```text
input
 ↓
failure/capability signal
 ↓
rule-based router
 ↓
intervention
 ↓
verification
 ↓
stop / retry
```

Metrics:

```text
accuracy
recovery rate
false intervention rate
latency
tokens
cost
tool calls
selective computation
```

A key systems question:

> Does ViEGA improve reliability while avoiding unnecessary computation on easy cases?

---

# 43. PHASE 8 — VIEGA V1 ADAPTIVE

After V0:

```text
fixed rules
→ adaptive routing
```

Possible later actions:

```text
ANSWER
SEARCH_EVIDENCE
LOCATE
OCR
CROP
PARSE_CHART
PARSE_TABLE
CALCULATE
VERIFY
STOP
```

Do NOT jump to RL first.

Start with interpretable policy.

Only use learned routing / RL / GRPO if a real optimization problem exists after the rule-based system is understood.

---

# 44. OPTIONAL “WARHORSE” SPECIALIST BRANCH

Only after a persistent trainable capability gap is demonstrated.

Candidate:

```text
open-weight
multimodal
LoRA/QLoRA-feasible
roughly 3B–14B as initial range
reasonable Vietnamese capability
```

Training:

```text
LoRA/QLoRA SFT
→ RL/GRPO only if justified
```

The specialist becomes one optional route within ViEGA.

It does not replace diagnosis-driven routing.

---

# 45. EVALUATION PLAN FOR THE GENERALIZED THESIS

Final evaluation should not be accuracy-only.

Core metrics:

```text
Overall Accuracy
Domain Accuracy
Failure Recovery Rate
Diagnostic Validity
Intervention Success Rate
Latency
Token Usage
API Cost
Tool Calls
Selective Computation
Robustness to irrelevant perturbations
Robustness to evidence conflict
```

A key systems metric:

```text
Escalation Rate
```

and:

```text
Early-stop rate on easy cases
```

The research claim should be:

> Better decisions about when/how to intervene, not merely more computation.

---

# 46. POSSIBLE THESIS CONTRIBUTION HIERARCHY

Current proposed hierarchy:

```text
C1 — General failure-diagnosis formulation
C2 — Human-validated diagnostic protocol
C3 — Counterfactual capability identification
C4 — Diagnosis → minimum intervention mapping
C5 — ViEGA diagnosis-driven controller
C6 — Cross-model / cross-benchmark validation
C7 — Optional specialist adaptation
```

Not all need to be achieved.

Prefer a smaller set of strongly validated claims.

---

# 47. SUCCESS TIERS — UPDATED

## Tier A — Minimum viable thesis

```text
generalized research question
+
literature positioning
+
VMMU primary testbed
+
human-validated diagnosis
+
counterfactuals
+
static interventions
+
interpretable ViEGA V0
```

## Tier B — Strong thesis

```text
Tier A
+
adaptive ViEGA
+
cost-aware routing
+
cross-model or cross-task validation
```

## Tier C — High-impact extension

```text
Tier B
+
another benchmark / setting
+
open-weight specialist
+
fine-tuning
+
specialist routing
```

Do not assume Tier C is mandatory.

---

# 48. WHAT NOT TO DO

Do NOT:

- rerun the whole 2,548 benchmark without a scientific reason;
- spend the diagnosis stage explaining every technical null cause;
- classify nulls into E1-E7;
- use Gemini as diagnosis ground truth;
- treat 9.8% of annotated cases as 9.8% of the full benchmark;
- conclude E5 dominates 860 failures;
- treat 30% P2 recovery as a population-final rate;
- scale P2 without testing retry/format confounds;
- start with a large learned diagnostic classifier;
- start RL/GRPO before understanding static interventions;
- add tools because other papers use them;
- add datasets without a hypothesis;
- add model scores merely to impress a committee;
- overwrite original prediction artifacts;
- silently mix old and new baseline numbers;
- present VMMU without proper citation;
- manually invent an answer when parser/recovery fails;
- let committee mockery dictate research scope.

---

# 49. CURRENT RESEARCH RISKS

## Risk 1 — Narrowness

Symptom:

```text
everything is framed as VMMU + Qwen
```

Mitigation:

```text
general problem
+
one primary case study
+
one manageable transfer experiment
```

## Risk 2 — Novelty overlap

Symptom:

```text
agent + crop + OCR + verification
```

all already exist in literature.

Mitigation:

```text
novelty must be the diagnosis → minimum intervention relationship,
not the existence of the components.
```

## Risk 3 — Annotation uncertainty

Symptom:

```text
73% UNCERTAIN
```

Mitigation:

```text
second annotator
better operational definitions
targeted CoT deep-dive
```

## Risk 4 — P2 confounding

Symptom:

```text
30% recovery
```

might reflect:

```text
retry
format
commitment
reasoning
```

Mitigation:

```text
controlled P2 ablation
```

## Risk 5 — Benchmark quality

Symptom:

```text
ground-truth issues
```

Mitigation:

```text
benchmark audit protocol
source traceability
separate benchmark issues from model failures
```

## Risk 6 — Baseline provenance

Symptom:

```text
46.82
65.1
66.25
```

multiple historical results.

Mitigation:

```text
baseline ledger
frozen evaluation config
prediction provenance
```

## Risk 7 — Scope explosion

Symptom:

```text
more datasets
more models
more agents
more tools
RL
fine-tuning
```

Mitigation:

> Every additional experiment must answer one explicit scientific question.

---

# 50. RECOMMENDED RESEARCH WORKFLOW FROM THIS POINT

The preferred order now is:

```text
1. Freeze current facts
      ↓
2. Resolve provenance inconsistencies
      ↓
3. Reframe general research problem
      ↓
4. Deep literature mapping
      ↓
5. Identify true gap
      ↓
6. Choose one generalization axis
      ↓
7. Complete human diagnosis
      ↓
8. P2 ablation
      ↓
9. Targeted counterfactuals
      ↓
10. Static intervention validation
      ↓
11. ViEGA V0
      ↓
12. Cross-setting/model validation
      ↓
13. ViEGA V1
      ↓
14. Optional adaptation branch
```

---

# 51. IMMEDIATE ACTION LIST FOR THE NEXT CONVERSATION

The next conversation should ideally start with:

### A. Build a “Research Reframing Document”

Suggested filename:

```text
ViEGA_Research_Reframing_v1.md
```

Contents:

```text
Current problem
Lecturer criticism
Why current framing is narrow
General problem statement
Literature gap
Potential research hypotheses
Candidate generalization axes
Experiments needed
Experiments explicitly not needed
```

### B. Build a literature matrix

Suggested filename:

```text
ViEGA_Literature_Gap_Matrix.csv
```

### C. Build baseline ledger

Suggested filename:

```text
baseline_ledger.csv
```

### D. Audit current 860 failure pipeline

Verify:

```text
why 860?
which evaluator version?
which prediction artifact?
are all 860 truly valid wrong outputs?
how does this relate to recovered/null cases?
```

### E. Inspect P2 exact prompt

Before new P2 experiments, inspect the exact code/prompt/config and isolate:

```text
reasoning structure
answer commitment
retry
generation parameters
parser behavior
```

---

# 52. IMPORTANT QUESTIONS THE NEXT CHAT MUST ANSWER

The next research-design conversation should explicitly answer:

1. What does “general” mean operationally?
2. What existing papers already diagnose multimodal reasoning failures?
3. What gap remains after those papers?
4. Is the novelty:
   - taxonomy,
   - causal diagnostic protocol,
   - minimum intervention mapping,
   - adaptive routing,
   - or the combination under a principled evaluation framework?
5. What is the smallest additional benchmark/model experiment that establishes external validity?
6. How should VMMU be positioned:
   - benchmark,
   - case study,
   - primary evaluation testbed?
7. How can we prove P2 is reasoning rather than format/retry?
8. How do we validate the diagnosis labels?
9. What is the final statistical analysis required?
10. What can be completed within realistic thesis time/compute?

---

# 53. FINAL MENTAL MODEL — UPDATED AFTER LECTURER FEEDBACK

The thesis should now be remembered as:

```text
                GENERAL PROBLEM
     Multimodal reasoning failure
                    |
                    v
             Failure Diagnosis
                    |
          +---------+---------+
          |         |         |
     Perception  Evidence  Reasoning
          |         |         |
          +---------+---------+
                    |
                    v
           Capability Gap
                    |
                    v
      Minimum Useful Intervention
                    |
                    v
               Recovery
                    |
                    v
             Verification
                    |
                    v
                 ViEGA
                    |
                    v
          Adaptive Decision
                    |
                    v
                  STOP
```

VMMU is the first major testbed:

```text
General Problem
      ↓
     VMMU
      ↓
Qwen / other models
      ↓
Diagnosis
      ↓
Intervention
      ↓
Transfer / validation
```

The most important conceptual transition is:

```text
BEFORE:
“How do we improve this model on VMMU?”

AFTER:
“How can we diagnose multimodal reasoning failures
and choose the minimum effective intervention?”
```

---

# 54. ONE-PARAGRAPH CONTINUATION PROMPT

Paste the following into a fresh conversation together with this file:

> Continue the ViEGA/VMMU thesis from CONTEXT_HANDOFF_v2.0.md as of 2026-09-28. The project has progressed beyond baseline and failure census: current report states Qwen3-VL-8B-Thinking = 66.25% on 2,548 VMMU samples, 860 failures, 224 human annotations (168 failure + 56 controls), 22/224 questionable-ground-truth cases, 20/168 initial failure cases reclassified as benchmark-questionable, 148 remaining real failures, with 108 UNCERTAIN, E5=27, E4=7, E1=5, E2=1 among currently definitive labels. P2 Structured Reasoning pilot on 50 random failures recovered 15 = 30.0%, exact-binomial 95% CI ~17.9–44.6%; this is a pilot signal, not a final causal finding. The recent progress presentation triggered important lecturer feedback: make the problem more general and strengthen literature grounding; the novelty framing is not yet mature. Reframe the thesis from VMMU/Qwen-specific improvement to a general multimodal reasoning failure-diagnosis problem: failure → missing capability → minimum effective intervention → recovery → verification → adaptive ViEGA. VMMU should become a primary testbed/case study, not the definition of the whole problem. Before running large experiments, build a literature-gap map, resolve baseline provenance discrepancies (historical Qwen 46.82/65.1/66.25 and Gemini 91.13/91.2; old overlap 162 vs current 169), audit prediction/evaluator versions, inspect the exact P2 prompt for retry/format/commitment confounds, and decide one feasible generalization axis across model, benchmark, or task. Do not blindly add models, tools, RL, multi-agent systems, full Gemini sweeps, or new datasets without a scientific question. Preserve the distinction between benchmark-quality issues and model failures, and do not use Gemini as diagnosis ground truth. The goal is a stronger, more general research problem supported by literature and controlled experiments, not a larger pile of experiments.

---

# 55. END STATE TO PRESERVE

The project is **not “finished.”**

It is also **not “broken.”**

Current state:

```text
Strong empirical foundation:
    ✓ baseline
    ✓ failure universe
    ✓ annotation
    ✓ benchmark audit
    ✓ taxonomy
    ✓ P2 signal

Scientific weaknesses still requiring work:
    ! generality
    ! literature gap
    ! causal validity of P2
    ! UNCERTAIN diagnosis volume
    ! external validity
    ! provenance consistency
    ! static intervention validation
    ! adaptive ViEGA validation
```

The next goal is not “do more.”

The next goal is:

> **Make the existing work scientifically sharper, broader, and more defensible — then add only the experiments that are necessary to support that stronger claim.**

