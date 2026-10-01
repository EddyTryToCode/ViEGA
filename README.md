# ViEGA — Diagnosing Failures of Multimodal Reasoning Models

**Research question.** When a multimodal reasoning model answers wrongly, which capability is the bottleneck for *that*
failure, and can the diagnosis select the **minimum effective intervention** — more recovery, less harm, lower cost than
applying interventions uniformly? ViEGA is the diagnosis-driven intervention controller built on that answer.

**Primary testbed:** VMMU — Vietnamese multimodal exam benchmark, 2,548 questions, 7 domains
[Dang et al., arXiv:2508.13680](https://arxiv.org/abs/2508.13680) · [upstream repo](https://github.com/vytuongdang/VMMU) ·
data: [HF `anvo25/vmmu`](https://huggingface.co/datasets/anvo25/vmmu).
**Generalization check:** MMMU-Pro (`vision` vs `standard` settings).
**Model under study:** Qwen3-VL-8B-Thinking (GGUF Q4_K_M via llama.cpp); references: Qwen3-VL-8B-Instruct, Gemini 3.8 Flash.

## Status (2026-10-01)

| Item | Value | Source |
|---|---|---|
| Qwen3-VL-8B-Thinking baseline | 66.25% (1688/2548) | `results/w3_qwen3vl_baseline_thinking/` |
| Gemini 3.8 Flash reference | 91.17% (2323/2548) | `results/frontier/gemini-3.8-flash/` |
| Failures hitting the 12k thinking budget | 401/860 (46.6%) | `results/thesis/tables/offline/` |
| Every historical number and its artifact | ledger | `results/thesis/baseline_ledger.csv` |

Plan and timeline: `docs/THESIS_PLAN_ViEGA.md` · pre-registered analysis: `docs/analysis_plan_prereg.md` ·
annotation codebook: `docs/annotation_codebook_v2.md` · controller design: `docs/ViEGA_design.md`.

## Layout

```
src/
  benchmark/ data/ evaluation/      VMMU adapter (clean input contract), loader, official-protocol scorer
  models/ analysis/ utils/          runners/providers used for the W3-W4 baselines
  thesis/                           counterfactual diagnosis + interventions + ViEGA routing (CLI below)
configs/thesis_models.yaml          model/backend registry (llama-server, OpenRouter, Gemini)
scripts/                            offline analyses, Kaggle bundle, annotation set builder, agreement
notebooks/                          W3/W4 baselines, Diagnosis_01-03, Thesis_Kaggle_Runner
results/                            run artifacts (append-only) and results/thesis/ (sets, ledger, tables, labels)
diagnosis/                          failure universe, v1 gold annotations, v2 blind annotator
docs/                               plan, handoff, prereg, codebook, design; docs/archive/ = superseded plans
```

## Setup

```bash
conda activate vmmu-thesis            # Python 3.10
pip install -r requirements.txt
cp .env.example .env                  # add GEMINI_API_KEY / OPENROUTER_API_KEY; never commit .env
# VMMU parquet files -> data/data/ (from HF anvo25/vmmu)
python -m pytest tests/thesis -q
```

## Thesis CLI (`python -m src.thesis.cli`)

```bash
build-sets                                                         # sets H (210) and F (200)
run-condition    --exp E1 --set H --condition C1 --source human --model thinking
run-intervention --exp E2 --set H --name I3 --model thinking --tool-model instruct
gen-variants     --set H+F                                         # auto variants (Gemini)
tag-visual       --set H                                           # visual-type tags (Gemini)
judge            --source v2                                       # LLM second rater (codebook v2)
status
```

Self-hosted runs need `LLAMA_THINKING_URL` (comma-separated for several llama-servers); Google-billed calls are capped
by a persistent ledger (`results/thesis/spend_ledger.jsonl`, `GOOGLE_CAP_USD`).

## Integrity rules
- IDs and filenames contain the answer (`_key_<GT>_`): never put them in prompts.
- Never overwrite prediction artifacts; new runs go to `results/thesis/runs/`.
- Gemini is a reference model, not a diagnosis oracle; LLM labels are a measured second rater, not gold.
- `results/w3_qwen3vl_visual_dependency/` is an invalid control (see `INVALID.md`).
