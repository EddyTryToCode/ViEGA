# ViEGA — Failure diagnosis and a self-assessing agent for multimodal reasoning models

Bachelor thesis (VNU University of Engineering and Technology, 2026):
*Nghiên cứu chẩn đoán lỗi và xây dựng tác tử tự đánh giá độ tin cậy cho mô hình suy luận đa phương thức trên đề thi tiếng Việt
và tiếng Anh* — diagnosing the failures of a multimodal reasoning model on Vietnamese and English exam questions, and building
an agent that assesses the reliability of each of its answers and acts on it.

**Main model:** Qwen3-VL-8B-Thinking (GGUF Q4_K_M, llama.cpp b11053). **Checked on four more:** Qwen3-VL-4B-Thinking,
Qwen3-VL-8B-Instruct, GLM-4.6V-Flash (thinking), Ministral 3 8B Instruct. **External model:** Gemini Flash (only as an action).
**Benchmarks:** VMMU (Vietnamese, [arXiv:2508.13680](https://arxiv.org/abs/2508.13680)), MMMU-Pro vision and EXAMS-V (English),
every question rendered as one image.

## Results in one page (final, 11/2026)

1. **Diagnosis (RQ1).** No in-model fix beat a plain rerun; the largest error class is missing knowledge. Part of the "errors"
   are in the benchmark: a blind audit found the key wrong in 103 of 113 EXAMS-V items where Qwen and Gemini agree against it.
   Errors are therefore sorted by the action that resolves them (relabel, retry, escalate, abstain).
2. **Self-assessment (RQ2).** One benchmark split by exam, locked before scoring. A linear probe on the layer-24 state at the
   answer brace (*Dò-sau*) is the best single signal (AUROC 0.808 on 1,612 audited items); the agent that pools five signals
   reaches 0.832. Pre-registered test (02/11): the pooled agent did **not** beat the probe on the official keys.
3. **Actions (RQ3).** Checking the most uncertain items with Gemini beats random checking (pre-registered, passed); closing
   3/4 of the gap to Gemini needs 26–39% of the items instead of 74–75%; a budget planner read before thinking saves 46% of
   tokens at equal accuracy in a live run; abstention with a Clopper–Pearson guarantee holds when calibration data match.
4. **Confirmation and label noise.** On 695 untouched EXAMS-V items all three hypotheses passed, but the audit shows one
   "pass" came from wrong keys, not from catching model errors.
5. **Five models, three families (14–15/11).** Same 917 test items, same protocol, plans hashed before any trace:
   13/15 pre-registered tests pass; *Dò-sau* is the best single signal on all five; on GLM and Ministral self-assessment is
   weaker (0.75–0.77) but the agent still sends 45–56% of the items to Gemini instead of 75%. Deviations (Gemma 4 replaced,
   a bare-letter answer rule for GLM) are logged in `docs/plan_khac_ho_14_11_lech.md`.
6. **Against self-consistency.** On all 417 VMMU test items, one answer + one state read beats two sampled answers by
   +0.138 AUROC and three by +0.074.

## Where to find things

| What | Where |
|---|---|
| Thesis (LaTeX, Vietnamese, 60 pages) | `thesis/main.tex` → `thesis/main.pdf`; chapters in `thesis/content/`; references `thesis/refs.bib` |
| Defence slides and speaking script | `thesis/slides/bao_ve.{tex,pdf}`, `thesis/slides/KICH_BAN_BAO_VE.md` |
| Pre-registrations and logged deviations | `docs/` (`benchmark_02_11*`, `plan_da_mo_hinh*`, `plan_khac_ho_14_11*`, `plan_sc_*`, earlier `*_prereg.md`) |
| Result tables (one per analysis) | `results/thesis/tables/viega/*.md` (final benchmark: `final_v1_08_11.md`; five models: `mm_14_11.md`, `extra_mm_14_11.md`, `layers_mm_15_11.md`; self-consistency: `sc_14_11.md`) |
| Per-question run outputs | `results/thesis/runs/E*/` |
| Scoring and Kaggle scripts | `scripts/` (`score_*`, `make_kaggle_*`, `extract_*`) |

Hidden states, model weights, the benchmark images and Kaggle/Modal bundles are not in the repository (large or regenerable);
`.gitignore` lists them.

## Code layout

```
src/thesis/        diagnosis pipeline, interventions, probes (CLI below); agent.py = ViEGA-Kế hoạch
                   (memory, utility planner, price calibration); agent_live.py = live loop, server sensing, live Gemini
src/benchmark/ data/ evaluation/ models/ analysis/ utils/    VMMU adapter, loaders, official scorer, providers
scripts/           extract_*.py (hidden states), analyze_*.py (one scorer per pre-registration), build_agent*.py,
                   run_agent_live.py, modal_llama.py (patched llama-server on Modal), make_kaggle_*_notebook.py, demo_*.py
patches/           llama.cpp b11053 patch returning the prompt's last-token states ("viega_hidden")
configs/           model/backend registry (llama-server, Gemini, OpenRouter)
diagnosis/         failure universe and annotations (human-reviewed labels; see limitations)
docs/              pre-registrations, plans, design notes; docs/archive/ = superseded plans
tests/             pytest suite
```

## Setup

```bash
conda activate vmmu-thesis            # Python 3.10
pip install -r requirements.txt
cp .env.example .env                  # GEMINI_API_KEY / OPENROUTER_API_KEY; never commit .env
# VMMU parquet files -> data/data/ (from HF anvo25/vmmu)
python -m pytest tests -q
```

Hidden-state caches (`results/thesis/viega/probe/states_*`, several GB) are not tracked; regenerate them with
`scripts/extract_states.py` / `extract_native.py`. The replay demos and the probe/agent scorers need them.

## Common commands

```bash
python scripts/demo_viega.py                    # replay: Dò-trước gate on the unused VMMU items, 20% budget
python scripts/demo_agent.py --sid <id>         # replay: one agent decision, step by step
python scripts/analyze_agent_live2.py           # score live run 2 (pre-registered; already scored once)
python scripts/explore_agent_live2_gap.py       # exploratory accuracy-gap decomposition

python -m src.thesis.cli status                 # diagnosis pipeline: build-sets, run-condition, run-intervention,
                                                # gen-variants, tag-visual, judge, status
modal deploy scripts/modal_llama.py             # patched llama-server on 2 GPUs (stop: modal app stop viega-llama)
```

Self-hosted runs read `LLAMA_THINKING_URL` (comma-separated for several servers); Google-billed calls are capped by a
persistent spend ledger.

## Integrity rules

- **Pre-register, score once.** Each hypothesis family has a plan file written before its run; deviations are appended as
  dated notes. Commit times of every plan are in the git history; plans from 20/10 on were committed only after
  running (first commit 27/10), so for those the file timestamps, run logs and (live run 2) the frozen-agent hash are the evidence.
  Analyses not in a plan are labelled exploratory.
- Sample IDs contain the answer key (`_key_<GT>_`): never put them in prompts.
- Never overwrite prediction artifacts; new runs go to `results/thesis/runs/`.
- Error labels were proposed by an LLM and reviewed by one person who saw the proposal; inter-annotator agreement is
  still missing. Gemini is a reference model, not an oracle.
- The thesis uses Vietnamese names for every variant, set and agent (`thesis/content/ky_hieu.tex`); the short codes
  (E1, C0, I3, …) only exist to locate files in this repository.
- `results/w3_qwen3vl_visual_dependency/` is an invalid control (see `INVALID.md`).
