# ViEGA — Failure diagnosis and a self-assessing agent for multimodal reasoning models

Bachelor thesis (VNU University of Engineering and Technology, 2026):
*Nghiên cứu chẩn đoán lỗi và xây dựng tác tử tự đánh giá độ tin cậy cho mô hình suy luận đa phương thức trên đề thi tiếng Việt
và tiếng Anh* — diagnosing the failures of a multimodal reasoning model on Vietnamese and English exam questions, and building
an agent that assesses its own reliability.

**Model under study:** Qwen3-VL-8B-Thinking (GGUF Q4_K_M, llama.cpp); second model Qwen3-VL-4B-Thinking; external model
Gemini 3.8 Flash. **Benchmarks:** VMMU (Vietnamese, 2,548 questions, each question rendered as one image;
[Dang et al., arXiv:2508.13680](https://arxiv.org/abs/2508.13680), data [`anvo25/vmmu`](https://huggingface.co/datasets/anvo25/vmmu))
and MMMU-Pro (English, vision setting).

## The research arc

1. **Diagnose, then repair (original plan, 09–10/2026).** Input-variant ladder, reruns and annotated reasoning traces show
   the model *needs* the image but reads it poorly (human image descriptions: 63.3% → 71.0%, p = 0.023), the largest error
   class is missing knowledge, and ~3.9% of VMMU items have a doubtful key or stem. **No in-model intervention** (think twice
   as long, self-describe the image, structured reasoning, self-OCR, self-zoom, …) beat a plain rerun, and matching the
   intervention to the error class did not help. These negatives are reported in full.
2. **Know in advance which answers will be wrong.** A linear probe on hidden states ranks wrong answers better than the
   model's own answer probability (AUROC 0.756 vs 0.697 on 1,330 held-out MMMU-Pro items), and already reaches 0.703
   *before the model starts thinking*. Pre-registered and replicated: 0.742 vs 0.658 (subject + length control) on 1,455
   unused VMMU items; 0.792 vs 0.706 on the 4B model. Routing the riskiest 20% to Gemini lifts VMMU accuracy 68.0% → 81.5%
   with no correct answer lost.
3. **Runaway reasoning.** About a quarter of the traces never converge (hit the 12,000-token budget, ~30% correct) yet
   consume most of the tokens. The pre-thinking probe predicts them in all six tested settings (AUROC 0.84–0.92), including
   sampled decoding; mid-trace signals do not help early stopping (all three hypotheses failed). On 930 fresh MMMU-Pro
   items, *ViEGA-Kết hợp* (probe + token cap) uses 57.9% of the think-all tokens vs 68.6% for a token cap with the same
   number of Gemini calls, at equal accuracy.
4. **The final agent, *ViEGA-Kế hoạch*.** A utility-based agent with no hand-set thresholds: it scores the question before
   thinking, retrieves the most similar of 1,496 graded episodes, and picks the action with the highest expected
   utility — *ask Gemini now* or *think for at most b tokens*, with b chosen per question; then it self-checks and logs its
   reasons. The only parameters are two prices, chosen on memory by a rule written in advance.
   - Live run 1 (Kaggle 2×T4, 400 items, pre-registered): 1,452 vs 2,674 tokens/question for the matched token cap, same
     accuracy (0.752), matches replay. 3/3 hypotheses pass.
   - Live run 2 (Modal 2×L4, all 1,126 final-test items, pre-registered): hidden states come from the serving llama-server
     itself (`patches/llama-b11053-viega-hidden.patch`, no second model), Gemini is called live, and memory/prices are
     cross-fitted so no question is answered by an agent that has seen it. Tokens −25% vs the matched cap (1,948 vs 2,608),
     replay ratio 0.998; accuracy 0.669 vs 0.694 — inside the pre-registered 5-point margin but **significantly lower**.
     Exploratory decomposition: the gap comes from the new Qwen traces and the live Gemini answers, not from the agent's
     decisions (on identical data the agent equals the cap, 0.693 vs 0.694). 3/3 hypotheses pass.

Pre-registration ledger: 24 of 34 hypotheses pass; the failures are listed in the thesis appendix and in the slides.

## Where to find things

| What | Where |
|---|---|
| Thesis (LaTeX, Vietnamese) | `thesis/main.tex` → `thesis/main.pdf`; chapters in `thesis/content/` |
| Progress-report slides 29/10, speaking script, Q&A | `thesis/slides/tien_do_29_10.{tex,pdf}`, `KICH_BAN_29_10.md`, `HOI_DAP_29_10.md` |
| Pre-registrations (one per hypothesis family) | `docs/*_prereg.md`, `docs/*_FROZEN.md` |
| Result tables (one per analysis) | `results/thesis/tables/viega/*.md` |
| Per-question run outputs | `results/thesis/runs/E1…E11/` (map: thesis appendix, "Các thư mục đợt chạy") |
| Live agent logs | `results/thesis/agent_live/`, `results/thesis/agent_live2/` (episodes, traces, Gemini spend) |
| Frozen agents | `results/thesis/viega/agent/`, `results/thesis/viega/agent_native/` (+ `agent_live2/agent_native.sha256`) |

Main sources for the numbers above: `probe_night.md`, `vmmu_pre_routing.md`, `second_model.md`, `v1_test_T.md`, `runaway.md`,
`fresh.md`, `agent.md`, `agent_live.md`, `agent_live2.md`, `agent_live2_gap.md` (all in `results/thesis/tables/viega/`).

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
