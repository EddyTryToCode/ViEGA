<div align="center">

# ViEGA

### Knowing when a multimodal reasoning model is wrong
**Failure diagnosis and a self-assessing agent for vision–language models on Vietnamese and English exam questions**

*Bachelor thesis · VNU University of Engineering and Technology (UET–VNU) · 2026*

[![Thesis](https://img.shields.io/badge/thesis-PDF%20(VI)-2a78d6)](thesis/main.pdf)
[![Slides](https://img.shields.io/badge/defence-slides-2a78d6)](thesis/slides/slide_bao_ve_KLTN_2026.pdf)
[![Models](https://img.shields.io/badge/models-5%20·%203%20families-52514e)](#5-the-recipe-holds-on-five-models-from-three-families)
[![Benchmarks](https://img.shields.io/badge/data-VMMU%20·%20EXAMS--V%20·%20MMMU--Pro-52514e)](#benchmark-and-protocol)
[![Pre-registered](https://img.shields.io/badge/hypotheses-pre--registered-1baf7a)](docs)

[**Thesis (PDF)**](thesis/main.pdf) · [**Defence slides**](thesis/slides/slide_bao_ve_KLTN_2026.pdf) · [**Result tables**](results/thesis/tables/viega) · [**Pre-registrations**](docs)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/routing_dark.png">
  <img alt="Accuracy when the k% riskiest answers are checked by Gemini: the agent reaches 92.8% at 50%, random selection 85.3%" src="docs/assets/routing_light.png" width="100%">
</picture>

## TL;DR

Open vision–language models such as **Qwen3-VL-8B-Thinking** can read a photographed exam page and reason for thousands of
tokens before answering, and they run on one or two consumer GPUs, so no exam or student work has to leave the machine.
But they are wrong on about **one question in four** (VMMU), and they do not say which.

- **The model knows more than it says.** A linear probe on *one* hidden vector, read at the moment the model writes its
  answer, is the best *trained* self-assessment signal (AUROC **0.81** on 1,612 questions not used for training, audited
  labels) — better than token entropy, thinking length or asking the model to grade itself. Pooling five signals reaches
  **0.83**. On the official keys the model's own answer probability ranks about as well (0.742 vs 0.747), but it is
  badly overconfident: 799 of 917 test answers get more than 99%, yet 21.8% of them are wrong. The pooled error
  probability is calibrated (ECE 0.061 vs 0.243), so the agent still decides by a probability, just a learned one.
- **Acting on it pays.** Sending only the riskiest half of the answers to Gemini lifts accuracy from 75.8% to **92.8%**
  (Gemini alone: 95.0%; random checking: 85.3%). Closing three quarters of the gap needs **26–39%** of the calls instead
  of 74–75%. Read *before* thinking, the same idea cuts **46%** of the tokens at equal accuracy in a live run.
- **It is not specific to one model.** On five models from three families (Qwen3-VL, GLM, Mistral), **13 of 15**
  pre-registered tests pass, and the agent beats self-consistency at the cost of one extra forward pass (**+0.13** AUROC
  over two solutions on 917 test questions).
- **Check the answer key first.** In 103 of 113 EXAMS-V questions where Qwen and Gemini agree against the key,
  a blind re-solve by a stronger commercial model (Claude) found the **key** wrong; a chemistry expert re-solved 30
  random chemistry items and agreed with it on all 30. Wrong keys were enough to manufacture a "passed" confirmatory test.

<details>
<summary><b>Tóm tắt tiếng Việt</b></summary>

<br>

Khóa luận chẩn đoán lỗi của mô hình ngôn ngữ–thị giác có bước suy luận (Qwen3-VL-8B-Thinking) trên đề thi in trong ảnh
(VMMU tiếng Việt; EXAMS-V, MMMU-Pro tiếng Anh), rồi xây dựng một tác tử tự đánh giá độ tin cậy của từng câu trả lời.

- **Chẩn đoán:** sửa ngay lúc suy luận không tốt hơn một lần chạy lại, vì lỗi lớn nhất là thiếu kiến thức; vì vậy mỗi lỗi
  được xếp theo hành động xử lý được nó (sửa nhãn, giải lại, hỏi nguồn mạnh hơn, từ chối).
- **Tự đánh giá:** bộ dò đọc trạng thái ẩn lúc chốt đáp án (Dò-sau) là tín hiệu tốt nhất trong các công cụ cần học
  (AUROC 0,808 theo nhãn đã kiểm); bộ gộp năm công cụ đạt 0,832. Theo đáp án gốc, xác suất Qwen gán cho đáp án xếp hạng
  ngang Dò-sau nhưng quá tự tin: 799/917 câu được gán trên 99% mà 21,8% số câu đó sai. Tác tử dùng xác suất sai của
  bộ gộp, đã hiệu chuẩn (ECE 0,061 so với 0,243).
- **Hành động:** gửi Gemini kiểm một nửa số câu rủi ro nhất đưa độ chính xác từ 75,8% lên 92,8%; cấp ngân sách suy nghĩ
  trước khi nghĩ bớt 46% token; từ chối trả lời với mức sai được bảo đảm.
- **Tổng quát:** kết luận giữ trên năm mô hình thuộc ba họ (13/15 kiểm định đăng ký trước đạt).
- **Bộ đề:** giải lại bằng một mô hình thương mại mạnh khác là Claude cho thấy 103/113 câu EXAMS-V nghi ngờ có đáp án
  chuẩn sai; một chuyên gia hóa học giải lại 30 câu Hóa rút ngẫu nhiên và trùng Claude ở cả 30 câu. Kiểm đáp án chuẩn
  phải đi trước mọi kết luận về lỗi.

Toàn văn: [`thesis/main.pdf`](thesis/main.pdf) (75 trang, bản nộp cuối ngày 22/12/2026). Hướng dẫn chạy demo và chạy lại: [mục dưới](#chạy-demo-không-cần-gpu).

</details>

---

## Bản cuối

Kho mã này là bản lưu cuối cùng của khóa luận, sau buổi bảo vệ và các chỉnh sửa theo hội đồng.

| Sản phẩm | Tệp |
|---|---|
| Khóa luận, 75 trang, ngày hoàn thành 22/12/2026 | [`thesis/main.pdf`](thesis/main.pdf), nguồn LaTeX ở `thesis/content/` và hình TikZ ở `thesis/hinh/` |
| Slide bảo vệ, 28 trang, bản xuất từ Canva | [`thesis/slides/slide_bao_ve_KLTN_2026.pdf`](thesis/slides/slide_bao_ve_KLTN_2026.pdf) |
| Kịch bản nói 10:29 và 115 câu hỏi phản biện | [`thesis/slides/KICH_BAN_VA_PHAN_BIEN_10P29.md`](thesis/slides/KICH_BAN_VA_PHAN_BIEN_10P29.md) |
| Hướng dẫn buổi test chương trình | [`thesis/slides/HUONG_DAN_TEST_CHUONG_TRINH.md`](thesis/slides/HUONG_DAN_TEST_CHUONG_TRINH.md), notebook [`DEMO/kiem_tra_chuong_trinh.ipynb`](DEMO/kiem_tra_chuong_trinh.ipynb) |
| Tác tử chạy thật trên GPU Kaggle | [`DEMO/kaggle/viega-chay-mo-hinh.ipynb`](DEMO/kaggle/viega-chay-mo-hinh.ipynb), sinh bởi `scripts/make_kaggle_chay_mo_hinh.py` |

Không nằm trong kho, và không còn bản sao trên máy phát triển: trạng thái ẩn đã trích và đầu ra Kaggle, khoảng 28 GB;
trọng số mô hình; ảnh đề thi. Ảnh VMMU tải lại bằng `bash DEMO/tai_du_lieu_vmmu.sh`. Trạng thái ẩn chỉ tạo lại được trên
GPU bằng `scripts/extract_*.py` và các tệp `scripts/make_kaggle_*.py`. Mọi con số trong khóa luận vẫn tính lại được trên
CPU từ điểm từng câu đã lưu trong `results/`, như mục dưới.

## Chạy demo, không cần GPU

Thư mục [`DEMO/`](DEMO/README.md) gom đủ các bước có chú thích chi tiết bằng tiếng Việt, cùng một notebook đã chạy sẵn.
Lệnh `bash DEMO/chay_tat_ca.sh` chạy tất cả trong khoảng 3 phút. Kiến trúc tác tử và vị trí từng khối trong mã: [`src/README.md`](src/README.md)
và `python DEMO/12_kien_truc_tac_tu.py`. Các lệnh dưới đây là bản rút gọn.

Mọi lệnh dưới đây chạy trên CPU từ một bản clone sạch, mỗi lệnh dưới một phút. Chúng chỉ đọc kết quả đã lưu trong kho,
không gọi Gemini, không cần khóa API và không chấm lại tập Chấm.

```bash
git clone https://github.com/EddyTryToCode/ViEGA.git && cd ViEGA
conda create -n vmmu-thesis python=3.10 -y && conda activate vmmu-thesis
pip install -r requirements.txt

python -m pytest tests -q                   # 24 kiểm thử; thiếu dữ liệu VMMU thì 19 qua, 5 bỏ qua
python scripts/kiem_tra_nhanh.py            # tính lại 25 con số của Bảng 4.6, Hình 4.5, Hình 4.8 -> "25/25 con số khớp"
python scripts/demo_agent_live.py           # nhật ký thật của tác tử Kế hoạch: tự đánh giá, lập kế hoạch, suy nghĩ, chuyển lên
python scripts/demo_agent_live.py --sid IQTest_0183_test_004_question_3_page_3_key_B_vqa.png   # một câu cụ thể
```

Các script sau dựng lại bảng kết quả từ điểm đã lưu. Chạy xong, `git status` không báo thay đổi nào, tức bảng dựng lại
trùng từng ký tự với bảng trong kho:

```bash
python scripts/auroc_meaning_13_11.py       # Hình 4.5: một mức AUROC nghĩa là gì khi giữ 70% hoặc chuyển 30% câu
python scripts/agent_vs_rules_21_11.py      # Hình 4.10: tác tử so với quy tắc ngưỡng khi chi phí thay đổi, 50 lần chia đôi
python scripts/ladder_22_11.py              # Bảng 4.11: giải lại tại chỗ trước khi chuyển lên
python scripts/p_sau_bang_01_12.py          # Bảng 4.6, dòng xác suất đáp án
python scripts/analyze_agent_live2.py       # Hình 4.9: lần chạy thật thứ hai của tác tử
git status --short results/                 # không in gì
```

### Hình và bảng của khóa luận lấy số từ đâu

Mọi con số trong khóa luận có trong một bảng Markdown ở `results/thesis/tables/viega/`. Bảng dưới đây ghi tệp nguồn và
script tạo ra nó. Số hiệu hình và bảng theo bản cuối 75 trang.

| Trong khóa luận | Tệp kết quả | Script |
|---|---|---|
| Bảng 4.4, kiểm tra đáp án chuẩn | `results/thesis/viega/label_audit_v1_0.json`, `label_audit_mmmu_12_11.json` | kết quả kiểm độc lập, `final_bench_v1_0.py` dùng để sửa nhãn |
| Bảng 4.5, nhóm lỗi theo hành động | `diag_action_10_11.md` | `diag_action_10_11.py` |
| Bảng 4.6, AUROC trên các tập chấm | `benchmark_test_02_11.md`, `p_sau_01_12.md` | `score_test_02_11.py`, `p_sau_bang_01_12.py` |
| Hình 4.5, bộ chuẩn tổng hợp | `final_bench_v1_0.md`, `auroc_meaning_13_11.md` | `final_bench_v1_0.py`, `auroc_meaning_13_11.py` |
| Hình 4.6, chọn lớp đọc | `layers_02_11.md` | `score_layers_02_11.py` |
| Bảng 4.7, câu được gán trên 99% chia theo xác suất sai của bộ gộp, cùng ECE, NLL ở Mục 4.3.2 | `hieu_chuan_p_sau_18_12.md` | `hieu_chuan_p_sau_18_12.py` |
| Bảng 4.8, kiểm chứng tại chỗ | `gemma_test_02_11.md`, `view_val_02_11.md`, `prm_val_07_11.md` | `score_gemma_test_02_11.py`, `score_view_val_02_11.py`, `score_prm_val_07_11.py` |
| Hình 4.7, chuyển câu lên Gemini | `benchmark_test_02_11.md` | `score_test_02_11.py` |
| Hình 4.8, số câu phải chuyển lên | `final_bench_v1_0.md`, bảng 2 | `final_bench_v1_0.py`, kiểm nhanh bằng `kiem_tra_nhanh.py` |
| Bảng 4.9, từ chối có bảo đảm mức sai | `benchmark_test_02_11.md`, `explore_reserve_08_11.md`, `final_bench_v1_0.md`, `final_v1_08_11.md` | các script cùng tên |
| Hình 4.9, tác tử chạy thật | `agent_live.md`, `agent_live2.md`, nhật ký ở `results/thesis/agent_live*/` | `analyze_agent_live.py`, `analyze_agent_live2.py` |
| Bảng 4.10, mô phỏng cấp ngân sách | `agent.md` | `analyze_agent.py` |
| Hình 4.10, khi chi phí thay đổi | `agent_vs_rules_21_11.md` | `agent_vs_rules_21_11.py` |
| Bảng 4.11, giải lại tại chỗ | `ladder_22_11.md` | `ladder_22_11.py` |
| Hình 4.11, đáp án chuẩn sai | `final_v1_08_11.md`, `explore_clean_08_11.md` | `final_v1_08_11.py`, `explore_clean_08_11.py` |
| Bảng 4.13 và Hình 4.12, năm mô hình | `mm_14_11.md`, `extra_mm_14_11.md` | `score_mm_14_11.py`, `extra_mm_14_11.py` |
| Mục so với self-consistency | `sc_19_11.md` | `score_sc_19_11.py` |

Các script không có trong danh sách demo cần dữ liệu không đưa lên kho: trạng thái ẩn đã trích, ảnh đề thi, hoặc bộ đệm
EXAMS-V. Hai script `diag_action_10_11.py` và `analyze_agent_live.py` vẫn chạy được trên bản clone sạch nhưng bỏ một dòng
phụ cần dữ liệu đó. Hai script chấm một lần là `score_test_02_11.py --test` và `score_reserve_07_11.py --run`. Chúng
từ chối chạy khi bảng kết quả đã có, để tập Chấm và tập Dự trữ không bị chấm lại.

---

## How the agent works

```mermaid
flowchart LR
    Q["Exam page (image)"] --> R["Qwen reads the question"]
    R --> PRE["Pre-thinking probe (free)"]
    PRE --> BUD{"Budget planner"}
    BUD -- "think up to b tokens" --> T["Qwen thinks"]
    BUD -- "hard case: ask now" --> GEM
    T --> A["Answer"]
    A --> TOOLS["5 self-assessment tools: answer-time probe, entropy, text, length, self-grading"]
    TOOLS --> HEAD["Pooling head: P(wrong)"]
    HEAD -- "low risk" --> KEEP["Keep the answer"]
    HEAD -- "riskiest k%" --> GEM["Check with Gemini"]
    HEAD -- "above threshold" --> ABS["Abstain with a guaranteed error rate"]

    classDef model fill:#cde2fb,stroke:#2a78d6,stroke-width:1.5px,color:#0b0b0b
    classDef sensor fill:#fbe0d3,stroke:#eb6834,stroke-width:1.5px,color:#0b0b0b
    classDef decide fill:#d3f1e5,stroke:#1baf7a,stroke-width:1.5px,color:#0b0b0b
    classDef head fill:#9ec5f4,stroke:#1c5cab,stroke-width:2px,color:#0b0b0b
    class Q,R,T,A,GEM model
    class PRE,TOOLS,ABS sensor
    class BUD,KEEP decide
    class HEAD head
```

<sub>Blue: the model and the external check · orange: what the agent reads about itself (and abstaining) · green: decisions that keep the work local.</sub>

The agent never retrains the model. It assesses itself at two moments:

| When | What it reads | Cost | What it decides |
|---|---|---|---|
| **Before thinking** | hidden state at the last prompt token (*pre-thinking probe*, Dò-trước) | free | how many tokens to think, or ask Gemini right away |
| **After answering** | hidden state at the answer brace (*answer-time probe*, Dò-sau) + entropy, length, text of the reasoning, self-grading | one extra forward pass (×1.26 the time of one solution) | keep, send to Gemini, or abstain |

Each probe is a logistic regression on a single 4,096-number vector (layer 24 of 36, fixed by a rule written in advance);
it trains in under a second on a laptop CPU. No threshold is hand-tuned: the user sets a goal (a checking budget, an
allowed error rate) and every remaining choice is made by a pre-written rule on the training and validation splits.

## Results

### 1. Reading the hidden state beats reading the output

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/signals_dark.png">
  <img alt="AUROC of seven self-assessment signals; the pooled agent 0.832 and the answer-time probe 0.808 lead" src="docs/assets/signals_light.png" width="100%">
</picture>

What a few points of AUROC buy, on the same 1,612 questions (17.5% wrong):

| Signal | AUROC | Wrong answers caught when checking 30% | Wrong answers left per 1,000 kept (keeping 70%) |
|---|---|---|---|
| No self-assessment | 0.500 | 30% | 175 |
| Thinking length | 0.671 | 54% | 116 |
| Token entropy (DeepConf) | 0.749 | 64% | 90 |
| Answer-time probe | 0.808 | 68% | 79 |
| **Agent (pooled)** | **0.832** | **73%** | **67** |

### 2. Acting on the confidence

| Action | Result | Status |
|---|---|---|
| Check the riskiest k% with Gemini | 50% checked → 92.8% accuracy (random: 85.3%; Gemini alone: 95.0%) | pre-registered, passed |
| Reach 3/4 of the gap to Gemini | 26–39% of the questions checked instead of 74–75% | benchmark 1.0 |
| Budget thinking before it starts | 1,452 vs 2,674 tokens per question at equal accuracy (0.752), live run | pre-registered, passed |
| Abstain with a guaranteed error rate | target 10% → observed 5.5% on VMMU | holds when calibration data match the new exam |

### 3. Cheaper and better than solving several times

Self-consistency samples several solutions and flags the question when they disagree. On all 917 test questions
(VMMU 417 + EXAMS-V 500, audited labels, `results/thesis/tables/viega/sc_19_11.md`):

| Method | Cost per question | AUROC | Agent − SC [95% CI] |
|---|---|---|---|
| **Agent**: one solution + one state read | **63 s** (×1.26) | **0.813** | |
| Self-consistency, 2 solutions | 101 s (×2) | 0.678 | +0.134 [+0.097; +0.172] |
| Self-consistency, 3 solutions | 151 s (×3) | 0.739 | +0.074 [+0.031; +0.112] |
| Both combined (mean rank) | — | 0.843 / 0.853 | |

### 4. The benchmark was wrong too

Where Qwen and Gemini agree on an answer that the key marks wrong, the question was re-solved **blind** (renamed image,
no key, no model answers shown). On EXAMS-V the key was wrong in **103 of 113** such questions — e.g. heating CaCO₃ gives
CaO + CO₂, but the key says "CaO + CO". These labels made one confirmatory hypothesis "pass": the probe had learned *which
kinds of questions carry wrong keys*, not to catch the model's errors. With audited labels the effect disappears. Lesson:
**audit the answer key before drawing any conclusion about model errors.**

### 5. The recipe holds on five models from three families

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/models_dark.png">
  <img alt="AUROC of entropy, the answer-time probe and the agent on five models" src="docs/assets/models_light.png" width="100%">
</picture>

Same 917 test questions, same protocol, plans hashed before any answer was generated:

| Model | Family | Thinking | Accuracy | Agent AUROC | Sent to Gemini (agent / random) | Pre-registered tests |
|---|---|---|---|---|---|---|
| Qwen3-VL-8B-Thinking | Qwen | long | 78.4% | 0.814 | 38% / 75% | 3/3 |
| Qwen3-VL-4B-Thinking | Qwen | long | 69.0% | 0.850 | 40% / 75% | 3/3 |
| Qwen3-VL-8B-Instruct | Qwen | none | 61.6% | 0.803 | 44% / 75% | 2/3 |
| GLM-4.6V-Flash | GLM | long | 67.4% | 0.770 | 45% / 75% | 2/3 |
| Ministral 3 8B Instruct | Mistral | none | 50.1% | 0.751 | 56% / 75% | 3/3 |

The answer-time probe is the best single signal on all five models. The two failed tests mark the boundary: when a model
barely writes a solution (Instruct), entropy has nothing to measure and pooling only adds noise; on GLM, entropy is almost
as good as the probe. Self-assessment is weaker outside the Qwen family, and reading the best layer instead of the
pre-set one gains at most +0.007, so the gap is the model's, not the probe's.

### 6. Is an agent needed, or would a fixed rule do?

Each action can be done by a fixed rule, and those rules are the baselines. Honest answer from the data: most of the gain
comes from the self-assessment signal itself, not from the agent framing.

| Decision | Fixed rule | Rule + probe | Agent |
|---|---|---|---|
| Check with Gemini (share of questions to close 3/4 of the gap, VMMU / EXAMS-V) | random: 74% / 75% | send top-k by the probe: 44% / 28% | **39% / 26%** |
| Thinking budget, MMMU-Pro (tokens vs thinking to the end, same Gemini calls; replay) | token cap: 75.3% | 63.5% | **63.0%** |
| Thinking budget, VMMU (same, replay) | token cap: 60.1% | 49.9% | **36.8%** (and 83.7% vs 80.6% correct) |

Adding the probe to a simple rule already beats the token-only rule by a wide margin. The agent adds clearly on the VMMU
budget and on pooled confidence (+0.025 AUROC), only a little on checking. Its practical value is that no threshold has
to be hand-tuned per exam set and one estimate drives all three actions.

## What did not work

Reported in full in the thesis, because they shaped the design:

- **Fixing errors inside the model.** Thinking twice as long, describing the image, self-OCR, self-zoom, structured
  reasoning, retrieving similar questions: none beat a plain rerun after correction for multiple tests. The largest error
  class is missing knowledge, which no rephrasing supplies.
- **Pooling vs the probe on the official keys.** The pre-registered test that the pooled agent beats the probe failed
  (signals from one model overlap); it wins clearly only on audited labels and on GLM.
- **Replicating the Gemini check in English.** It failed on the confirmation set — traced back to wrong answer keys.
- **Local verifiers.** OCR, a second open model (Gemma 4), a process reward model (VisualPRM) and an arithmetic checker
  did not add to the agent. Only a much stronger model helps, so the external model is an *action*, not a signal.
- **Gemma 4 as the non-thinking test model** wrote very long answers and could not finish in the compute budget; it was
  replaced by Ministral 3 before any of its results were read (logged in `docs/plan_khac_ho_14_11_lech.md`).

## Benchmark and protocol

| Split | English | Vietnamese | Used for |
|---|---|---|---|
| Train (Học) | MMMU-Pro 930 | VMMU 436 (141 exams) | fitting probes and the pooling head |
| Validation (Chọn) | MMMU-Pro 300 | VMMU 206 (85 exams) | choosing layer, tools, thresholds |
| Test (Chấm) | EXAMS-V 500 | VMMU 417 (114 exams) | scored **once** |
| Reserve (Dự trữ) | EXAMS-V 697 | — | one confirmatory test |

- **Split by exam, by code.** No exam appears in two splits; the split is a fixed hash of the exam id, not hand-picked.
  This is a precaution: on the training split the probe scored 0.770 on VMMU when split by exam and 0.750 when split
  by question, so no inflation was seen on this data.
- **Pre-register, score once.** Every hypothesis family has a plan written and hashed before its run; deviations are
  appended as dated notes; anything decided after seeing labels is labelled exploratory. The full ledger, including the
  failures, is the table in `thesis/content/phu_luc.tex` (kept in the repository, not compiled into the final PDF).
- **Hardware.** Free Kaggle 2×T4 sessions, plus about 20 USD of Modal L4 time and Gemini calls; llama.cpp b11053 with Q4_K_M weights for
  generation, transformers fp16 for reading states.

## Repository map

```
thesis/                  thesis (LaTeX, Vietnamese) -> main.pdf; hinh/ = TikZ figures; slides/ = final defence deck,
                         speaking script with Q&A, test-session guide, and the earlier beamer draft bao_ve.tex
docs/                    pre-registrations (*_prereg.md, plan_*.md + .sha256), logged deviations (*_lech.md), design notes
results/thesis/
  tables/viega/          one Markdown table per analysis (the source of every number in the thesis)
  runs/E*/               per-question outputs: answer, reasoning trace, tokens, latency
  viega/                 audits (label_audit_*.json), scores, run orders
src/thesis/              agent.py (planner, memory, self-check, agent loop) · agent_live.py (live tools) · data, prompts, runner,
                         client, CLI, benchmark split; module map by architecture tier in src/README.md
src/{benchmark,data,evaluation,models,analysis,utils}/   VMMU adapter, loaders, official scorer, providers
scripts/                 extract_*.py (hidden states) · score_*.py (one scorer per plan) · make_kaggle_*.py (GPU jobs)
patches/                 llama.cpp patch that returns hidden states from the serving model
diagnosis/               failure annotations and reports of the original diagnosis phase
configs/                 model and backend registry
```

Main result tables: `final_v1_08_11.md` (benchmark 1.0), `auroc_meaning_13_11.md`, `mm_14_11.md` + `extra_mm_14_11.md`
(five models), `layers_mm_15_11.md`, `sc_14_11.md` (self-consistency), `reserve_07_11.md` (confirmation).

## Reproduce

```bash
conda create -n vmmu-thesis python=3.10 && conda activate vmmu-thesis
pip install -r requirements.txt              # GPU state reading also needs torch, transformers==5.16.1, accelerate, bitsandbytes
cp .env.example .env                         # GEMINI_API_KEY only if you call Gemini; never commit .env
# VMMU images -> data/data/ (Hugging Face: anvo25/vmmu); EXAMS-V and MMMU-Pro are fetched by the build scripts
python -m pytest tests -q
```

What is in the repository and what is not:

- **Included:** every per-question answer and reasoning trace, every audit, every result table, every plan and its hash.
- **Not included (size or licence):** hidden-state caches (several GB, regenerate with `scripts/extract_*.py` on a GPU),
  model weights, the benchmark images, Kaggle/Modal bundles (regenerate with `scripts/make_kaggle_*.py`).

Typical entry points:

```bash
python -m src.thesis.cli status                      # diagnosis pipeline (build-sets, run-condition, run-intervention, ...)
python scripts/make_kaggle_mm_14_11.py mis           # build a Kaggle job that generates answers for one model
python scripts/score_mm_14_11.py                     # score the five models (needs the hidden states)
python scripts/score_sc_14_11.py                     # agent vs self-consistency
python scripts/readme_figures.py                     # regenerate the figures in this README
```

Integrity notes: sample ids contain the answer key (`_key_<GT>_`) and must never enter a prompt; prediction files are
never overwritten; the error-type labels of the diagnosis phase were proposed by an LLM and reviewed by one person; the
blind key audit was solved mostly by Claude, a commercial LLM whose exact version was not recorded, and by strong students
for a few VMMU subjects. A chemistry expert confirmed it on a random sample of 30 chemistry items; the other EXAMS-V
subjects have not been checked by an expert (see the thesis limitations).

## Citation

```bibtex
@thesis{hoang2026viega,
  author = {Hoàng Minh Quyền},
  title  = {Nghiên cứu chẩn đoán lỗi và xây dựng tác tử tự đánh giá độ tin cậy cho mô hình suy luận đa phương thức
            trên đề thi tiếng Việt và tiếng Anh},
  school = {VNU University of Engineering and Technology},
  type   = {Bachelor's thesis},
  year   = {2026},
  url    = {https://github.com/EddyTryToCode/ViEGA}
}
```

## Acknowledgements

Supervised by Assoc. Prof. Nguyễn Việt Hà and MSc. Nguyễn Thị Thùy Linh (UET–VNU). Built on Qwen3-VL, GLM-4.6V,
Ministral 3, llama.cpp, the VMMU, EXAMS-V and MMMU-Pro benchmarks, and free GPU time from Kaggle.
