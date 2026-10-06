# KẾ HOẠCH THESIS — BẢN CUỐI (FINAL)
## ViEGA: Chẩn đoán lỗi phản thực tế & lựa chọn can thiệp tối thiểu cho mô hình suy luận đa phương thức

**Ngày chốt:** 2026-10-01 · **Kế thừa:** `CONTEXT_HANDOFF_v2.0_ViEGA.md` · **Ledger số liệu:** `results/thesis/baseline_ledger.csv`
**Mục tiêu:** đồ án sinh viên chặt chẽ, đúng mục tiêu, thuyết phục — **chi phí tiền mặt mục tiêu: $0**, trần dự phòng **$10**.
**Thời gian:** 8 ngày làm việc. Ngày 0 (không cần API/GPU) đang được thực hiện.

---

## 0. CHIẾN LƯỢC CHI PHÍ: TỰ HOST THAY VÌ TRẢ THEO TOKEN

Chi phí gần như hoàn toàn đến từ **token suy luận của Qwen3-VL-8B-Thinking**: ~5.000 lượt × ~5,5k token ≈ **27M token output**. Trên OpenRouter là ~$60. **Tự host thì miễn phí**, và còn **tốt hơn về mặt khoa học**.

| Nguồn | Chi phí | Dùng cho | Ghi chú |
|---|---|---|---|
| **Kaggle Notebook, GPU T4×2** | $0 (~30 giờ GPU/tuần, phiên tối đa 9–12 giờ) | Qwen3-VL-8B-Thinking + Instruct, **cùng file GGUF Q4_K_M với baseline**, qua `llama-server` | Nguồn chính. Chạy theo phiên, có resume |
| **Modal Starter** | $0 trong $30 credit/tháng (L4 ≈ $0,80/giờ) | Nguồn phụ, chạy song song với Kaggle | Đã có sẵn `scripts/modal_qwen_thinking.py` (llama.cpp, L4). Tháng 10 có credit mới |
| **Gemini API free tier** | $0 (Flash-Lite ~500 request/ngày; Flash ~20 request/ngày) | Sinh biến thể tự động (OCR, bbox, mô tả trung lập) cho ~610 ảnh | Không đạt cổng chất lượng → Gemini 3.8 Flash trả phí (< $1) |
| **OpenRouter `:free`** | $0 (giới hạn tốc độ) | Gemma-4-31B-it (khái quát hoá); model text mạnh cho C5/I5 | Chọn model cụ thể ở smoke test |
| **Artifact có sẵn** | $0 | Baseline 2.548 câu, Gemini full run (= can thiệp I6), Instruct full run, P2 pilot, visual tags | Xem ledger |

**Lợi ích khoa học của việc tự host:** thí nghiệm mới chạy **đúng backend của baseline** (llama.cpp + Q4_K_M). Nhờ vậy loại được confound đã phát hiện: P2 và 62 ca recovery chạy qua OpenRouter, nơi **không có trần thinking 12k** (median 17,4k token output so với trần 12.005 ở local). Prompt token ở hai bên tương đương nhau (median 2.530 so với 2.231).

**Rủi ro duy nhất là thông lượng.** Ước tính chưa đo:
- llama.cpp với 8 slot song song trên một T4 đạt ~100–150 token/s tổng → 2×T4 cần ~25–35 giờ cho 27M token.
- Kết hợp Modal L4 thì xong trong ~2 ngày.
- **Ngày 1 đo thật trong 10 phút** rồi chốt phân bổ theo quy tắc ở mục 7.

**Nếu thiếu thông lượng thì giảm khối lượng, không trả tiền**, theo thứ tự cắt (mục 7). Chỉ dùng OpenRouter trả phí cho phần lẻ cuối cùng nếu thật cần (≤ $10).

---

## 1. BÀI TOÁN, GIẢ THUYẾT, ĐÓNG GÓP

### 1.1 Bài toán
> Khi một mô hình suy luận đa phương thức trả lời sai, **năng lực nào là nút thắt** của từng ca lỗi, và chẩn đoán đó có giúp **chọn can thiệp tối thiểu** (hồi phục nhiều hơn, gây hại ít hơn, rẻ hơn can thiệp đồng loạt) không?

VMMU là **testbed chính**; MMMU-Pro là **kiểm tra khái quát hoá**.

### 1.2 Giả thuyết (đăng ký trước — `docs/analysis_plan_prereg.md`, hash ghi vào `RESEARCH_DIARY.md` trước khi chạy)

| RQ | Giả thuyết | Kiểm định |
|---|---|---|
| RQ1 Chẩn đoán | **H1:** Lỗi không đồng nhất: không họ nào > 70% số ca lỗi ổn định; phân bố họ phụ thuộc loại hình | CI bootstrap; χ² họ × visual type (Cramér's V) |
| RQ2 Chẩn đoán → can thiệp | **H2:** Trên cùng một ca, can thiệp *khớp* họ chẩn đoán hồi phục nhiều hơn can thiệp *không khớp* | GLMM logit `recovered ~ intervention × family + (1\|item)`; tương phản matched − mismatched, bootstrap theo item |
| | **H2b:** Lợi ích của P2 vượt cả retry và chỉ-yêu-cầu-chốt-đáp-án | McNemar chính xác, Holm |
| RQ3 Định tuyến | **H3:** ViEGA (chỉ dùng tín hiệu có lúc test) đạt accuracy ≥ chính sách đồng loạt tốt nhất với chi phí thấp hơn | Grouped 5-fold CV; Pareto; bootstrap |
| RQ4 Khái quát hoá | **H4:** Thứ tự các họ lỗi lặp lại trên ≥ 2/3 model và trên MMMU-Pro | Ước lượng lặp lại; interaction model × family |

### 1.3 Đóng góp
1. Giao thức **chẩn đoán phản thực tế mức từng ca**, có đối chứng retry/gây hại, và biến thể tự động **được kiểm chứng** với biến thể do người làm.
2. Bằng chứng thực nghiệm về cấu trúc lỗi trên đề thi tiếng Việt (3 model) + MMMU-Pro.
3. Kiểm định rằng chẩn đoán dự đoán được can thiệp hiệu quả (H2) + ablation P2.
4. **ViEGA-V0/V1:** bộ định tuyến diễn giải được trên trục chi phí–độ chính xác.
5. **Audit đánh giá:** rò đáp án qua metadata (100% ID); độ nhạy parser/backend (ledger); chất lượng GT trên mẫu gán nhãn.

---

## 2. ĐỊNH VỊ TÀI LIỆU

| Công trình | Làm gì | Khác ViEGA |
|---|---|---|
| VMMU (arXiv:2508.13680) | Benchmark; lỗi chính là grounding + reasoning, không phải OCR; split-MM +~6 điểm (tổng hợp) | Không chẩn đoán từng ca, không chọn can thiệp |
| MMMU (arXiv:2311.16502) | Phân tích tay 150 lỗi GPT-4V | Thủ công, không kiểm chứng bằng can thiệp |
| MMMU-Pro (arXiv:2409.02813) | `vision` ghép cặp với `standard` | Benchmark khái quát hoá |
| MMStar (arXiv:2403.20330) | Câu không cần ảnh / rò rỉ dữ liệu | Cơ sở cho C4 và audit |
| Prism (arXiv:2406.14544) | Tách perception/reasoning | Mức mô hình, không mức từng ca |
| Lost in Perception (arXiv:2609.18991) | Caption người viết/sửa để tách lỗi | **Gần nhất.** Không định tuyến, không chi phí/gây hại |
| CADET (arXiv:2609.38851) | Can thiệp điều kiện tiên quyết; N/S-Score | Benchmark phân rã sẵn; ta xét lỗi tự nhiên + chọn can thiệp |
| ViCrop (arXiv:2502.17422) | Crop dựa trên attention | Một can thiệp; ta hỏi *khi nào* cần |
| AutoTool (arXiv:2605.19852) | Tool có thể gây hại; học gọi tool bằng RL | Ta dùng chẩn đoán diễn giải được |
| More Thought, Less Accuracy? (arXiv:2509.25848) | Suy luận dài → "quên" thông tin thị giác | Giả thuyết Thinking so với Instruct |
| BEST-Route (arXiv:2506.22716) | Định tuyến cost-aware | Khung cho trục chi phí |

**Gap:** chưa công trình nào chẩn đoán *từng lỗi tự nhiên* bằng biến thể đầu vào ghép cặp rồi **kiểm định xem chẩn đoán có chọn đúng can thiệp không** (tính cả hồi phục, gây hại, chi phí), trong bối cảnh không phải tiếng Anh với đầu vào gộp text–ảnh. ⚠️ Phải đọc full-text Lost in Perception + CADET để xác nhận.

Lit-matrix: ≥ 30 tài liệu đã xác minh, theo 6 nhóm (benchmark & phân tích lỗi · tách perception/reasoning · can thiệp thị giác · suy luận lúc test · định tuyến/compute thích ứng · phương pháp đánh giá & độ tin cậy gán nhãn).

---

## 3. DỮ LIỆU

| Tập | Thành phần | Vai trò |
|---|---|---|
| **H** (210 câu `random_subset`) | 65 lỗi + 145 đúng; biến thể **do người làm** (text, crop, mô tả) | Chẩn đoán chuẩn vàng · kiểm chứng biến thể tự động · đo gây hại |
| **F** (200 lỗi bổ sung) | Phân tầng domain × visual type từ 795 lỗi còn lại, **ưu tiên IQTest** (H không có IQTest), seed cố định | Tăng cỡ mẫu → **265 ca lỗi** được chẩn đoán |
| **M** (MMMU-Pro, 200 câu) | Phân tầng theo discipline; `vision` ghép cặp `standard (10 options)` | Khái quát hoá benchmark |

**Biến thể tự động** (Gemini free tier):
- Sinh `question_text`, `visual_bbox`, `neutral_description` (cấm suy luận/đáp án).
- Lọc rò rỉ: từ khoá + kiểm tra bằng LLM text + người xem 40 mẫu.
- **Cổng G1** (trên H): κ đúng/sai từng câu giữa bản tự động và bản người làm ≥ 0,6 **và** chênh accuracy ≤ 5 điểm.

---

## 4. THÍ NGHIỆM

**Quy ước:**
- **Backend:** llama.cpp `llama-server` + Qwen3-VL-8B-Thinking Q4_K_M (giống baseline).
- **Sampling:** temperature 0, top_p 1, top_k 40, seed 3407, thinking budget 12.000, max 16.384 — giống `run_config.yaml` của baseline.
- **Parser:** `src/evaluation/scorer.py`.
- **Output:** `results/thesis/<exp>/<model>/<condition>/predictions.jsonl` + `run_config.yaml`. Không ghi đè artifact cũ; giữ clean input contract.

### E1 — Thang chẩn đoán (RQ1) · H (người + tự động), F (tự động)

| Mã | Đầu vào |
|---|---|
| C0′ | trang gộp, chạy lại |
| C1 | text câu hỏi + crop hình |
| C2 | C1 + mô tả |
| C3 | text + mô tả, không ảnh |
| C4 | chỉ text |
| C5 | C3 đưa cho model text mạnh (free), chỉ chạy trên ca C3 sai |

**Quy tắc quy lỗi** (áp dụng cho ca sai ở C0 và C0′):
```
C0′ đúng → UNSTABLE
C1 đúng → INTEGRATION (≈E2/E3)
C1 sai, C2∨C3 đúng → VISUAL-EVIDENCE (≈E1/E4)
C3 sai, C5 đúng → REASONING-CAPACITY (≈E5)
C3 sai, C5 sai → KNOWLEDGE/ITEM-HARD (kiểm tra GT)
cờ phụ: C4 đúng → PRIOR-SOLVABLE
không đơn điệu → ghi nhận, phân tích độ nhạy
```

### E2 — Can thiệp lúc test (RQ2) · 265 ca lỗi + 145 ca đúng của H

| Mã | Can thiệp | Họ khớp | Lượt Thinking |
|---|---|---|---|
| I0 | Retry = C0′ (tái dùng) | đối chứng | 0 |
| I1 | Chỉ yêu cầu chốt đáp án (chỉ 265 ca lỗi) | đối chứng của P2 | 1 |
| I2 | P2 structured reasoning | REASONING | 1 |
| I3 | Instruct OCR → Thinking trả lời với text + ảnh | INTEGRATION | 1 |
| I4 | Instruct đưa bbox → crop → Thinking trả lời | VISUAL-EVIDENCE | 1 |
| I5 | Instruct mô tả → model text mạnh trả lời | REASONING-CAPACITY | 0 |
| I6 | Escalate = dự đoán Gemini đã có | tham chiếu | 0 |
| I7 | Nới trần thinking 12k → 24k (prompt gốc) — **chỉ trên ca lỗi cạn budget** | BUDGET-EXHAUSTED (cờ cắt ngang mọi họ) | 1 (dài) |

**Cờ cắt ngang BUDGET-EXHAUSTED** (baseline dùng ≥ 12.000 token output): báo cáo phân bố họ riêng cho nhóm có cờ và nhóm không có cờ. Câu hỏi bổ sung: các ca cạn budget là do *thiếu compute* (I7 hồi phục) hay do *suy luận không hội tụ vì bằng chứng mơ hồ* (C1–C3 hồi phục và rút ngắn reasoning)?

### E3 — ViEGA định tuyến (RQ3) · không cần gọi model
- **Tín hiệu lúc test:** domain, visual type, độ dài reasoning, bất đồng C0/C0′, độ khớp text OCR, mức tin cậy tự báo.
- **Chính sách:** baseline · từng I_k đồng loạt · escalate-all · V0 (quy tắc) · V1 (cây quyết định nông) · oracle.
- **Đánh giá:** grouped 5-fold CV; accuracy có trọng số về toàn benchmark, hồi phục, gây hại, token/câu, tỉ lệ escalation, đường Pareto.

### E4 — Khái quát hoá (RQ4)
- Instruct (tự host) và Gemma-4-31B (`:free`) trên H: C0′–C4.
- MMMU-Pro 200 câu (Thinking, tự host): C0 `vision`, C1 `standard`, C4 chỉ text.

### E5 — Kiểm chứng bằng người ($0)
- 100 ca lỗi phân tầng (≥ 15 ca/họ), gán mù (không thấy nhãn máy), thang tin cậy 3 mức có định nghĩa.
- **Annotator thứ hai** (bạn cùng lớp) gán 30 ca → κ liên người gán.
- Người gán chính gán lại 30 ca sau ≥ 3 ngày → κ nội người gán.
- Bộ 224 ca cũ: giữ làm pilot, audit GT và động lực phương pháp.

### E6 — Độ bền ($0)
Parser chặt so với lỏng · backend (local so với OpenRouter, dùng 62 ca recovery + P2 pilot làm bằng chứng có sẵn) · loại ca GT đáng ngờ / mô tả bị cờ · bản người làm so với bản tự động.

---

## 5. THỐNG KÊ (đăng ký trước)

| Mục đích | Phương pháp |
|---|---|
| Tỉ lệ | Clopper–Pearson; bootstrap theo item (10.000 lần) |
| Ghép cặp | McNemar chính xác; Holm trong từng họ giả thuyết |
| H2 | GLMM logit, random intercept theo item; kiểm tra lại bằng GEE |
| Gán nhãn | Cohen's κ + CI bootstrap |
| Định tuyến | Grouped CV; diện tích dưới Pareto; bootstrap |
| Suy ra toàn benchmark | Trọng số nghịch đảo xác suất chọn mẫu |
| Cỡ mẫu | 265 ca lỗi, thiết kế trong-item: phát hiện chênh hồi phục ~10 điểm với power ≈ 0,8; tương phản theo họ nhỏ chỉ báo cáo kèm CI |

---

## 6. KHỐI LƯỢNG TÍNH TOÁN

| Hạng mục | Lượt Thinking | Lượt Instruct/khác |
|---|---|---|
| E1 · H bản người làm (C0′–C4) | 1.050 | — |
| E1 · H bản tự động (C1–C4) | 840 | — |
| E1 · F bản tự động (C0′–C4) | 1.000 | — |
| E2 · I1 + I2/I3/I4 | 1.495 | ~820 (OCR/bbox) |
| E4 · Instruct trên H | — | 1.050 |
| E4 · MMMU-Pro | 600 | — |
| **Tổng** | **~5.000 (~27M token output)** | **~1.900 (rẻ, nhanh)** |

---

## 6b. DỰ TÍNH TỐC ĐỘ (ước tính 2026-10-01 — Ngày 1 phải đo lại)

**Cơ sở tính:**
- **Mốc thực đo:** baseline trên RTX 3090, mỗi lần một request, đạt **109,8 token/s** (tổng token / tổng latency).
- **Decode bị giới hạn bởi băng thông bộ nhớ:** mỗi bước đọc trọng số Q4_K_M (~5,0 GB) + KV cache (~147 KB/token).
- **Ngữ cảnh trung bình** (có trọng số theo token) ≈ 7.400 token → ~1,1 GB KV mỗi chuỗi.
- **Hiệu suất băng thông suy ra:** 3090 đạt ~72% → áp 60–72% cho GPU khác, nhân thêm 0,8 cho overhead batching và attention trên Turing.

| Cấu hình | Slot | Token/s tổng (ước tính) | Token/giờ |
|---|---|---|---|
| Kaggle 1×T4 (320 GB/s, 16 GB), KV f16 | 3 | 45–75 | 0,16–0,27M |
| **Kaggle 2×T4** (2 server) | 3 + 3 | **90–150 (trung tâm ~120)** | **~0,43M** |
| Kaggle 2×T4, KV q8_0 (deviation) | 4 + 4 | 130–190 | ~0,58M |
| Modal L4 (300 GB/s, 24 GB, ~$0,80/giờ) | 6 | 80–110 | ~0,35M |
| **Modal A10G** (600 GB/s, 24 GB, ~$1,10/giờ — kiểm tra giá) | 6 | 160–220 | ~0,68M |

Prefill (ảnh + ~2,3k token prompt) chỉ mất ~2–3 giây/request, không đáng kể so với decode (~5–8k token output).

**Khối lượng token output** (dùng độ dài trung bình baseline theo tập: H 4,8k; ca lỗi 7,3k; F 8,1k):

| Khối | Token output | Giờ trên Kaggle 2×T4 (~120 tok/s) |
|---|---|---|
| P1 · E1 trên H, bản người làm (5 điều kiện) | 5,1M | ~12 giờ (9–16) |
| P2 · E2 trên H (I1/I2/I3/I4) | 3,6M | ~8 giờ |
| P3 · E1 trên H, bản tự động (4 điều kiện) | 4,0M (2,0M nếu chỉ 105 câu) | ~9 giờ (4,5) |
| P4 · E1 + E2 trên F | 14,9M | ~35 giờ |
| P5 · MMMU-Pro 200 × 3 | ~3M | ~7 giờ |
| I7 · trần 24k trên 131 ca cạn budget (2 slot) | ~2,4M | ~8 giờ |
| Bước tool của Instruct (~250 token output, bị chặn bởi prefill) | nhỏ | ~1–2 giờ |
| **Tổng** | **~33M** | **~80 giờ** |

**Kết luận:**
- Riêng Kaggle (30 giờ/tuần ≈ 13M token) **không đủ** cho cả kế hoạch trong 8 ngày.
- **Phân bổ khuyến nghị (vẫn $0):**
  - **Modal A10G với $30 credit** ≈ 27 giờ ≈ **18M token**. Chạy song song 3–4 GPU thì xong trong ~7–9 giờ thực. Dùng cho P4 và P5 (khối lớn, ít tương tác).
  - **Kaggle 2×T4 (một tuần quota)** ≈ **13M token**, dùng cho P1, P2, I7 và bước tool của Instruct.
  - **Tổng ~31M token**, thiếu ~2M → **P3 chạy 105 câu** thay vì 210. Cổng G1 vẫn đủ cỡ mẫu.
- Nếu đo thực tế thấp hơn ~30% so với ước tính → bỏ E2-I1 trên F, rồi giảm F xuống 150 ca. Không trả thêm tiền.
- Nếu quota Kaggle tuần sau reset trong 8 ngày → thêm ~13M token, chạy đủ P3.

## 6c. SO SÁNH NGUỒN TÍNH TOÁN (Qwen3-VL-8B-Thinking, ~33M token output)

| Nguồn | Giá | Thông lượng (ước tính) | $/1M token output | Tổng cho 33M | Ghi chú |
|---|---|---|---|---|---|
| OpenRouter API | $0,18 in / $2,10 out | không giới hạn | ~$2,17 | **~$72** | Khác backend baseline |
| Máy local RTX 3050 4 GB | $0 | ~3–5 tok/s (model 6,2 GB không vừa VRAM) | — | > 2.000 giờ | **Không khả thi** |
| Kaggle 2×T4 | $0, 30 giờ/tuần | ~0,43M/giờ | $0 | 13M/tuần | Phiên ≤ 9–12 giờ |
| Modal A10G | $30 credit/tháng, sau đó ~$1,10/giờ | ~0,68M/giờ | $0 → ~$1,6 | 18M miễn phí | Đã có script Modal |
| **Vast.ai RTX 3090** | on-demand $0,12–0,22/giờ; spot ~$0,08 | ~0,9M/giờ (5 slot) | **$0,09–0,24** (spot) | **~$3–8** | **Cùng loại GPU với baseline** |
| Vast.ai / RunPod RTX 4090 | $0,29–0,59 / ~$0,34 giờ | ~1,0M/giờ | $0,3–0,6 | $10–20 | Không lợi hơn 3090 cho decode |

Runner có resume theo `sample_id`, nên dùng được **spot instance** (rẻ nhất, có thể bị ngắt).

**Quyết định:** Kaggle (P1 + P2, $0) + **thuê 2× RTX 3090 trên Vast.ai** cho P3–P5 + I7 (~25M token ≈ 27 giờ GPU ≈ 14 giờ thực, **~$3–6**). Modal credit giữ làm dự phòng.
- Ưu điểm: chạy đủ kế hoạch, không phải cắt P3; xong trong ~2 ngày; cùng GPU (RTX 3090) và cùng backend (llama.cpp Q4_K_M) với baseline.
- **Không dùng vLLM:** nhanh hơn 3–5× nhưng đổi định dạng lượng tử hoá so với baseline.

## 6d. GÁN NHÃN — THỨ TỰ VÀ CÔNG CỤ

**Nguyên tắc:** nhãn **người** là chuẩn kiểm chứng (E5) và không thay được. LLM chỉ làm **người gán thứ hai có đo độ đồng thuận** và làm các việc phụ (gắn visual type, audit GT).

| Bước | Khi nào | Việc | Ai/công cụ | Chi phí |
|---|---|---|---|---|
| A0 | **Ngay (Ngày 0–1)** | Codebook v2: định nghĩa vận hành, cây quyết định E1–E7 + họ phản thực tế, thang tin cậy 3 mức, ví dụ lấy từ bộ 224 | Claude soạn, Quyền duyệt | $0 |
| A1 | Ngày 1 | Gắn `visual_type` cho 145 ca đúng của H (đang thiếu; cần cho H1 χ² và router) | Gemini Flash-Lite free tier / Gemma-4-31B `:free` | $0 |
| A2 | Ngày 1–2 | **Hiệu chuẩn LLM-judge trên bộ 224 cũ:** đo κ với nhãn người cho cờ GT đáng ngờ và nhãn E | Gemini 3.8 Flash batch | ~$1 |
| A3 | Ngày 3 | Viewer gán mù (ẩn nhãn máy, hiện output C0–C5) | Claude code | $0 |
| A4 | Ngày 3–4 | **Gán mù 100 ca:** 65 ca lỗi của H trước (có biến thể người làm = bằng chứng tốt nhất), rồi 35 ca từ F (~7 giờ) | Quyền | $0 |
| A5 | Ngày 4 | LLM gán độc lập cùng 100 ca → κ người–LLM; 30 ca chéo với một họ model khác → κ LLM–LLM | Gemini 3.8 Flash + GPT-6-luna | ~$1–2 |
| A6 | Ngày 3–5 | Bạn cùng lớp gán 30 ca → κ liên người gán | bạn cùng lớp | $0 |
| A7 | Ngày 8 | Quyền gán lại 30 ca (≥ 3 ngày sau) → κ nội người gán | Quyền | $0 |

**Chọn model LLM-judge** (~500 lượt, mỗi lượt ~8k token vào gồm ảnh + đề + CoT cắt đầu/cuối + codebook, ~0,6k token ra; giá OpenRouter 2026-10-01):

| Model | In / out ($/1M) | Chi phí ~500 lượt | Nhận xét |
|---|---|---|---|
| **Gemini 3.8 Flash (batch)** | 0,375 / 1,875 | **~$2** | **Chọn làm judge chính:** 91,2% trên chính VMMU → năng lực đọc đề tiếng Việt + hình đã được chứng minh |
| Gemini 3.8 Flash (thường) | 0,75 / 3,75 | ~$4 | Nếu cần nhanh hơn batch |
| Gemini 3.1 Flash-Lite | 0,25 / 1,50 (free tier ~500 lượt/ngày) | $0–1,4 | Đủ cho A1 (gắn visual type), yếu hơn cho chẩn đoán |
| GPT-6-luna | 0,10 / 0,50 | ~$0,5 | **Judge thứ hai khác họ** cho κ LLM–LLM |
| Gemma-4-31B `:free` | 0 | $0 | Bị giới hạn tốc độ; dùng cho A1 |
| Qwen3-VL-235B | 0,21 / 1,90 | ~$1,4 | **Tránh:** cùng họ với model được chẩn đoán (thiên vị) |
| Claude Haiku 4.5 | 1,0 / 5,0 | ~$5,4 | Đắt hơn, không có lợi thế rõ trên dữ liệu này |

Lưu ý phương pháp: Gemini cũng là mô hình tham chiếu và sinh biến thể tự động → báo cáo rõ; κ LLM–LLM với GPT-6-luna giúp kiểm tra thiên vị cùng nguồn. **LLM không bao giờ thay nhãn người trong kiểm định chính.**

**Tổng tiền mặt dự kiến của toàn bộ thesis:** GPU ~$3–6 + judge ~$2–3 ≈ **$5–10** (so với ~$72 nếu dùng API cho mọi lượt chạy).

## 7. THỨ TỰ ƯU TIÊN & CẮT GIẢM THEO THÔNG LƯỢNG

Ngày 1 đo token/s thật trên Kaggle T4×2 và Modal L4 với 4/8/16 slot. Sau đó:

| Ưu tiên | Khối | Lượt | Lý do |
|---|---|---|---|
| P1 (bắt buộc) | E1 · H bản người làm | 1.050 | Lõi của RQ1, không phụ thuộc biến thể tự động |
| P2 (bắt buộc) | E2 trên H (I2/I3/I4 × 210 + I1 × 65) | 695 | Lõi của RQ2/RQ3 |
| P3 | E1 · H bản tự động (cổng G1) | 840 | Mở khoá F. **Có thể giảm còn 105 câu (420 lượt)** |
| P4 | E1 + E2 trên F | 1.000 + 800 | Tăng power cho H2 |
| P5 | MMMU-Pro | 600 | Khái quát hoá benchmark. **Có thể giảm còn 100 câu** |

Nếu chỉ hoàn thành P1–P3: thesis vẫn trả lời đủ RQ1–RQ3 (65 ca lỗi + 145 ca đúng) và RQ4 qua model, nhưng H2 sẽ được báo cáo là *exploratory* do cỡ mẫu nhỏ.

---

## 8. LỊCH

**Ngày 0 (hôm nay, không cần GPU/API) — đang làm**
- [x] `baseline_ledger.csv` — mọi chênh lệch số liệu cũ đã truy được nguồn
- [x] Hạ tầng `src/thesis/` — **20/20 test offline pass** (backend mock), gồm:
  - `data`, `prompts`: tập H/F, biến thể người làm/tự động; template C1 khớp prompt VMMU byte-for-byte;
  - `client`: OpenAI-compatible, nhiều server, retry, chặn chi phí;
  - `runner`: resume, provenance, tool cache, I1–I5, I7;
  - `attribution`, `stats`, `routing`, `analysis`, `variants_gen`;
  - `cli`: `build-sets`, `run-condition`, `run-intervention`, `gen-variants`, `status`.
- [x] Tập H (210) và F (200, IQTest = 40, seed 3407): `results/thesis/sets/`
- [x] `docs/analysis_plan_prereg.md` (bản nháp, chờ duyệt) · `docs/ViEGA_design.md`
- [x] Phân tích lại artifact có sẵn: `scripts/thesis_offline_analysis.py` → `results/thesis/tables/offline/`. Phát hiện chính là cạn ngân sách suy luận (mục 10, ý 4b).
- [x] Notebook Kaggle `notebooks/Thesis_Kaggle_Runner.ipynb` + bundle `scripts/export_kaggle_bundle.py` (463 MB, không chứa key)
- [ ] (Ngày 3) Viewer gán nhãn mù cho E5

**Lệnh chạy chính** (sau khi có server):
```bash
python -m src.thesis.cli run-condition --exp E1 --set H --condition C0 --model thinking            # C0′
python -m src.thesis.cli run-condition --exp E1 --set H --condition C1 --source human --model thinking
python -m src.thesis.cli gen-variants  --set H+F                                                     # Gemini free tier
python -m src.thesis.cli run-condition --exp E1 --set H --condition C5 --source human --model text_reasoner_free --failures-only
python -m src.thesis.cli run-intervention --exp E2 --set H --name I3 --model thinking --tool-model instruct
python -m src.thesis.cli run-intervention --exp E2 --set H --name I5 --model text_reasoner_free --tool-model instruct
python -m src.thesis.cli status
```

### LỊCH CHÍNH THỨC (chốt theo người nghiên cứu, 2026-10-01)

**Ngân sách:** ~$5 credit Google Gemini API. Thuê GPU từ 05/10 (~$3–6) nếu có tiền, nếu không thì dùng Kaggle + Modal miễn phí.
**Mốc:** báo cáo tiến độ **08/10** · hoàn thành **15/10**.

#### Giai đoạn A — 01→04/10: việc không cần GPU (Gemini ≤ $4, giữ $1 dự phòng)

| Ngày | Việc | Ai | Chi phí |
|---|---|---|---|
| 01–02/10 | Codebook gán nhãn v2; chọn bộ 100 ca; viewer gán mù v2 | C | $0 |
| 01–02/10 | Script LLM-judge + sổ chi tiêu cộng dồn (chặn cứng); smoke 2 lượt | C | ~$0,02 |
| 02/10 | Gắn visual type 145 ca đúng của H (Gemini 3.1 Flash-Lite) | C | ~$0,1 |
| 02/10 | Sinh biến thể tự động cho H + F (410 ảnh, Gemini 3.1 Flash-Lite) + audit rò rỉ | C (+ Q xem 40 mẫu) | ~$1,2 |
| 02–04/10 | **Gán nhãn người 100 ca** (65 ca lỗi H + 35 ca F); mỗi ngày ~35 ca | **Q** | $0 |
| 03/10 | LLM-judge: hiệu chuẩn trên bộ 224 cũ + gán độc lập 100 ca (Gemini 3.8 Flash, cắt CoT ≤ 4k token) | C | ~$2,2 |
| 03–04/10 | Bạn cùng lớp gán 30 ca (κ liên người gán) | bạn | $0 |
| 04/10 | Chốt prereg + hash; đọc full-text 5 bài gần nhất; lit-matrix + `.bib`; nháp Chương 2 | Q + C | $0 |

**Thay đổi phương pháp có lợi:** người gán **không** xem output phản thực tế C1–C5 (lúc đó chưa có). Nhãn người vì thế **độc lập** với phương pháp tự động → so sánh κ người–máy sạch hơn (không nhiễm).

#### Giai đoạn B — 05→07/10: chạy thí nghiệm + dựng ViEGA

| Ngày | Việc |
|---|---|
| 05/10 | Dựng llama-server (Kaggle 2×T4; thuê 3090 nếu có tiền); đo throughput; chạy P1 (E1 trên H, bản người làm) |
| 06/10 | P2 (E2 trên H) + I7; phân tích H1 (quy lỗi) + κ người–máy; `src/thesis/viega.py` chạy live end-to-end |
| 07/10 | ViEGA V0/V1 offline (CV, Pareto) trên H; chạy live ViEGA trên tập giữ lại; chuẩn bị báo cáo |

#### Mốc 08/10 — Báo cáo tiến độ
Nội dung:
- bài toán tổng quát + gap tài liệu;
- ledger số liệu;
- phát hiện cạn ngân sách suy luận (46,6% lỗi) + bộ dò lỗi AUROC 0,76;
- giao thức gán nhãn v2 + κ;
- E1/E2 trên H;
- ViEGA V0: pipeline + kết quả đầu tiên.

#### Giai đoạn C — 09→15/10: hoàn thiện
P3–P5 (F, fidelity, MMMU-Pro) nếu có compute · gán lại 30 ca (κ nội người gán) · E6 độ bền · viết đủ 6 chương · slide · **nộp 15/10**.

<details><summary>Lịch 8 ngày cũ (thay thế bởi lịch trên)</summary>

| Ngày | Việc |
|---|---|
| 1–8 | xem lịch sử phiên bản; đã thay thế |
</details>

---

## 9. CỔNG QUYẾT ĐỊNH

| Cổng | Điều kiện | Nếu không đạt |
|---|---|---|
| G0 (Ngày 1) | Thông lượng đủ cho P1–P3 trong 2 ngày | Giảm theo mục 7; không trả tiền |
| G1 (Ngày 3) | Fidelity: κ ≥ 0,6, chênh ≤ 5 điểm | Phân tích chính trên H; F thành exploratory |
| G2 (Ngày 2) | C0′ local so với baseline: chênh ≤ 3 điểm trên H | Báo cáo bất ổn định; dùng C0′ làm mốc |
| G3 (Ngày 2) | Rò rỉ mô tả ≤ 5% sau lọc | Siết prompt, sinh lại |
| G4 (Ngày 5) | κ người–máy ≥ 0,4 | Chỉnh quy tắc trên nửa dữ liệu, kiểm tra trên nửa còn lại (exploratory) |
| G5 | H2 không ủng hộ | Vẫn là kết quả; trọng tâm chuyển sang chẩn đoán + bài học phương pháp |

---

## 10. CÁC VẤN ĐỀ ĐÃ XÁC MINH (2026-10-01)

1. **Ledger:** mọi con số lịch sử đã truy được nguồn (`results/thesis/baseline_ledger.csv`).
   - 43,21% và 46,82% là **Qwen3-VL-8B-Instruct**.
   - 65,1% là Thinking **trước** recovery; 66,25% là **sau** recovery.
   - 91,13% là Gemini trước recovery; 91,17% (≈ 91,2%) là sau recovery.
   - 85,13% là bản rescore cũ, có 111 null parse.
   - 46,27% không còn artifact.
2. **Bảng overlap cũ (1129/64/1193/162) là của Instruct**, không phải Thinking. Bảng hiện tại (1632/56/691/169) là của Thinking.
3. **Baseline 66,25% dùng backend hỗn hợp:** 2.486 câu llama.cpp local (RTX 3090) + 62 câu recovery qua OpenRouter. Phải nêu rõ trong thesis.
4. **OpenRouter không áp trần thinking:** median 17,4k token output so với trần 12.005 ở local; 28/62 ca recovery đúng (45,2%). Prompt token tương đương nhau. *(Đã sửa nhận định sai trước đó "398 so với 2.295 token" — con số 398 chỉ là một mẫu đơn lẻ.)*
4b. **PHÁT HIỆN MỚI — cạn ngân sách suy luận:**
   - **401/860 ca lỗi (46,6%)** dùng hết đúng 12.005 token, tức là bị cắt ở trần thinking 12k.
   - Accuracy khi cạn budget là 38,1%, so với 75,8% khi không chạm.
   - Tỉ lệ cạn budget trong các ca lỗi: Physics 102/150, IQTest 71/122, Chemistry 59/96, Biology 80/153, Math 38/73, DrivingTest 38/150, Geography 13/116.
   - P2 hồi phục 7/22 ca cạn budget và 8/28 ca không chạm; 13/15 ca hồi phục kết thúc dưới 12k → P2 **không** chỉ thắng nhờ không có trần.
   - Độ dài suy luận cùng domain dự đoán được lỗi với AUROC 0,76 (CI 0,74–0,78), cao hơn 0,64 nếu chỉ dùng domain → **tín hiệu lúc test cho ViEGA**.
   - Bảng chi tiết trong `results/thesis/tables/offline/`.
5. P2 chạy qua OpenRouter; 15/15 ca hồi phục vẫn đúng với parser chặt; mẫu P2 lấy theo hạn ngạch domain.
6. Đối chứng text-only cũ vô nghĩa (model trả `{Z}`) → loại.
7. H5 = HIGH ở 223/224 ca → sửa thang ở E5.
8. *(Đã sửa)* Math_0448: mô tả **khớp với ảnh**. Câu hỏi về logarit vốn không cần hình, nhưng trang đề lại chứa một đồ thị không liên quan. Đây là phát hiện về chất lượng benchmark ("hình gây nhiễu" trong một câu được xem là đa phương thức), cần đếm có hệ thống trong audit.
9. VMMU không có OCR ground-truth cho toàn bộ benchmark; tập H không có IQTest.

---

## Nguồn

**Tài liệu:** [VMMU](https://arxiv.org/abs/2508.13680) · [MMMU](https://arxiv.org/abs/2311.16502) · [MMMU-Pro](https://arxiv.org/abs/2409.02813) ([dataset](https://huggingface.co/datasets/MMMU/MMMU_Pro)) · [MMStar](https://arxiv.org/abs/2403.20330) · [Prism](https://arxiv.org/abs/2406.14544) · [Lost in Perception](https://arxiv.org/abs/2609.18991) · [CADET](https://arxiv.org/abs/2609.38851) · [ViCrop](https://arxiv.org/abs/2502.17422) · [AutoTool](https://arxiv.org/abs/2605.19852) · [More Thought, Less Accuracy?](https://arxiv.org/abs/2509.25848) · [BEST-Route](https://arxiv.org/abs/2506.22716)

**Tài nguyên tính toán** (tra 2026-10-01; cần xác nhận trên trang chính thức trước khi dùng):
- Modal Starter $30/tháng, L4 ≈ $0,80/giờ: [beam.cloud](https://www.beam.cloud/blog/modal-pricing-explained), [computeprices](https://computeprices.com/providers/modal)
- Kaggle ~30 giờ GPU/tuần, T4×2: [aimultiple](https://aimultiple.com/free-cloud-gpu)
- Gemini free tier: [scriptbyai](https://www.scriptbyai.com/gemini-api-free-tier-limits/)
- OpenRouter giá và model `:free`: `GET /api/v1/models`

---
## NHẬT KÝ TIẾN ĐỘ 01/10 (giai đoạn A)
- Gắn visual type cho 145 ca đúng của H (Gemini 3.8 Flash, prompt v1): $0,21.
- LLM-judge (codebook v2) trên gold 168 ca + bộ v2 100 ca: ~$0,78. Kết quả hiệu chuẩn so với nhãn người v1:
  - validity κ = 0,46 (LLM bắt được 8/23 ca GT đáng ngờ);
  - nhóm lỗi thô κ = 0,15, tăng lên 0,38 nếu gộp EK vào reasoning;
  - các ca người ghi UNCERTAIN được LLM xếp phần lớn vào E8/EK.
  → Bảng: `results/thesis/tables/annotation/`.
- Biến thể tự động cho 410 ảnh H+F (Gemini 3.1 Flash-Lite): $0,42, 0 lỗi API.
  - Quy tắc rò rỉ đã siết lại (bản cũ báo động giả với ký hiệu tập hợp và với IQ có phương án là hình) → còn 0 cờ mạnh; 9 ca bị loại vì thiếu text đề.
  - Ca dùng được: H — C1/C2 202, C3 203, C4 204 (trên 210); F — C1/C2 194, C3 195, C4 197 (trên 200).
  - Còn chờ: người xem 40 mẫu.
- **Tổng chi Google: $1,41 / trần $4** (`results/thesis/spend_ledger.jsonl`).

---
## LỖI ĐÁP ÁN CHUẨN CỦA VMMU — ẢNH HƯỞNG LÊN CÁC CON SỐ (phân tích offline 01/10)
Script: `scripts/benchmark_error_sensitivity.py` → `results/thesis/tables/benchmark_audit/`

**Lỗi tập trung ở các câu mà Qwen VÀ Gemini cùng sai:**
- 22/23 ca GT đáng ngờ trong bộ gold v1 thuộc nhóm này (recall 96%).
- Trong nhóm cùng sai đã audit, 54% là GT đáng ngờ (22/41, CI 37–69%). Trong nhóm Qwen sai nhưng Gemini đúng: 0,8% (1/127).

**Ước tính ≈ 96 câu (CI 63–147) có GT đáng ngờ ≈ 3,8% benchmark.** Đây là cận dưới, vì các câu Qwen trả lời đúng chưa được audit GT.

| Chỉ số | Báo cáo | Loại câu GT đáng ngờ | Nếu chấm lại theo đáp án đúng |
|---|---|---|---|
| Qwen3-VL-8B-Thinking | 66,25% | **68,9%** (CI 67,9–70,3%) | 69,5% |
| Gemini 3.8 Flash | 91,17% | **94,7%** | — |

Hệ quả:
- **~11% trong 860 "ca lỗi" có thể không phải lỗi của model.**
- Mọi kết luận về ca lỗi (H1, H2) phải chạy trên **bộ đã kiểm chứng GT**, kèm phân tích độ nhạy trên bộ gốc.

**Việc mới — kiểm chứng GT (ưu tiên cao, $0, ~3–4 giờ):**
- Bảng `results/thesis/tables/benchmark_audit/audit_queue.csv` gồm **128 câu cùng sai chưa được audit**. Trong đó 68 câu Qwen và Gemini chọn cùng một đáp án sai, nên làm trước.
- Mỗi câu điền `gt_verdict` (CORRECT / WRONG / AMBIGUOUS) và đáp án đúng nếu GT sai.
- Cộng với 41 câu đã audit → **phủ toàn bộ 169 câu cùng sai**, tức tầng chứa ~96% lỗi GT.
- Sản phẩm phụ: **"VMMU-verified"** + danh sách errata, có thể gửi tác giả VMMU — một đóng góp cụ thể cho cộng đồng.
- Trùng với bộ gán nhãn v2: 15 câu (đánh giá validity một lần, dùng cho cả hai).

**Hạn chế phải nêu trong thesis:** audit v1 do một người gán; các câu Qwen làm đúng chưa được audit (lỗi GT ở đó thường bị che vì model khớp với đáp án sai). Kiểm tra bổ sung nếu có thời gian: audit ngẫu nhiên 50 câu Qwen làm đúng.

### Cập nhật 01/10 — Claude kiểm tra GT toàn bộ tầng "cùng sai"
- Claude kiểm tra 128 câu chưa audit (`results/thesis/tables/benchmark_audit/gt_audit_both_wrong_claude.csv`):
  - GT_WRONG 51 (34 HIGH, 17 MEDIUM) · ITEM_INVALID 12 · AMBIGUOUS 9 · GT_CORRECT 27 · UNSURE 29 (chủ yếu IQTest 15, DrivingTest 5).
- Gộp với 41 câu đã audit ở v1: **≥ 94/169 câu cùng sai (55,6%) có GT/đề đáng ngờ** → khoảng **3,9% benchmark**.
  - Qwen-Thinking: 66,25% → **68,9%** nếu loại các câu này (68,5% nếu chấm lại theo đáp án đúng).
  - Gemini 3.8 Flash: 91,17% → **94,9%** (93,1% nếu chấm lại).
- **Phát hiện chất lượng benchmark khác:**
  - câu trùng lặp mang đáp án khác nhau (Biology: cặp 69/83; lưới thức ăn 13/74 có key mâu thuẫn);
  - đáp án lộ ngay trong ảnh (câu 78 có ghi "(ý I.)");
  - hai phương án giống hệt nhau (Math câu 51);
  - đề bị cắt mất phương án (câu ghép 125);
  - hình thiếu nhãn (câu 128).
- **Giới hạn bắt buộc phải nêu:**
  - đây là kiểm tra của một LLM, một lượt, và **không mù** với đáp án của các model;
  - 29 câu UNSURE được tính là hợp lệ (cận dưới).
- **Việc của người (~1 giờ):** xác nhận 34 câu GT_WRONG mức HIGH trong `human_verify_high_confidence.csv` (mỗi câu có sẵn lời giải để đối chiếu). Đây là điều kiện để báo cáo con số trên.

### PHÁT HIỆN 01/10 — Baseline không lưu chuỗi suy luận
- **2.162/2.548 dự đoán baseline (85%) chỉ lưu đáp án cuối** (vd `{C}`): runner cũ bỏ mất trường `reasoning_content` của llama.cpp. Riêng lần chạy thử 20 câu (`w3_qwen3vl_thinking`) thì có lưu.
- Bộ v2 có **81/100 ca không có chuỗi suy luận**.
- Hệ quả:
  - (1) giải thích phần lớn 73% UNCERTAIN của bộ gán nhãn v1 (người gán không có CoT để đọc);
  - (2) nhãn LLM-judge trên những ca này được gán khi không có chuỗi suy luận → chỉ dùng làm tham khảo;
  - (3) không thể "deep-dive CoT" trên baseline cũ.
- **Cách xử lý:** runner mới (`src/thesis/runner.py`) lưu `reasoning_content`. Lần chạy lại C0′ ngày 05/10 cung cấp chuỗi suy luận cho mọi ca.
  - Nhãn lỗi chính gán trên chuỗi C0′ của các ca vẫn sai ở C0′.
  - Các ca C0′ làm đúng được xếp UNSTABLE, không gán E1–E8.
- **Gán nhãn trước 05/10:** chỉ làm phần không cần chuỗi suy luận — kiểm tra hợp lệ của câu/GT, dữ kiện cần thiết, lời giải tham chiếu, can thiệp tối thiểu dự kiến. Nhãn lỗi chính chỉ gán cho 19 ca có chuỗi suy luận.

### Kết quả đầu tiên 02/10 — C0′ trên tập H (Kaggle, f16 × 2)
- Xong 210/210 câu trong 6,1 giờ (**47 token/s**, ~105 s/câu); chuỗi suy luận được lưu cho 210/210 câu; thinking budget 12k có hiệu lực (44 câu dừng đúng ở 12.005 token).
- **Độ ổn định khi chạy lại:** accuracy 69,0% (baseline) → 63,3% (C0′).
  - 32/210 câu (15%) đổi đúng/sai: 10 sai→đúng, 22 đúng→sai; McNemar p = 0,050.
  - Cổng G2 (≤ 3 điểm) **không đạt** → theo prereg: báo cáo độ bất ổn định và dùng C0′ làm mốc ghép cặp.
- **Hệ quả cho thesis:**
  - (1) mỗi lần chạy lại ở temp 0, trên phần cứng/batching khác, có thể "hồi phục" khoảng **15% ca lỗi** (10/65) — tức là mức nền để so với mọi can thiệp (P2 30% trong pilot phải được so với con số này);
  - (2) tập "lỗi ổn định" của H = 55 ca (sai ở cả C0 lẫn C0′).

### Thuật ngữ (đính chính 02/10)
- **Cạn thinking budget 12k** (cờ BUDGET_EXHAUSTED):
  - phần suy luận dùng hết 12.000 token, llama.cpp ép dừng suy nghĩ, model đưa đáp án ngay (thường chỉ `{X}`, tổng 12.005 token);
  - `finish_reason = stop` — **không phải truncation**;
  - kiểm chứng trên C0′: 44/210 câu, chuỗi suy luận đều bị ngắt giữa câu.
- **Truncation:** chạm trần output 16.384 (`finish = length`), rất hiếm (1/210 ở C0′; baseline có 62 ca null đã xử lý ở bước recovery).

### Kaggle phiên 2 (02→03/10, f16 × 2): C1, C3 xong; C2 197/210
- Trên 197 câu có đủ điều kiện: C0′ 65,0% · C1 67,5% · C2 70,6% · **C3 72,1%** (C0′→C3: +7,1 điểm, McNemar p = 0,044).
- Phiên tự dừng đúng 11,3 giờ. Kaggle cần thêm khoảng 2,5 giờ để lưu Output vì model, bản build llama.cpp và bundle (6.188 file) nằm trong `/kaggle/working` → đã chuyển sang `/tmp`. Từ nay chỉ kết quả và log được lưu.
- Lấy kết quả: `python scripts/fetch_kaggle_output.py <owner>/<kernel>` (tự lật trang, chỉ tải kết quả, tự gộp).

---
## Cập nhật 06/10 — tập test giữ riêng T, tập khái quát M, chạy trên Vast.ai
- **T** (`results/thesis/sets/T.csv`, 200 câu): lấy ngẫu nhiên trong từng môn, phân bổ theo tỉ lệ môn, từ VMMU trừ H và trừ 34 câu GT sai đã được người xác nhận; seed 3407. Baseline đúng 67,5% (cả tập nguồn 66,9%), nên T đại diện cho phân bố đúng/sai tự nhiên. 18 câu trùng F; F không dùng để viết luật. **Luật ViEGA viết trên H, đóng băng (hash) trước khi xem bất kỳ kết quả nào của T.**
- **M** (`scripts/build_mmmu_pro_set.py`, 150 câu MMMU-Pro `vision`, 30 môn, seed 3407): đề nằm trong ảnh giống VMMU. Dùng **đúng câu lệnh trả lời của VMMU**, tức kiểm tra khả năng chuyển giao giao thức chứ không tái lập leaderboard.
- **Tham chiếu cùng lần chạy:** với T/M, câu sai và câu cạn thinking budget được xác định từ C0 của chính lần chạy đó (`--ref-run`), giống thông tin router thấy lúc test.
- **Phần cứng:** Vast.ai 2× RTX 3090 (cùng loại GPU với baseline), llama.cpp b11053 build từ source, f16 KV, 2 slot/GPU, ctx 31.744/slot, `-n 28672` (một cấu hình cho mọi job, kể cả I7). Script: `scripts/cloud/`.
- **Thứ tự hàng đợi:** G1 (I5 trên câu đúng còn lại của H; I7 trên 55 câu H cạn budget ở C0′) → G3 (T: C0, I5, I7) → G4 (M: C0, I5, I7) → G2 (C0 chạy lại trên H bằng 3090: đo nhiễu do đổi phần cứng hay vốn có) → I2 còn lại.
