# Analysis Plan (Pre-registration) — ViEGA thesis

**Trạng thái:** BẢN NHÁP — chờ người nghiên cứu duyệt. Khi duyệt xong: ghi ngày, tính `sha256sum docs/analysis_plan_prereg.md` và chép hash vào `RESEARCH_DIARY.md` **trước khi** chạy bất kỳ lượt E1/E2 thật nào. Sau thời điểm đó, mọi thay đổi ghi vào mục "Deviations" kèm lý do.

**Code tham chiếu:** `src/thesis/` (attribution.py, stats.py, routing.py) · **Ledger:** `results/thesis/baseline_ledger.csv`

---

## 1. Câu hỏi & giả thuyết

| ID | Giả thuyết | Biến kết cục | Kiểm định chính | Ngưỡng |
|---|---|---|---|---|
| H1 | Lỗi không đồng nhất: không họ nào chiếm > 70% số ca lỗi ổn định (không UNSTABLE, không INCOMPLETE); phân bố họ phụ thuộc visual type | Họ lỗi theo mục 4 | CI bootstrap 95% cho tỉ lệ từng họ; χ² họ × visual type, Cramér's V | Ủng hộ H1 nếu cận trên CI của họ lớn nhất < 0,70 **và** p(χ²) < 0,05 |
| H2 | Trên cùng ca lỗi, can thiệp khớp họ hồi phục nhiều hơn can thiệp không khớp | `recovered` (đúng sau can thiệp) | Tương phản Δ = P(recovered \| matched) − P(recovered \| mismatched), bootstrap theo item (10.000); GLMM logit `recovered ~ intervention * family + (1\|item)` | Ủng hộ nếu cận dưới CI của Δ > 0 |
| H2b | P2 (I2) > retry (I0) và P2 > chỉ-chốt-đáp-án (I1) trên ca lỗi | `recovered` | McNemar chính xác ghép cặp; Holm cho 2 phép so sánh | p_Holm < 0,05 |
| H3 | ViEGA-V1 (tín hiệu lúc test) đạt accuracy ≥ chính sách đồng loạt tốt nhất với chi phí thêm thấp hơn | accuracy, chi phí thêm (token output) | 5-fold CV theo item; so sánh điểm trên Pareto ở mức chi phí bằng chính sách đồng loạt tốt nhất; bootstrap | Ủng hộ nếu chênh accuracy ≥ 0 với CI không chứa giá trị âm lớn hơn 1 điểm **và** chi phí thấp hơn |
| H4 | Thứ tự các họ lỗi (theo tỉ lệ) lặp lại trên ≥ 2/3 model và trên MMMU-Pro (cấp INTEGRATION) | Họ lỗi | Spearman ρ giữa thứ tự họ; interaction model × family trong mô hình logit đa thức | ρ ≥ 0,6 ở ≥ 2/3 so sánh |

## 2. Quần thể & mẫu

- **Baseline xác định ca lỗi:** `results/w3_qwen3vl_baseline_thinking/predictions.jsonl` (66,25%, 860 lỗi).
- **Tập H:** 210 câu `random_subset_vqa` (biến thể do người làm) — 65 lỗi, 145 đúng.
- **Tập F:** 200 lỗi phân tầng domain × visual type từ 795 lỗi còn lại, IQTest ≥ 40, seed 3407 (`results/thesis/sets/F.csv`, có inclusion_prob).
- **Tập M:** 200 câu MMMU-Pro phân tầng theo discipline, seed 3407.
- **Loại trừ đăng ký trước:**
  - (a) ca có GT bị đánh dấu `questionable_ground_truth` trong bộ gán nhãn → phân tích chính *giữ*, phân tích độ nhạy *loại*;
  - (b) biến thể tự động bị cờ rò rỉ → loại khỏi C2/C3 của ca đó;
  - (c) lỗi kỹ thuật lặp lại sau 5 lần retry → INCOMPLETE, báo cáo số lượng.

## 3. Điều kiện & can thiệp

- **Điều kiện chẩn đoán:** C0′ (chạy lại prompt gốc), C1 (text + crop), C2 (C1 + mô tả), C3 (text + mô tả, không ảnh), C4 (chỉ text), C5 (C3 → model text mạnh; chỉ trên ca C3 sai).
- **Can thiệp lúc test:**
  - I0 (= C0′, retry); I1 (chốt đáp án); I2 (P2); I3 (tự-OCR → trả lời); I4 (tự-zoom); I5 (tự-mô tả → model text mạnh);
  - I6 (Gemini, đã có sẵn, chỉ làm tham chiếu chi phí); I7 (trần thinking 24k, chỉ trên ca cạn budget).
- **Sinh:** llama.cpp Q4_K_M, temperature 0, top_p 1, top_k 40, seed 3407, thinking 12.000 (fallback 15.000 khi bị cắt mà chưa có đáp án), max 16.384 — giống baseline.
- **Parser chính:** `extract_answer_from_text` trên phần content cuối; parser lỏng (cả reasoning) chỉ dùng cho độ bền.

## 4. Quy tắc quy lỗi (`src/thesis/attribution.py`, không đổi sau khi đăng ký)

```
C0′ đúng                    → UNSTABLE
C1 đúng                     → INTEGRATION
C1 sai, C2 ∨ C3 đúng        → VISUAL_EVIDENCE
C3 sai, C5 đúng             → REASONING_CAPACITY
C3 sai, C5 sai              → KNOWLEDGE_OR_ITEM
C3 sai, C5 chưa chạy        → REASONING_OR_KNOWLEDGE
cờ: PRIOR_SOLVABLE (C4 đúng), NONMONOTONIC_DESCRIPTION (C1 đúng, C2 sai), BUDGET_EXHAUSTED (C0 ≥ 12.000 token)
```

**Can thiệp khớp:** INTEGRATION → I3; VISUAL_EVIDENCE → I4; REASONING_CAPACITY → I5. Độ nhạy: REASONING_* → I2.
**Không khớp:** mọi can thiệp còn lại trong {I2, I3, I4, I5} áp cho cùng ca.

## 5. Kết cục & thống kê

- **Hồi phục** = đúng sau can thiệp ở ca lỗi baseline. **Gây hại** = sai sau can thiệp ở ca đúng baseline (145 ca đúng của H).
- **Thống kê:**
  - Tỉ lệ dùng Clopper–Pearson.
  - So sánh ghép cặp dùng McNemar chính xác.
  - Nhiều phép so sánh trong cùng họ giả thuyết hiệu chỉnh bằng Holm.
  - Báo cáo effect size + CI trước p-value.
- **Mô hình:**
  - GLMM (statsmodels BinomialBayesMixedGLM, variational) làm phân tích chính.
  - GEE exchangeable làm kiểm tra lại.
  - Nếu hai kết quả mâu thuẫn về dấu → báo cáo cả hai, kết luận thận trọng.
- **Suy ra toàn benchmark:** trọng số nghịch đảo inclusion_prob (F) và 1/(210/2548) phân tầng theo domain (H).
- **Fidelity (G1, trên H):** κ đúng/sai từng câu giữa bản người làm và bản tự động cho C1–C4 ≥ 0,6, và |Δacc| ≤ 5 điểm. Không đạt → F chỉ là exploratory.
- **Gán nhãn người (E5):**
  - 100 ca lỗi phân tầng theo họ × domain; gán mù.
  - κ người–máy trên 3 họ chính.
  - κ liên người gán (30 ca, annotator thứ hai).
  - κ nội người gán (30 ca, sau ≥ 3 ngày).

## 6. Phân tích phụ (exploratory, không dùng để kết luận chính)

Phân bố họ theo cờ BUDGET_EXHAUSTED · độ dài reasoning theo điều kiện · lỗi theo domain × visual type · tương quan giữa I7 và các họ.

## 7. Deviations

| Ngày | Thay đổi | Lý do | Ảnh hưởng |
|---|---|---|---|
| 07/10 (ghi lại ngày 12/10) | Hủy I3, I4; I1 không chạy; C5 không chạy | Giữ ngân sách sau khi I5 âm tính trên toàn VMMU (`scripts/cloud/pod_queue2.sh`) | H2 (can thiệp khớp họ lỗi) không kiểm định được; H2b chỉ còn I2 so với I0; quy tắc quy lỗi dùng nhánh "C5 chưa chạy" |
| 19/10 | Chạy bổ sung I1, I3, I4 trên 65 ca lỗi của H (+ I3, I4 trên 40 ca đúng làm đối chứng gây hại), Kaggle 2×T4, cùng `server_tag` với I2 | Hạn mức Kaggle được làm mới | Chạy **sau** khi đã thấy kết quả I2/I5/I7 → H2, H2b được kiểm định nhưng ghi là đã lệch thời điểm; quy tắc phân tích không đổi (`scripts/analyze_i134.py`). I3/I4 dùng chính Thinking làm mô hình công cụ; I5 đã chạy cũng dùng Thinking (không phải "model text mạnh" như mục 3) → báo cáo thêm phân tích bỏ I5. Kết quả: H2 không đạt (Δ = +0,044 [−0,100; +0,200]); H2b không đạt (p_Holm = 0,29). Số I2 cũ "+6/−4" trong báo cáo tiến độ chỉ tính 42/65 ca; đủ 65 ca là +12/−5 |

## 8. Xử lý lỗi đáp án chuẩn (bổ sung 01/10, trước khi có dữ liệu E1/E2)
- **Tập kiểm chứng GT:** toàn bộ 169 câu Qwen và Gemini cùng sai (41 đã audit ở v1 + 128 audit mới) + mọi ca được người gán v2 đánh dấu khác VALID.
- **Phân tích chính** (H1, H2, H3) chạy trên ca lỗi **đã loại** các câu có GT kết luận là WRONG hoặc AMBIGUOUS. **Phân tích độ nhạy** chạy trên bộ gốc.
- **Accuracy báo cáo song song** theo hai cách: GT gốc và GT đã kiểm chứng (loại câu WRONG/AMBIGUOUS).
- Các ca thuộc họ KNOWLEDGE_OR_ITEM được đối chiếu với kết quả audit GT.

### Deviation D1 (2026-10-02, trước khi có dữ liệu E1/E2)
- **Thay đổi:** chạy trên Kaggle 2× T4 với KV cache `q8_0` và 4 slot song song mỗi GPU. Baseline dùng RTX 3090, KV f16, 1 slot.
- **Lý do:** smoke đo được 33 token/s với 2 slot f16. Với cấu hình này, P1 cần khoảng 25–30 giờ GPU, vượt quota miễn phí (~30 giờ/tuần).
- **Ảnh hưởng:**
  - Đầu ra ở temp 0 có thể khác baseline.
  - Mọi so sánh điều kiện/can thiệp đều ghép cặp với **C0′ chạy cùng cấu hình**, nên tính hợp lệ của H1–H3 không đổi.
  - Độ lệch C0 so với C0′ được báo cáo như độ nhạy theo backend (cổng G2).
- **D1 sửa (02/10):** không dùng q8_0.
  - Lần chạy đầu trên Kaggle (qua đêm 01→02/10) đã dùng KV **f16 × 2 slot**; để mọi điều kiện của E1/E2 cùng một cấu hình, giữ **f16 × 2** cho toàn bộ.
  - Deviation còn lại chỉ là phần cứng: T4 thay cho RTX 3090, và 2 slot song song.
  - Mỗi bản ghi có `server_tag` (`kaggle-t4x2-f16-p2-b11053`); các bản ghi chạy qua đêm (trước khi có `server_tag`) cũng thuộc cấu hình này.
