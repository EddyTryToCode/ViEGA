# ViEGA — Thiết kế hệ thống (V0/V1)

**ViEGA** = *Vietnamese Evidence-Grounded Agent*, hiểu ở đây là **bộ điều khiển can thiệp theo chẩn đoán**: quyết định *có* can thiệp hay không và *can thiệp nào* cho từng câu hỏi, dưới ràng buộc chi phí.

Khác các agent đa phương thức trong tài liệu (think-act-observe, RL tool-use), ViEGA **không** thêm năng lực mới. Nó học **khi nào** và **chọn gì** trong một thư viện can thiệp **đã được kiểm chứng riêng lẻ** (E2). Mọi hành động đều phải có bằng chứng thực nghiệm rằng nó giúp được một họ lỗi cụ thể.

---

## 1. Vòng điều khiển

```
             ┌──────────────────────────────────────────────┐
 input  ───► │ A0. Base answer (Qwen3-VL-8B-Thinking, C0)   │  luôn trả phí
 (page img)  └───────────────┬──────────────────────────────┘
                             │ tín hiệu lúc test s(x): domain, visual type,
                             │ độ dài reasoning, cạn budget, định dạng đáp án
                             ▼
             ┌──────────────────────────────────────────────┐
             │ R. Router π(s) → {KEEP, I1..I5, I7, ESCALATE} │  V0: quy tắc · V1: cây quyết định
             └───────┬───────────────┬──────────────────────┘
                KEEP │               │ intervene(a)
                     ▼               ▼
                  answer     ┌─────────────────────────────┐
                             │ A1. Intervention a          │  tool step rẻ (Instruct) + answer step
                             └──────────────┬──────────────┘
                                            ▼
                             ┌─────────────────────────────┐
                             │ V. Verify (tuỳ chọn, V1+):  │  đồng thuận A0/A1? nếu lệch và
                             │    agree → STOP             │  ngân sách còn → escalate một bậc
                             │    disagree → next / STOP   │
                             └─────────────────────────────┘
```

**Ngân sách:** tối đa 1 can thiệp ở V0; tối đa 2 bậc ở V1 (can thiệp → escalate). Chi phí đo bằng token output (tự host) và quy đổi USD theo giá OpenRouter để so sánh với tài liệu.

## 2. Không gian hành động (chỉ gồm can thiệp đã có trong E2)

| Hành động | Mô tả | Họ mục tiêu | Chi phí tương đối |
|---|---|---|---|
| KEEP | Giữ đáp án A0 | — | 0 |
| I1 | Yêu cầu tự kiểm tra và chốt đáp án | đối chứng | 1× |
| I2 | P2 structured reasoning | REASONING | 1× |
| I3 | Tự-OCR (Instruct) → trả lời với text + ảnh | INTEGRATION | 1× + tool rẻ |
| I4 | Tự-zoom (Instruct bbox) → trả lời với ảnh + crop | VISUAL_EVIDENCE | 1× + tool rẻ |
| I5 | Tự-mô tả → model text mạnh | REASONING_CAPACITY | tool rẻ + text model |
| I7 | Nới trần thinking 24k | BUDGET_EXHAUSTED | ~2× |
| ESCALATE | Model mạnh (Gemini 3.8 Flash; dự đoán đã có) | mọi họ | tham chiếu |

## 3. Tín hiệu lúc test (không dùng GT, không dùng biến thể oracle)

| Tín hiệu | Nguồn | Bằng chứng hiện có |
|---|---|---|
| Độ dài reasoning (log token output) | A0 | Dự đoán lỗi AUROC 0,76 [0,74–0,78] cùng domain, so với 0,64 chỉ dùng domain (`results/thesis/tables/offline/05_failure_detector_cv.csv`) |
| Cạn thinking budget (≥ 12.000) | A0 | Accuracy 38,1% khi cạn budget so với 75,8% khi không; 401/860 lỗi cạn budget |
| Domain | metadata câu hỏi | Tỉ lệ lỗi 16% (Math) – 51% (IQTest) |
| Visual type | tagger rẻ (Instruct/Gemini free) | Cần gắn nhãn thêm cho ca đúng |
| Đáp án A0 có parse được / đúng định dạng | A0 | — |

## 4. Chính sách

**V0 — quy tắc viết tay.** Viết sau khi xem E1/E2 trên fold huấn luyện; đóng băng trước khi đánh giá fold kiểm tra. Ví dụ dạng (không phải quy tắc cuối):
```
if not budget_exhausted and log_len < τ_d[domain]:   KEEP
elif budget_exhausted and domain in D_compute:       I7
elif visual_type in {chart, table}:                  I3     # nếu E2 cho thấy INTEGRATION chiếm ưu thế
elif visual_type in {diagram, multi_region}:         I4
else:                                                I2
```

**V1 — học được, diễn giải được.**
- Mỗi hành động *a* có một cây quyết định nông (độ sâu ≤ 3) ước lượng P(đúng | s, a).
- Chọn `argmax_a P(đúng | s, a) − λ·cost_a`. Quét λ để có đường Pareto (`src/thesis/routing.py`).
- Đánh giá out-of-fold (5-fold theo item).

**Oracle** (cận trên) và **đồng loạt** (luôn I_k / luôn ESCALATE) là mốc so sánh.

## 5. Ghi log (để tái lập)

Mỗi quyết định ghi: `sample_id`, tín hiệu s(x), hành động, xác suất/điểm của từng hành động, chi phí, đáp án, đúng/sai, phiên bản router + fold. Mọi lượt gọi model ghi ở `results/thesis/runs/**/predictions.jsonl` (provider, token, `prompt_version`, `code_hash`).

## 6. Đánh giá

| Chỉ số | Định nghĩa |
|---|---|
| Accuracy (có trọng số về toàn benchmark) | Đúng sau quyết định của router |
| Recovery / Harm | Lỗi baseline được sửa / ca đúng bị làm sai |
| Escalation rate | Tỉ lệ câu không KEEP |
| Extra cost | Token output thêm (và USD quy đổi) mỗi câu |
| Selective computation | Tỉ lệ ca *đúng* baseline được giữ nguyên (KEEP) |
| Pareto AUC | Diện tích dưới đường accuracy–chi phí |

## 7. Giới hạn đã biết

- Router học trên 410 câu (H + F). F chỉ gồm ca lỗi, nên ước lượng tác hại dựa vào 145 ca đúng của H → cần trọng số khi suy ra toàn benchmark.
- ESCALATE dùng dự đoán Gemini đã có. Chi phí của nó là tham chiếu, không phải chi phí tự host.
- V2 (vòng agent nhiều bước, verify chéo, RL) là Future Work. Chỉ hợp lý khi V1 cho thấy lợi ích chọn lọc.
