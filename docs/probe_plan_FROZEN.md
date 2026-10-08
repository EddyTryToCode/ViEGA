# Đêm 09/10/2026 — so sánh các kỹ thuật tự đánh giá độ tin cậy trên MMMU-Pro (ĐĂNG KÝ TRƯỚC)

Đóng băng bằng commit chứa file này cùng `scripts/analyze_probe.py`, `scripts/extract_states.py`,
`scripts/logprob_signal.py`, `scripts/build_probe_jobs.py` và `scripts/cloud/{pod_queue_probe1,pod_probe2,probe_night}.sh`,
**trước khi** chạy bất kỳ phần nào. Kết quả được chấm **một lần** bằng `python scripts/analyze_probe.py`
→ `results/thesis/tables/viega/probe_night.md`. Mọi thay đổi sau commit sẽ ghi thành phụ lục có ngày.

## 1. Dữ liệu và nguyên tắc

- MMMU-Pro (cấu hình vision) có đúng **1.730 câu**; đã kiểm tra trên HF (3 cấu hình, mỗi cấu hình 1.730 dòng) và đã chạy đủ (run E4/thinking/C0).
- **Kết luận chính chỉ dựa trên 1.330 câu MMMU-Pro giữ lại** (`logprob_pilot/mmmu_heldout_ids.txt`). Nhãn = câu trả lời của Qwen sai.
- Học/chọn tham số: MMMU-Pro pilot (400) + VMMU H (210) + X (550). VMMU T (200) là kiểm tra phụ tiếng Việt.
  VMMU có lỗi đáp án (trong 100 câu sai đã gán nhãn: 6 sai chắc chắn, 9 đáng ngờ/tranh cãi; ước lượng thô toàn bộ ≲ 2–6 %).
- Nhãn của 1.330 câu chưa được dùng để học hay chọn tham số. (Kết quả `p_after` trên các câu này đã công bố ngày 08/10; nó là đối chứng, không phải thứ được tinh chỉnh.)

## 2. Kỹ thuật đem so (Bảng 1 của `analyze_probe.py`, cùng 1.330 câu, AUROC + CI bootstrap 2.000 lần)

| Họ | Kỹ thuật | Nguồn |
|---|---|---|
| Hộp đen | Độ dài suy nghĩ; P(True); model tự chấm tin cậy 0–100 (greedy, không suy nghĩ) | Kadavath et al. 2022; Tian et al., EMNLP 2023 (2305.14975) |
| Xác suất | `p_after` (ĐÃ ĐÓNG BĂNG), `p_direct`, entropy đáp án khi không suy nghĩ | Kadavath et al. 2022 |
| Thị giác | Điểm thông tin ảnh IS = H(ảnh trắng) − H(ảnh thật); tổ hợp H − α·IS với α chọn trên pilot. Bản rút gọn, không có core-region masking | VAUQ, Park et al., ACL Findings 2026 (2602.21054) |
| Chuỗi suy nghĩ | DeepConf: trung bình, đuôi (2.048 token cuối), 10 % nhóm thấp nhất, nhóm thấp nhất (cửa sổ 2.048, top-k = 20); NLL và entropy token trung bình | Fu et al. 2025 (2508.15260); Malinin & Gales 2021 |
| Nội tại | Probe logistic L2 tại `pre`/`r25`/`r50`/`r75`/`end`, 8 lớp (6…36); lớp và C ∈ {1e-4…1} chọn bằng 5-fold CV trên tập học | Azaria & Mitchell 2023; Lugoloobi et al., COLM 2026 (2602.09924); Di Cicco 2026 (2606.14530) |
| Nội tại, không nhãn | Probe tại `end` học nhãn giả "`p_after` < trung vị" trên pilot, không dùng đáp án đúng | SEP, Kossen et al. 2024 (2406.15927) |

## 3. Giả thuyết (Holm trên H1, H2; p bootstrap một phía)

| | Giả thuyết | Đạt nếu |
|---|---|---|
| **H1** | Probe `end` (tập học chính) phân biệt câu sai tốt hơn `p_after` đã đóng băng | hiệu AUROC > 0 có ý nghĩa sau Holm |
| **H2** | Biết trước khi sinh: probe `pre` | AUROC ≥ 0,62 **và** hơn cả `p_direct` lẫn baseline bề mặt (log độ dài prompt + môn, học trên pilot), cả hai có ý nghĩa sau Holm (lấy p lớn hơn) |

**Mô tả, không có tiêu chí đạt/trượt:**
- toàn bộ Bảng 1;
- đường cong biết sớm `pre` → `end`;
- probe theo 3 cách học (chính / chỉ VMMU / chỉ pilot), cùng AUROC trên VMMU T;
- probe không nhãn;
- định tuyến sang Gemini Flash ở mức gửi 10/20/30/40 %;
- L1;
- rủi ro tại `pre` theo họ lỗi trên F.

Đã **hoãn** (vì chi phí): tự nhất quán 5 lời giải (H3/H4 của bản nháp v2).

## 4. L1 — ngôn ngữ lời dặn

VMMU §5.3 dịch **nội dung** đề sang tiếng Anh (210 câu, thiết lập tách chữ, 5 model đóng; trung bình −2,47 điểm). Họ không đổi lời dặn và không thử model mở 8B.
L1 chạy lại Qwen với lời dặn **tiếng Anh nguyên văn của VMMU** (`en_prompt` trong `full_vqa.json`, đã đối chiếu cả 2.548 câu) trên:
- LM: 400 câu ngẫu nhiên (thứ tự md5) trong 1.330 câu giữ lại;
- VMMU H: 210 câu.

Prefill khi đo `p_after` là `Answer: {`. Báo cáo:
- độ chính xác VN vs EN (McNemar chính xác, ghép cặp);
- AUROC của `p_after` và độ dài suy nghĩ dưới mỗi lời dặn.

Đây là phân tích mô tả.

## 5. Hạ tầng (chạy không người trông, `scripts/cloud/probe_night.sh`)

| Máy | Việc | Dừng cứng |
|---|---|---|
| P1 pod cũ 2×3090 ($0,44/h), llama.cpp b11053 Q4_K_M | thử 5 câu → tín hiệu hộp đen cho 1.730 câu (`bb_mmmu.json`) → L1 (E7/thinking/EN) → `p_after` cho L1 | 7,5 h (≤ $3,3) |
| P2 thuê mới 1×A100 40 GB (~$0,53/h), HF bf16, transformers 5.16.1 | tải model → thử 20 câu → trích xuất 2.890 job (MMMU-Pro 1.730 → H → X → T → F) | 5 h (≤ $2,7) |
| Máy local | Gemini Flash cho 518 câu MR, trần = sổ chi + $3,5 | — |

Cổng thử của P2: chữ cái top-1 tại `end` khớp đáp án ≥ 85 %; số token prompt khớp llama.cpp (±8) ≥ 90 %;
trung vị |p_after bf16 − Q4| < 0,30 (lỏng vì bản Q4 chỉ dùng 8.000 ký tự cuối). Không qua cổng thì dừng.
Đã kiểm tra trên CPU (model tí hon cùng kiến trúc): hook khớp `output_hidden_states` (sai số ≤ 1,2e-4 do lưu fp16);
logprob token khớp tham chiếu; số token prompt khớp llama.cpp tuyệt đối trên 3/3 câu thử.

## 6. Hạn chế ghi sẵn

- Câu trả lời sinh bởi Q4_K_M (llama.cpp); trạng thái ẩn và độ tự tin token đọc lại bằng bf16 (HF).
- VAUQ dùng bản rút gọn.
- `p_after` được đóng băng trên 8.000 ký tự cuối của chuỗi suy nghĩ; probe đọc toàn bộ chuỗi.
- L1 chỉ đổi lời dặn; ngôn ngữ nội dung trùng với việc đổi bộ đề.

## Phụ lục 08/10 (trước khi chạy; chỉ đổi hạ tầng, không đổi phân tích)

- Không khởi động lại được pod cũ 54418643 (Vast: "Required resources are currently unavailable", GPU đã bị thuê khi pod dừng).
  P1 thay bằng pod 2×3090 mới (offer 43543256, độ tin cậy 0,9991, $0,70/h), dựng lại bằng `pod_setup.sh` (llama.cpp b11053,
  cùng file Q4_K_M + mmproj F16) → cùng `THESIS_SERVER_TAG`. Dừng cứng P1 giảm còn 7 h cho vừa credit.
- P2: A100 SXM4 40 GB (offer 31632916, độ tin cậy 0,9992, $0,67/h).

## Phụ lục 2 — 08/10 ~23:05 (trước khi có bất kỳ số liệu kết quả nào)

- Máy A100 đầu tiên bị hủy oan (đang tải image PyTorch quá 10 phút); thay bằng instance 54873322 (offer 35931772, A100 SXM4 40 GB, $0,54/h).
- Danh sách id (`logprob_pilot/`) không được đẩy lên P1 (rsync thiếu thư mục cha) → bước thử hộp đen nhận 0 câu và bị bỏ qua;
  hàng đợi P1 đã chạy L1 trước. Phần hộp đen chạy sau L1 (`pod_queue_probe1b.sh`). Thứ tự đổi, nội dung không đổi.
- **Sửa P(True) và tự chấm 0–100:** bản Thinking của Qwen bỏ qua `enable_thinking=false` và bắt đầu suy nghĩ, nên chưa trả lời Yes/No hay con số
  → thêm prefill khối suy nghĩ rỗng `<think>\n\n</think>\n\n`. Đã kiểm tra trên 4 câu: P(True) và con số tự chấm đọc được.
  **Hệ quả:** P(True) trên T trong `viega_signal_final_FROZEN.md` (AUROC 0,556, lý do loại P(True)) đo bằng bản lỗi (166/200 giá trị = 0);
  kết luận đó không còn hiệu lực. `p_after`/`p_direct` dùng prefill câu trả lời nên không bị ảnh hưởng.

## Phụ lục 3 — 08/10 23:14 (cổng thử của P2; chưa có kết quả phân tích nào)

- Script chấm cổng thử lỗi lần đầu (thiếu sklearn). Chấm lại bằng tay trên 20 câu thử thì **trượt cổng theo đúng tiêu chí đã ghi**:
  chữ cái top-1 khớp 10/20; độ dài prompt khớp 12/20.
- Nguyên nhân là **cổng đặt sai, không phải trích xuất sai**:
  - 10 câu "dài nhất" đều là câu hết ngân sách suy nghĩ (16.384 token) với đáp án parse ra không phải chữ cái ('Angle', '0.42', …).
    Trên mọi câu có đáp án chữ cái, top-1 khớp **10/10** (xác suất ≈ 1,0).
  - Độ dài prompt chỉ lệch ở ảnh rất lớn: 50–77 token trên ~4.000 token ảnh (≤ 2 %), do làm tròn khi thu nhỏ ảnh.
    Vị trí đọc tính trên chính chuỗi token HF nên vẫn nhất quán.
  - Trung vị |p_after bf16 − Q4| = 0,000 (n = 15).
- Quyết định: **chạy tiếp**. Đây là lệch so với cổng đã đăng ký và được báo cáo nguyên văn.
  - Hạn chế bổ sung: ở câu hết ngân sách, chuỗi suy nghĩ lưu lại dừng ở ~12.000 token (giới hạn ngân sách suy nghĩ của server).
  - Tốc độ đo được: ~4.200–5.200 token/giây trên A100.
