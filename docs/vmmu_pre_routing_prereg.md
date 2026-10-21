# Kiểm định Dò-trước trên phần VMMU chưa dùng — ĐĂNG KÝ TRƯỚC (20/10/2026, trước khi trích xuất)

## Mục đích
Tập kiểm tra tiếng Việt hiện chỉ có 200 câu (tập Kiểm tra, sai số ±3 điểm). VMMU còn 1.497 câu chưa từng dùng
để học hay chọn bộ dò. Dò-trước chỉ cần một lượt đọc đề (không cần Qwen sinh lời giải), nhãn Qwen đúng/sai và câu
trả lời của Gemini đã có cho toàn bộ VMMU. Đây là kiểm định mới, chấm đúng một lần.

## Dữ liệu
- Câu: VMMU trừ các tập Phát triển, Cạn ngân sách, Kiểm tra, Câu sai (1.497 câu).
- **Không phải mẫu ngẫu nhiên**: tập Câu sai và Cạn ngân sách đã lấy đi nhiều câu Qwen sai, nên phần còn lại dễ hơn
  (Qwen đúng 80,0% so với 66,25% toàn VMMU). Kết quả chỉ nói về phần này; báo cáo kèm phân bố môn.
- Nhãn: Qwen sai theo lần chạy gốc (`results/w3_qwen3vl_baseline_thinking`). Gemini: `results/frontier/gemini-3.8-flash`.
- **Loại khỏi phân tích chính**: 62 câu của lần chạy gốc chạy qua OpenRouter (hệ thống khác); câu có đáp án chuẩn sai đã được
  người xác nhận, hoặc được rà là AMBIGUOUS / ITEM_INVALID. Phân tích độ nhạy giữ tất cả.

## Bộ dò (đóng băng, không học lại)
`results/thesis/viega/probe_export/do_truoc.npz` (lớp 28, vị trí `pre`, học trên MMMU-Pro pilot + Phát triển + Cạn ngân sách).
Trạng thái ẩn đọc bằng HF **fp16 trên 2×T4** (bộ dò học trên bf16) qua `scripts/extract_states.py --pre-only --device auto`.

## Cổng kiểm tra trước khi chạy hết (smoke gate)
30 câu tập Kiểm tra (đã có trạng thái bf16): trích lại bằng fp16, so điểm rủi ro của Dò-trước.
Đạt nếu tương quan Pearson ≥ 0,98 và chênh tuyệt đối trung bình ≤ 0,03. Không đạt → dừng, không chạy phần còn lại.

## Giả thuyết (chấm một lần, Holm cho 2 giả thuyết, bootstrap 2.000 lần trên câu)
- **V1**: AUROC (dự đoán Qwen sai) của Dò-trước > AUROC của đối chứng trước khi sinh (hồi quy logistic trên môn học
  + log độ dài câu lệnh tính bằng token, học trên các tập Phát triển, Cạn ngân sách, Kiểm tra, Câu sai). Bootstrap một phía, p_Holm < 0,05.
- **V2**: Chuyển sớm 20% câu rủi ro nhất sang Gemini có độ chính xác cao hơn chuyển ngẫu nhiên cùng tỉ lệ
  (kỳ vọng 0,8·acc_Qwen + 0,2·acc_Gemini). Đạt nếu cận dưới KTC 95% của chênh lệch > 0 và p_Holm < 0,05.

## Báo cáo thêm (không phải giả thuyết)
AUROC, AURC, ECE, APGR, CPT(80%), độ chính xác ở 10/20/30% và tỉ lệ token suy nghĩ của Qwen tránh được
(theo `completion_tokens` của lần chạy gốc); theo môn học.

Phân tích: `scripts/analyze_vmmu_pre.py` (viết trước khi có dữ liệu).

## Ghi chú minh bạch (20/10, trước khi trích xuất)
Khi kiểm thử `scripts/analyze_vmmu_pre.py` bằng trạng thái ngẫu nhiên (đã xóa), script đã tính đối chứng
"môn + độ dài câu lệnh" trên nhãn thật của 390 câu đầu: AUROC ≈ 0,76. Đối chứng này không dùng trạng thái ẩn nên
đã lộ trước khi chạy. Giả thuyết V1, V2 và quy tắc kết luận **không thay đổi** sau khi thấy con số này.

## Sửa đổi 1 (20/10, sau lần 1 bị cổng chặn, CHƯA có trạng thái nào của câu kiểm tra)
Lần 1 (fp16 trên T4): cổng KHÔNG ĐẠT (Pearson 0,968; chênh trung bình 0,222). Cùng vị trí token, cùng số token ảnh;
cosine giữa trạng thái fp16 và bf16 chỉ 0,96–0,98 từ lớp 6 → do độ chính xác số học. Lần 2 đổi sang `--dtype bfloat16`
(cùng định dạng với dữ liệu học của bộ dò; T4 mô phỏng bf16). Cổng, ngưỡng, giả thuyết, phân tích giữ nguyên.

## Sửa đổi 2 (20/10, sau lần 2 bị cổng chặn, vẫn CHƯA có trạng thái nào của câu kiểm tra)
Lần 2 (bf16): 23/30 câu tràn bộ nhớ trên T4 (bf16 không có nhân attention tiết kiệm bộ nhớ); 7 câu còn lại vẫn lệch như lần 1
(Pearson 0,956; chênh 0,219), cosine vẫn 0,96–0,98 ngay từ lớp 6 → **chẩn đoán ở Sửa đổi 1 (do định dạng số) là sai**.
Nguyên nhân thật là lỗi trong chế độ `--pre-only`: khi lời giải rỗng, phần đuôi "\n</think>" bị ghép vào câu lệnh nên
"<think>\n" + "\n" gộp thành một token "\n\n"; vị trí `pre` vì thế đọc một token khác với lúc học bộ dò. Đã sửa (chỉ đưa câu lệnh
vào); kiểm tra bằng tokenizer: 8/8 câu cổng có chuỗi token đến `pre` trùng hoàn toàn với bản đầy đủ (bản lỗi: 0/8).
Lần 3 quay lại fp16 (chạy được 30/30 ở lần 1). Cổng, ngưỡng, giả thuyết, phân tích giữ nguyên.
