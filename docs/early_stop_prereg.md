# Biết khi nào nên ngừng nghĩ: dừng sớm và chuyển tầng bằng tín hiệu giữa lời giải — ĐĂNG KÝ TRƯỚC (22/10/2026)

Viết trước khi trích bất kỳ trạng thái giữa lời giải nào (`scripts/extract_checkpoints.py`). Chấm **một lần** bằng
`scripts/analyze_early_stop.py` → `results/thesis/tables/viega/early_stop.md`. Sửa đổi sau ngày này ghi thành phụ lục có ngày.

## Động cơ (đã thấy, thăm dò, 22/10)
- Khoảng 25% câu dùng hết 12.000 token suy nghĩ ("lặp vòng"); chúng chiếm 63–69% tổng token suy nghĩ và chỉ đúng 31–38%
  (VMMU trọn 2.548 câu; MMMU-Pro 1.730 câu). Gemini đúng 78–86% trên các câu này.
- Bỏ hẳn bước suy nghĩ (trả lời thẳng) giảm độ chính xác trên tập Kiểm tra từ 68,0% xuống 46,5%: hướng "bỏ suy nghĩ" bị loại.
- **Minh bạch**: bộ dò trước khi nghĩ, kiểm định chéo trên toàn bộ dữ liệu, dự đoán lặp vòng với AUROC 0,869 (VMMU) và 0,827
  (MMMU-Pro); mô phỏng "dừng sớm theo bộ dò trước khi nghĩ" ở 25% lượt gọi Gemini dùng ~48% token so với ~95% của
  "nghĩ hết thì chuyển", đổi lại 1,4–3 điểm độ chính xác. Các con số này dùng nhãn của mọi câu nên **chỉ là thăm dò**;
  kiểm định dưới đây dựa trên trạng thái giữa lời giải, chưa ai nhìn, với cấu hình chốt trước.

## Dữ liệu
Lời giải đã lưu của Qwen3-VL-8B-Thinking (llama.cpp, ngân sách 12.000 token), đọc lại bằng HF fp16 trên 2×T4.
- **Học**: MMMU-Pro pilot (400 câu, lần chạy E4) + VMMU Phát triển (210, E1) + Cạn ngân sách (550, E5) + Câu sai không trùng (91, E1F).
- **Kiểm tra (giữ riêng)**: MMMU-Pro 1.330 câu giữ riêng (E4) — **chính**; VMMU Kiểm tra 200 câu (E3) — phụ.
- Mốc: c ∈ {0, 256, 512, 1.024, 2.048} token suy nghĩ (tuyệt đối, không tương đối). Câu kết thúc trước mốc c coi như đã xong.
- Nhãn: *sai* (đáp án cuối sai); *lặp vòng* (completion_tokens ≥ 11.900); *đúng nếu dừng ở c* (chữ cái có xác suất cao nhất
  khi ép trả lời tại c, trong các phương án hợp lệ, trùng đáp án chuẩn).
- Nếu phiên Kaggle không chạy hết, phân tích dùng các câu đã có (thứ tự chạy được xáo trộn cố định, seed 0) và báo số câu.
- Câu nhiều đáp án (đáp án chuẩn dài hơn một ký tự) bị loại khỏi S3; chữ cái hợp lệ là A–J, hoặc 1–9 nếu đáp án chuẩn là số.

## Tín hiệu so sánh tại mốc c (chỉ dùng thông tin có trước mốc c)
- **Bộ dò tại c**: hồi quy logistic chuẩn hóa, C = 0,001, lớp chọn bằng kiểm định chéo 5 phần trên tập học (AUROC).
- **Hộp đen tại c** (hồi quy logistic trên): đã kết thúc trước c hay chưa; entropy token trung bình và độ tin cậy cửa sổ thấp
  nhất (DeepConf) trên c token đầu; số lần "Wait/Hmm/Alternatively/Let me" trên c token đầu; độ tự tin khi ép trả lời tại c
  (xác suất lớn nhất); môn + log độ dài đề.
- Đối chứng thô: "nghĩ hết thì chuyển" (độ dài), ngẫu nhiên, lý tưởng.

## Giả thuyết (Holm cho 3 giả thuyết, bootstrap 2.000 lần trên câu, tập kiểm tra chính MMMU-Pro 1.330)
- **S1 (dự đoán lặp vòng)**: tại c = 1.024, AUROC dự đoán *lặp vòng* của bộ dò > của tín hiệu hộp đen tại cùng mốc
  (chỉ xét các câu còn chạy ở 1.024). Một phía.
- **S2 (dừng sớm và chuyển)**: với ngân sách 25% lượt gọi Gemini, dừng ở 1.024 token những câu còn chạy có rủi ro *sai*
  cao nhất theo bộ dò (đến khi hết ngân sách) cho độ chính xác cao hơn cũng chính sách đó nhưng xếp hạng bằng tín hiệu
  hộp đen (cùng mốc, cùng số lượt gọi, nên cùng lượng token). Một phía.
- **S3 (lặp vòng nhưng đã biết đáp án)**: trên các câu *lặp vòng*, độ chính xác khi ép trả lời tại 2.048 token **không kém hơn**
  đáp án cuối quá 5 điểm (cận dưới KTC 95% của hiệu > −0,05).

## Báo cáo thêm (không phải giả thuyết)
Đường Pareto độ chính xác – token suy nghĩ – lượt gọi Gemini cho bộ điều khiển ba hành động (nghĩ tiếp / dừng và trả lời /
dừng và chuyển); AUROC theo mốc; kết quả trên VMMU Kiểm tra; ECE.

## Cổng an toàn trước khi chạy hết
`--selftest 6`: so trạng thái và xác suất đáp án tính dần bằng bộ nhớ đệm với một lượt tính đầy đủ cho từng mốc.
Đạt nếu cosine nhỏ nhất ≥ 0,995 và chênh xác suất lớn nhất ≤ 0,03. Không đạt → dừng.

## Ghi chú minh bạch (22/10, trước khi trích trạng thái giữa lời giải)
- Cách đọc dần bằng bộ nhớ đệm được kiểm trên một Qwen3-VL tí hon trọng số ngẫu nhiên, với 3 câu VMMU thật: trạng thái và xác suất
  ép trả lời khớp hoàn toàn với lượt tính đầy đủ (cosine 1,0; chênh xác suất ~1e-12) ở mọi mốc.
- Khi chạy thử `analyze_early_stop.py` trên trạng thái **ngẫu nhiên** (đã xóa), tín hiệu hộp đen dùng đặc trưng thật (môn, độ dài đề,
  entropy token đã lưu) đạt AUROC dự đoán lặp vòng ≈ 0,86 trên 160 câu MMMU-Pro giữ riêng và ≈ 0,67 trên 80 câu VMMU. Đối chứng
  này mạnh; giả thuyết S1–S3 và quy tắc kết luận **không thay đổi** sau khi thấy con số này.
