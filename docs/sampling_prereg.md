# Lặp vòng còn không khi giải mã theo khuyến cáo (nhiệt độ 0,6)? — ĐĂNG KÝ TRƯỚC (23/10/2026)

Viết trước khi sinh lời giải mới. Chấm **một lần** bằng `scripts/analyze_sampling.py` → `results/thesis/tables/viega/sampling.md`.

## Động cơ
Mọi lời giải trước đây dùng giải mã tham lam (nhiệt độ 0). Tài liệu Qwen khuyến cáo không dùng tham lam cho mô hình Thinking
vì dễ lặp. Thăm dò trên E9 (130 câu, nhiệt độ 0,6): lặp vòng giảm từ 26,9% (tham lam) xuống ~10% mẫu; với các câu lặp khi tham lam,
lấy mẫu giảm token 12.632 → 7.475 mà độ chính xác không giảm (0,457 → 0,479). R3 (`runaway_prereg.md`) cho thấy bộ dò vẫn đoán được
lặp vòng dưới lấy mẫu (0,897 vs 0,756), nhưng chỉ có 48 mẫu lặp.

## Dữ liệu
- **Mới (chính)**: 270 câu của tập `LM` (MMMU-Pro, mẫu ngẫu nhiên trong 1.330 câu giữ riêng) chưa có trong E9. Qwen3-VL-8B-Thinking
  Q4_K_M, llama.cpp b11053, Kaggle T4×2; nhiệt độ 0,6, top_p 0,95, seed 3408 (giống E9 SC1); ngân sách 12.000 token. Run `E10/thinking/SC1`.
- Trạng thái mốc 0 = trạng thái E4 mốc 0 (cùng lời dặn, đã trích). Gemini: `E4/gemini_flash/C0`. Tham lam: `E4/thinking/C0`.
- Nếu phiên Kaggle không chạy hết, phân tích dùng các câu đã có (thứ tự gốc của `LM.csv`, theo khối 30 câu) và báo số câu.

## Kiểm định (Holm cho 2, bootstrap 2.000 lần, một phía)
- **Q1**: AUROC đoán *lặp vòng dưới lấy mẫu* của bộ dò mốc 0 (bộ dò R2: học trên 1.251 câu của `early_stop`, nhãn tham lam) > hộp đen
  mốc 0 (như R2). Ghi sẵn: nếu chỉ có ~25 câu lặp, kiểm định yếu; trượt sẽ báo là "không xác nhận được ở cỡ mẫu này".
- **Q2**: chuyển Gemini ngay trước khi nghĩ 25% câu rủi ro *sai* cao nhất: token suy nghĩ còn dùng theo bộ dò < theo hộp đen.
  Độ chính xác báo kèm KTC (không đủ cỡ mẫu để kết luận không kém).

## Mô tả (trả lời câu hỏi "có phải chỉ do cấu hình?")
Tỉ lệ lặp vòng và phần token của câu lặp dưới lấy mẫu so với tham lam trên cùng câu; độ chính xác lấy mẫu − tham lam (cặp, KTC);
gộp với E9 SC1 (130 câu) thành ~400 câu cho AUROC.

## Ghi chú (23/10, trước khi có E10)
Chạy thử `analyze_sampling.py` với E9 SC1 làm dữ liệu thay thế và nhãn bị xáo trộn: code chạy hết. Riêng lần thử này Q1 ra "đạt"
(0,568 vs 0,419, 18 câu lặp; hộp đen dưới 0,5 do ngẫu nhiên): minh họa rằng với ~20 câu lặp, kiểm định Q1 nhiễu; kết quả thật
cần đọc cùng giá trị gộp với E9. Script đóng băng từ đây.

## Ghi chú (23/10, sau khi chạy)
Notebook `vmmu-sampling` hết giờ (5 giờ) sau 8/9 khối: 240/270 câu, không lỗi. Theo mục "Dữ liệu", phân tích dùng 240 câu này.
Chấm một lần → `results/thesis/tables/viega/sampling.md`: Q1 ĐẠT (0,919 vs 0,816, 24 câu lặp), Q2 KHÔNG ĐẠT (74,3% vs 77,7%, p 0,14).
