# Nâng cấp bộ dò (thăm dò) — kế hoạch ghi TRƯỚC khi chạy, 20/10/2026

**Tính chất:** thăm dò. 1.329 câu MMMU-Pro giữ riêng đã được dùng một lần để chấm Chính-1/Chính-2 (09/10),
nên mọi số ở đây không thay thế kết quả đăng ký trước; chỉ dùng để trả lời "có cách nào tốt hơn hồi quy logistic một lớp?".

**Chống chọn kết quả đẹp:** mọi siêu tham số và việc chọn "bản nâng cấp tốt nhất" làm bằng kiểm định chéo 5 phần
**trên tập học**. Tập kiểm tra chỉ dùng để báo cáo, báo cáo **mọi** biến thể, không bỏ biến thể nào.

- Tập học: 399 câu MMMU-Pro pilot + 210 câu VMMU H + 550 câu VMMU X (như bản chính). Tập kiểm tra: 1.329 câu giữ riêng.
- Nhãn: Qwen trả lời sai. Đặc trưng xác suất dùng `letters` trong tệp trạng thái (p_after đọc dưới bf16) để train/test nhất quán.

| Mã | Biến thể | Câu hỏi nó trả lời |
|---|---|---|
| B0 | Logistic L2, 1 lớp, vị trí `end` (lớp, C chọn bằng CV) | mốc, tái lập ~0,756 |
| B1 | Ghép 8 lớp tại `end` → PCA 256 → logistic | thông tin rải trên nhiều lớp? |
| B2 | Ghép 5 vị trí (pre…end) tại lớp của B0 → PCA 256 → logistic | thông tin rải dọc chuỗi suy nghĩ? |
| B3 | MLP 1 lớp ẩn (128) trên PCA 256 của lớp B0, alpha chọn bằng CV | phi tuyến có giúp? |
| B4 | Xếp chồng: điểm B0 (out-of-fold), điểm bộ dò `pre`, p_after, DeepConf thấp nhất, log độ dài → logistic | các tín hiệu bổ sung cho nhau? |
| B5 | B0 + thêm 400 câu VMMU (T, F) vào tập học | thêm dữ liệu có giúp? |
| B6 | Như B4 nhưng nhãn = "Qwen sai **và** Gemini đúng" | tối ưu thẳng cho định tuyến |

**Chỉ số:** AUROC dự đoán câu sai (bootstrap 2.000, chênh ghép cặp với B0); độ chính xác khi chuyển k ∈ {10, 20, 30}% câu rủi ro nhất sang Gemini (câu trả lời Gemini có sẵn cho 1.730 câu, `runs/E4/gemini_flash/C0`).

**Quy tắc kết luận:** một biến thể được gọi là "nâng cấp" chỉ khi (a) nó thắng B0 trong CV trên tập học và (b) chênh AUROC trên tập kiểm tra có KTC 95% không chứa 0. Nếu không biến thể nào đạt, kết luận: hồi quy logistic một lớp là đủ trên dữ liệu này.
