# Phụ lục kế hoạch self-consistency (viết 19/11/2026, TRƯỚC khi sinh lời giải mới nào), mở rộng plan_sc_10_11.md và plan_sc_14_11.md

**Lý do.** Tác tử được chấm trên đủ 917 câu Chấm (VMMU 417 + EXAMS-V 500); self-consistency mới có lời giải thứ hai cho 417 câu VMMU. Để so trên cùng các câu và với nhiều số lần giải, sinh thêm lời giải theo ba bước, theo thứ tự ưu tiên:
1. **k = 2 trên đủ 917 câu:** lời giải SC2 cho 500 câu EXAMS-V.
2. **k = 3 trên đủ 917 câu:** lời giải SC3 cho cả 917 câu.
3. **k = 5 trên 200 câu:** lời giải SC4 và SC5 cho 200 câu đầu của thứ tự xáo cố định (`results/thesis/viega/mm_order_08_11.json`; 79 câu VMMU, 121 câu EXAMS-V).

**Giữ nguyên** mọi thứ của các kế hoạch trước: Qwen3-VL-8B-Thinking Q4_K_M, llama.cpp b11053, câu lệnh thesis-v1.0, T 0,6, top-p 0,95, hạt 3407 + k cho SCk (SC2 = 3409, SC3 = 3410, SC4 = 3411, SC5 = 3412), ngân sách suy nghĩ 12.000 token; lời giải được chấm là lời giải SC1 của lần chấm 02/11; rủi ro self-consistency = tỉ lệ lời giải khác có đáp án khác đáp án được chấm (không chốt được tính là khác); nhãn bản 1.0; điểm tác tử 1.0 đã lưu; KTC 95% lấy mẫu lại theo đề (VMMU) hoặc theo câu (EXAMS-V), 4.000 lần; so sánh mô tả, không kiểm định giả thuyết.

**Báo cáo.** Đường AUROC theo k (k = 2, 3 trên 917 câu; k = 2..5 trên 200 câu) cạnh tác tử 1.0 trên cùng câu, kèm chi phí theo số lời giải; tách VMMU / EXAMS-V. Kết quả trên VMMU k = 2 đã xem ngày 14/11 được báo lại cùng bảng.

**Tài nguyên và thứ tự chạy.** Kaggle 2×T4. Phiên 19/11 chỉ còn khoảng 4 giờ hạn mức: chạy bước 1 theo thứ tự xáo cố định, dừng an toàn trước khi hết hạn mức; phần chưa xong chạy tiếp ở phiên sau (cùng thứ tự, bỏ qua câu đã có). Nếu một bước chạy chưa đủ khi chấm, phần đã có là mẫu ngẫu nhiên và được ghi rõ số câu.

**Cổng.** Sau 30 câu đầu mỗi bước: ít nhất 80% câu có đáp án đọc được, nếu không thì dừng.
