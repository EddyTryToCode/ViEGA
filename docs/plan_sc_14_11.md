# Phụ lục kế hoạch self-consistency (viết 14/11/2026, TRƯỚC khi sinh lời giải mới nào), mở rộng docs/plan_sc_10_11.md

**Lý do.** Ngày 10/11 chỉ chạy kịp lời giải thứ hai (SC2) cho 152/417 câu VMMU của phần Chấm vì hết hạn mức. Kaggle đã hồi hạn mức; chạy nốt 265 câu còn lại để so tác tử với self-consistency trên đủ 417 câu, cùng câu lệnh.

**Giữ nguyên** mọi thứ của kế hoạch 10/11: SC2 = T 0,6, top-p 0,95, hạt 3409; câu lệnh thesis-v1.0; Qwen3-VL-8B-Thinking Q4_K_M, llama.cpp b11053, ngân sách suy nghĩ 12.000 token; thứ tự xáo cố định (mm_order_08_11.json); nhãn bản 1.0; cách tính rủi ro self-consistency; điểm tác tử 1.0 đã lưu; KTC 95% lấy mẫu lại theo đề 4.000 lần; mô tả, không kiểm định giả thuyết.

**Khác.** Phần cứng Kaggle 2×T4 (thay vì Modal L4); danh sách 265 câu còn thiếu theo đúng thứ tự xáo (results/thesis/viega/sc2_rest_14_11.json); lượt E22/thinking/SC2 ghi tiếp. Kết quả 152 câu đã được xem ngày 10/11; bảng mới báo cả 152 câu cũ, 265 câu mới riêng, và đủ 417 câu.

**Cổng.** Sau 30 câu đầu: ít nhất 80% câu có đáp án đọc được, nếu không thì dừng. Chỉ chạy khi phần đọc trạng thái GLM (ưu tiên số 1) đã được Kaggle cho chạy.
