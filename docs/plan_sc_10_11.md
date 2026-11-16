# Kế hoạch: so tác tử với self-consistency (viết 10/11/2026, TRƯỚC khi có lời giải mới nào)

**Câu hỏi.** Tác tử 1.0 (một lời giải + một lượt đọc trạng thái) phân biệt câu sai tốt tới đâu so với self-consistency, cách đo bất định bằng cách giải nhiều lần rồi xem các đáp án có khớp nhau không (với câu trắc nghiệm, gần như trùng với semantic entropy)?

**Tài nguyên.** Kaggle hết hạn mức tuần; Modal còn khoảng 2,5 USD. Vì vậy chỉ chạy thêm MỘT lần giải (SC2: T 0,6, top-p 0,95, hạt 3409; cùng câu lệnh thesis-v1.0, cùng Qwen3-VL-8B-Thinking Q4_K_M, llama.cpp b11053) trên các câu VMMU của phần Chấm, theo thứ tự xáo cố định (results/thesis/viega/mm_order_08_11.json, hạt 2026), hai máy L4 chia đôi danh sách, mỗi máy dừng nhận câu mới sau 55 phút, tắt cứng sau 68 phút. Phần chạy kịp là mẫu ngẫu nhiên của 417 câu VMMU.

**Nhãn.** Nhãn đã kiểm của bộ chuẩn 1.0 (label_audit_v1_0.json).

**Điểm so.**
- Tác tử 1.0: điểm P1 đã lưu trong final_bench_v1_0_scores.npz (học trên Học + Chọn, không học lại).
- Self-consistency: rủi ro = tỉ lệ các lời giải khác có đáp án khác đáp án của lời giải gốc (SC1, lời giải được chấm); không chốt được đáp án tính là khác.
  - SC-2: SC1 + SC2 (cùng câu lệnh).
  - SC-3: SC1 + SC2 + lời giải 8B cũ trên VMMU (results/w3_qwen3vl_baseline_thinking, câu lệnh phiên bản cũ), ghi rõ là khác câu lệnh.
- Gộp: trung bình hạng phần trăm của tác tử và của SC-2.

**Báo cáo (mô tả, không kiểm định giả thuyết vì mẫu nhỏ).** AUROC từng cách và hiệu tác tử − SC-2, tác tử − SC-3 với KTC 95% lấy mẫu lại theo đề (4.000 lần); chi phí tính theo số lời giải phải sinh. Kiểm phụ không tốn tiền: 46 câu MMMU-Pro của phần Chấm phụ có 4 lời giải sẵn (run E9, cùng câu lệnh, cùng cách lấy mẫu): SC-4 so với tác tử.

**Cổng.** Nếu chạy kịp dưới 100 câu, chỉ báo số, không so.
