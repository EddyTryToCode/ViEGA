# Ghi chép thực hiện kế hoạch self-consistency 19/11 (docs/plan_sc_19_11.md)

Ghi trước khi có lời giải mới nào của đợt hai; không đổi phép đo, câu, hạt hay cách chấm.

1. Đợt một (19/11) bị dừng sớm trên web: có 118 lời giải SC2 cho EXAMS-V, cổng 30 câu đầu đạt 30/30. Lưu ở `results/thesis/runs/E22/thinking/SC2/predictions_sc19_p1.jsonl`, chưa chấm.
2. Đợt hai (21/11) chạy hai kernel song song, câu không trùng nhau: `vmmu-mm-sc19a` làm 382 câu SC2 EXAMS-V còn lại rồi SC3 trên đuôi thứ tự (câu thứ 600 trở đi); `vmmu-mm-sc19b` làm SC3 trên 600 câu đầu thứ tự (gồm 200 câu dùng cho k = 5), rồi SC4 và SC5 trên 200 câu đó. Cấu hình máy chủ giữ nguyên (2 GPU T4, 2 luồng mỗi máy chủ).
3. Tốc độ đo được ở đợt một là khoảng 95 giây mỗi lời giải, nên một tuần hạn mức không đủ cho cả 1.699 lời giải. Phần còn thiếu sẽ chạy ở tuần sau theo cùng thứ tự; báo cáo chỉ dùng những k mà đủ câu, và ghi rõ số câu thực có.
4. Ngày 21/11, trước khi chấm bất kỳ lời giải mới nào: bỏ mục k = 5 trên 200 câu (SC4, SC5). Lý do: 200 câu chỉ có khoảng 35 câu sai nên khoảng tin cậy quá rộng để kết luận; tập con không cùng tập câu với phần chính; và luận điểm so ở cùng chi phí không phụ thuộc vào k = 5. Báo cáo chính là k = 2 và k = 3 trên đủ 917 câu; k = 3 là số lẻ nên biểu quyết đa số không bị hòa. Mọi lời giải SC4, SC5 lỡ sinh ra trong đợt đang chạy (nếu có) không được chấm.
5. Ngày 21/11, đợt 2: SC2 đã đủ 917 câu; SC3 có 652 câu. Chạy tiếp 265 câu SC3 còn thiếu bằng hai kernel (197 và 68 câu), cùng cấu hình.
6. Ngày 21/11 lúc 22:45: kernel sc19a đợt 2 xếp hàng hơn 3 giờ không chạy; 197 câu SC3 còn thiếu được đẩy sang kernel mới sc19c, cùng cấu hình. Nếu sc19a vẫn chạy, câu trùng bị bỏ khi gộp.
