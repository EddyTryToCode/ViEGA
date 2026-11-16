# Phụ lục kế hoạch 02/11/2026

Kế hoạch `docs/plan_02_11.md` đã khóa tối 01/11/2026. Các thay đổi sau ghi ở đây, không sửa bản khóa.

## 1. Tối 01/11, trước khi có kết quả của thí nghiệm 1–7
- **Khởi chạy:** người làm khóa luận báo còn khoảng 9 giờ 30 hạn mức Kaggle và yêu cầu chạy. Hai notebook đẩy lúc khoảng 21:45.
- **Đính chính về thí nghiệm 7:** khi viết kế hoạch, mục này được gọi là đối chứng còn thiếu. Thực ra P(True) và tự chấm 0–100 đã đo trên MMMU-Pro giữ riêng (`probe_night.md`: 0,566 [0,534; 0,598] và 0,608 [0,587; 0,629]). Khi học lại trên 1.730 câu, cộng vào Dò-sau chỉ từ 0,773 lên 0,773 và 0,774. Bản P(True) trên VMMU Kiểm tra trước đây đo bằng bản lỗi (`probe_plan_FROZEN.md`), và các lần đo đó không có lượt hỏi sau lời giải đầy đủ.
- **Hệ quả:** thí nghiệm 7 giảm từ 810 câu xuống 610 câu: MMMU-Pro phần thử 200 câu lấy ngẫu nhiên (hạt 2026), VMMU Phát triển 210, Kiểm tra 200. Câu hỏi còn lại là số đo hợp lệ trên VMMU và trạng thái sau lượt hỏi có kèm lời giải (Dò-hỏi). Chi phí ước tính 2–2,6 đô Modal. Tiêu chí +0,02 không đổi; với cỡ mẫu này khó đạt, nên kỳ vọng chính là một mốc so sánh.

## 2. Tối 01/11: thí nghiệm mở rộng trên Modal, tiêu chí ghi trước khi có dữ liệu
Cơ sở: `results/thesis/tables/viega/tools_02_11.md` và `breakthrough_02_11.md`. Lỗi của Qwen phần lớn có hệ thống, nên chỉ công cụ có góc nhìn độc lập mới có thể thêm thông tin. Đã loại, không tốn tiền: trọng tài khi hai mô hình khác đáp án (Qwen chỉ đúng 10,2% / 7,6% trong các câu đó); hỏi riêng từng lựa chọn (trạng thái và lựa chọn thứ hai biết rất ít về đáp án đúng khi Qwen sai).

Tất cả trên dữ liệu phát triển, 5 phần theo đề hoặc câu, không nạp câu sha256 chẵn. **Giới hạn chi:** dừng các thí nghiệm này khi tổng Modal tháng 11 chạm 12 đô, phần còn lại dành cho thí nghiệm 5. Tốc độ đo được trên L4 cho thấy đọc lại rẻ hơn ước tính nhiều; nếu sinh lời giải cũng rẻ hơn, thí nghiệm 5 cần ít hơn 21–23 đô.

| Thí nghiệm | Câu hỏi | Dữ liệu | Đối chứng | Tiêu chí |
|---|---|---|---|---|
| 8. Người gác cổng nhẹ | Qwen 2B và 4B chỉ đọc đề, không nghĩ, có đoán được lỗi của 8B không? | 2.690 câu đã có ảnh trên Modal | Dò-trước của 8B cùng câu; tỉ lệ sai theo môn; xáo nhãn | Dùng được nếu hiệu với Dò-trước 8B có cận dưới KTC 95% trên −0,03 ở cả hai bộ đề |
| 9. Giám khảo độc lập | Một mô hình khác họ (Granite 8B), chỉ đọc chữ lời giải, không xem hình, có chấm được không? | Mọi lời giải đã có, gồm lần chạy thứ hai để so trong cùng câu | Chữ TF-IDF; xáo nhãn; cùng câu một đúng một sai | Vào bộ công cụ nếu thêm ≥ +0,02 AUROC vào Dò-trước + entropy + Dò-sau trên cả hai bộ đề, cận dưới trên 0, và trong cùng câu cận dưới trên 0,5 |
| 10. Tự phản biện | Sau lời giải, đóng vai người chấm khó tính, tối đa 1.024 token: đổi đáp án có báo lỗi không? | 300 câu MMMU-Pro có lần chạy thứ hai, 196 câu VMMU Kiểm tra | Lần chạy thứ hai đầy đủ trên đúng các câu này; độ chính xác trước và sau | Như thí nghiệm 9 về mức thêm, và rẻ hơn lần chạy thứ hai. Báo thêm độ chính xác có giảm không |
| 11. Rẽ nhánh cuối lời giải | Giữ 70% đầu lời giải, nghĩ tiếp với nhiệt độ 0,6: kết luận có đổi không? | Cùng các câu thí nghiệm 10 | Như thí nghiệm 10 | Như thí nghiệm 10 |

Ngoài ra, trước khi khóa thí nghiệm 5, thêm một hàng báo cáo không kiểm định: **Dò-trước + entropy + chữ của lời giải**, so với Dò-sau. Đây là phương án không cần đọc lại.

## 3. Tối 01/11: thí nghiệm 12, tự chấm kèm lời giải, ghi sau khi thấy thí nghiệm 7
Thí nghiệm 7 cho thấy hỏi lại mô hình kèm lời giải đạt 0,753 / 0,754 mà không học gì (`ask_02_11.md`). P(True) trước đây, không có lời giải trong ngữ cảnh, chỉ đạt 0,566–0,579. Kết quả này đến từ dữ liệu phát triển và đã được nhìn thấy, nên số đó không được dùng làm bằng chứng cho chính nó.
- **Trong cùng câu:** hỏi lại cả hai lời giải của mọi cặp một đúng một sai (171 cặp), cùng cách mã hóa trong mỗi cặp. Câu hỏi: tự chấm có chỉ ra đúng lời giải sai không? So với Dò-sau 0,632 trên cùng các cặp. Tiêu chí: cận dưới KTC 95% trên 0,5.
- **Độ lệch chữ số:** mã 0 đạt 0,787, mã 1 đạt 0,720 trên 608 câu. Hỏi lại với mã ngược rồi lấy trung bình.
- **Cách hỏi khác:** "lời giải trên có lỗi không". Trung bình các cách hỏi là một bản tự chấm gộp.
- **Tiêu chí công cụ:** như phụ lục mục 2: thêm ≥ +0,02 AUROC trên cả hai bộ đề, cận dưới trên 0.
- **Giới hạn chi của các thí nghiệm 8–12:** nâng từ 12 lên 15 đô tổng Modal tháng 11, vì đọc lại và sinh lời giải rẻ hơn ước tính nhiều. Sẽ đo tốc độ sinh trước khi quyết định cỡ mẫu thí nghiệm 5.
- **Cho thí nghiệm 5:** nếu tự chấm vẫn có giá trị sau các phép kiểm tra trên, báo thêm trên câu mới, không kiểm định; chấm một lần cùng thí nghiệm 5.
