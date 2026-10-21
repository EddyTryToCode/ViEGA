# Báo cáo tiến độ khóa luận

**Đề tài:** Nghiên cứu chẩn đoán lỗi và xây dựng tác tử tự đánh giá độ tin cậy cho mô hình suy luận đa phương thức trên đề thi tiếng Việt và tiếng Anh
**Sinh viên:** Hoàng Minh Quyền · **GVHD:** TS. Nguyễn Việt Hà · **Đồng hướng dẫn:** ThS. Nguyễn Thị Thùy Linh

---

## Tuần 12/10 – 18/10/2026

### Mục tiêu tuần
Kiểm tra kết quả của bộ dò trạng thái ẩn trên mô hình thứ hai, hoàn thiện các phân tích bổ sung, và chuẩn hóa cấu trúc bản thảo.

### Đã hoàn thành
**1. Lặp lại kết quả trên mô hình thứ hai (Qwen3-VL-4B-Thinking, MMMU-Pro)**
- Chấm điểm đúng một lần theo kế hoạch đã đăng ký trước.
- Kết quả: cả hai giả thuyết đều **đạt**.
  - Dò-sau: AUROC 0,792, so với 0,706 của tín hiệu xác suất đáp án.
  - Dò-trước: 0,771, tức đánh giá được độ tin cậy *trước khi* mô hình sinh câu trả lời.
- Ý nghĩa: kết quả trên mô hình 8B không phải ngẫu nhiên của riêng một mô hình.

**2. Tự nhất quán (self-consistency), n = 120**
- Bộ dò đạt 0,714, cao hơn tự nhất quán (0,648), mà không phải sinh nhiều lần.
- Mẫu còn nhỏ nên khác biệt chưa có ý nghĩa thống kê; khóa luận sẽ ghi rõ là kết quả sơ bộ.

**3. Tác tử tự thích nghi (từ VMMU sang MMMU-Pro, phân tích khám phá)**
- Ở n = 200 câu nhãn trong miền, mức cải thiện +0,048, chưa đạt ngưỡng đặt trước.
- Ở khoảng 800 câu, hội tụ về 0,757, ngang bộ dò huấn luyện đầy đủ.

**4. Hạ tầng chạy thí nghiệm trên Kaggle (miễn phí)**
- Sửa các lỗi đã gặp: hết bộ nhớ trên T4, tải thiếu tệp kết quả, tiến trình bị treo.

**5. Bản thảo**
- Chuẩn hóa tên gọi: bỏ các mã chữ cái khó nhớ, dùng tên tiếng Việt thống nhất cho khóa luận và slide.
- Cập nhật bìa, lời cam đoan, Chương 1 và Chương 6.
- Ghi vào kế hoạch phân tích các điểm lệch so với kế hoạch ban đầu.

### Kế hoạch tuần sau
- Bổ sung tổng quan tài liệu và dẫn chứng cho các kết luận.
- Thêm ví dụ trực quan vào slide.
- Chạy nốt các can thiệp còn thiếu.

---

## Tuần 19/10 – 25/10/2026

### Mục tiêu tuần
Hoàn thiện phần lý thuyết và dẫn chứng, hoàn thiện slide bảo vệ, và chạy bổ sung các can thiệp còn thiếu.

### Đã hoàn thành (tính đến 19/10)
**1. Tổng quan tài liệu và dẫn chứng (Chương 2, 5)**
- Thêm mục "Tự sửa lỗi và tăng tính toán lúc suy luận", gồm Huang và cộng sự (ICLR 2024), Kamoi và cộng sự (TACL), Zhang và cộng sự (ACL Findings), Snell và cộng sự.
- Thêm các nghiên cứu về điểm yếu thị giác của mô hình đa phương thức: MMVP (CVPR 2024), BlindTest.
- Thêm cơ sở lý thuyết cho bộ dò tuyến tính: Hewitt và Liang (EMNLP), Belinkov (Computational Linguistics), Marks và Tegmark (COLM), Burns và cộng sự (ICLR 2023).
- Tổng cộng 39 tài liệu, mỗi tài liệu đã đối chiếu với trang gốc trên arXiv.

**2. Mục cấu tạo bộ dò (Chương 4)**
- Mô tả 6 bước xây dựng: lấy trạng thái ẩn, chọn lớp, huấn luyện bộ phân loại tuyến tính, chọn tham số.
- Nêu lý do cho từng lựa chọn thiết kế.

**3. Đo gián tiếp tần suất kiến thức**
- Đếm số lần thuật ngữ xuất hiện trong kho văn bản mở Dolma bằng công cụ infini-gram.
- Kết quả:
  - Thuật ngữ tiếng Việt gần như vắng mặt trong dữ liệu mở.
  - Với thuật ngữ tiếng Anh tương đương, nhóm kiến thức mô hình hay sai xuất hiện ít hơn nhóm đối chiếu từ 10 đến hơn 300 lần.
- Đây là bằng chứng gợi ý cho giả thuyết "lỗi do kiến thức hiếm". Lý do dùng cách đo gián tiếp: dữ liệu huấn luyện của Qwen3-VL không được công bố.

**4. Slide bảo vệ (59 trang)**
- Mỗi ví dụ có ảnh câu hỏi thật.
- Thêm slide về ý định ban đầu, các hướng không thành công và lý do điều chỉnh tên đề tài.
- Thêm slide về cấu tạo bộ dò và bảng kết luận kèm dẫn chứng.

**5. Chạy bổ sung 3 can thiệp còn thiếu (Nhắc chốt đáp án, Tự đọc chữ, Tự phóng to)**
- Chạy trên 65 câu sai của tập Phát triển, cùng cấu hình với các can thiệp trước (Kaggle, khoảng 9,6 giờ GPU).
- Nhờ đó kiểm định được giả thuyết đăng ký trước "can thiệp phù hợp với nhóm lỗi hồi phục nhiều hơn". Kết quả: không được ủng hộ (36,7% so với 32,2%, khoảng tin cậy chứa 0).
- Các can thiệp đưa thêm thông tin cho mô hình nhỉnh hơn chạy lại khoảng 11–15 điểm, nhưng không còn ý nghĩa thống kê sau hiệu chỉnh nhiều phép so sánh.
- Rà lại số liệu: kết quả cũ của Khung lập luận chỉ tính 42/65 câu; đã sửa thành số đầy đủ (+12/−5, p = 0,14).

### Việc còn lại trong tuần
- Hoàn tất đánh giá độ đồng thuận gán nhãn (κ) với người gán nhãn thứ hai.
- Viết lại một số chương theo văn phong cá nhân, viết lời cảm ơn, rà soát toàn bộ bản PDF.
- Rút gọn slide theo thời lượng bảo vệ.

### Cần thầy/cô góp ý
- Thời lượng trình bày khi bảo vệ.
- Quy định của Khoa về việc sử dụng công cụ AI trong khóa luận.
