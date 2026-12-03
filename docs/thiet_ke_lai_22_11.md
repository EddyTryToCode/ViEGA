# Thiết kế lại khóa luận: logic, hình, bảng

Viết ngày 22/11/2026 sau khi đọc năm khóa luận tham khảo cùng ngành Trí tuệ nhân tạo của trường, năm 2026, dài 52–77 trang:
- Trần Hùng Đức, về hàm thưởng ước lượng bất định trên Qwen3-VL; gần đề tài nhất.
- Tạ Nguyên Dũng, về giảm ảo giác cho VLM.
- Vũ Minh Khải, về nhập liệu bằng LLM.
- Vũ Đức Anh, về hoàn thiện mã nguồn.
- Nguyễn Văn Trường, về phát hiện bất thường.

Cùng với mẫu `Format_KLTN.zip` của khoa.

## 1. Những quy ước nên theo

1. **Bố cục năm chương như mẫu khoa:** Giới thiệu, Cơ sở lý thuyết, Phương pháp, Thực nghiệm, Kết luận. Chương 1 đổi tên từ "Mở đầu" thành "Giới thiệu" cho đúng mẫu.
2. **Chương phương pháp mở bằng phát biểu bài toán hình thức**, giống mục 3.1 của Trần Hùng Đức:
   - Hàm cần học: từ câu hỏi ra câu trả lời, xác suất sai và hành động.
   - Các yêu cầu đánh số: xếp hạng, độ khớp, chi phí.
   - Ngay sau đó là một hình pipeline tổng thể của cả khóa luận.
3. **Có một mục "quyết định thiết kế then chốt"** nói vì sao chọn như vậy: không huấn luyện lại mô hình, đọc trạng thái ẩn, một xác suất sai chung.
4. **Hình kiến trúc tách pha chuẩn bị (học) và pha suy luận**, như hình 3.3 của Vũ Đức Anh. Mỗi bước là một khối có đầu vào và đầu ra rõ ràng, như hình 3.1 của Vũ Minh Khải.
5. **Có sơ đồ quyết định với khối hình thoi và có hộp thuật toán** viết bằng mã giả, như hình 4.2 và thuật toán 2 của Tạ Nguyên Dũng.
6. **Bảng nằm ở đúng các vị trí sau:** thống kê dữ liệu, siêu tham số, kết quả chính, và một bảng tổng hợp ở mục Thảo luận đánh dấu phương pháp tốt hơn theo từng tiêu chí, như bảng 4.7 của Trần Hùng Đức.
7. **Cuối chương 2 có mục "Tổng hợp và vị trí của khóa luận".** Cuối chương 4 có mục "Thảo luận" gồm ba phần: tổng hợp kết quả, giới hạn, trả lời từng câu hỏi nghiên cứu.
8. **Mỗi hình đi kèm một câu dẫn trong văn** dạng "Hình 3.1 minh họa…" ngay trước hình.
9. Độ dài các bài tham khảo là 52–77 trang. Giữ khoảng 60–65 trang.

## 2. Mạch logic mới

Luận điểm chính, viết thành một câu: một VLM mở có thể tự đánh giá độ tin cậy của từng câu trả lời từ trạng thái ẩn của chính nó, và một tác tử dùng xác suất đó để quyết định nghĩ bao lâu, khi nào hỏi mô hình mạnh hơn, khi nào từ chối. Tác tử không thắng một quy tắc ngưỡng dò kỹ ở chi phí cố định, nhưng tự suy ngưỡng khi chi phí thay đổi mà không cần nhãn mới.

| Chương | Câu hỏi mà chương trả lời | Kết thúc bằng |
|---|---|---|
| 1 Giới thiệu | Vì sao cần biết câu nào đáng tin; ba câu hỏi nghiên cứu | Đóng góp, mỗi đóng góp kèm một con số |
| 2 Cơ sở lý thuyết | Trạng thái ẩn, tín hiệu độ tin cậy, quyết định tối ưu với từ chối, khung giám sát và điều khiển, thước đo | Bảng so sánh các hướng liên quan và vị trí của khóa luận |
| 3 Phương pháp | Bài toán hình thức; pipeline; tác tử gồm tầng giải bài, tầng giám sát, tầng điều khiển; ba hành động; bộ chuẩn và giao thức | Bảng tóm tắt các thành phần và tham số |
| 4 Thực nghiệm | Thiết lập; khảo sát lỗi ban đầu; câu hỏi 1, 2, 3; thảo luận | Bảng tổng hợp và trả lời ba câu hỏi |
| 5 Kết luận | Kết quả, hạn chế, hướng phát triển | |

Những thay đổi lớn về nội dung so với bản 19/11:
- Định nghĩa "tác tử tự đánh giá": Qwen nằm trong tác tử ở tầng giải bài. Tầng giám sát là phần tự đánh giá. Tầng điều khiển là phần ra quyết định.
- Mục "Vì sao là tác tử" viết theo quy tắc của Chow và ba kết quả mới:
  - So với self-consistency trên 917 câu.
  - Thí nghiệm đổi chi phí.
  - Tác tử leo thang không đạt, báo cáo thẳng.
- Khảo sát lỗi ban đầu giữ ở mức một mục ngắn trong chương 4, vì nó là lý do của thiết kế. Không còn là một chương riêng.

## 3. Danh sách hình

Mọi sơ đồ dựng lại theo skill `tikz-figure-code`: định vị tương đối, nối theo anchor, khung bằng `fit`, mũi tên chuẩn. Biểu đồ soát theo `scientific-visualization`.

| Số | Hình | Loại | Trạng thái |
|---|---|---|---|
| 1.1 | Bài toán: mô hình chạy tại chỗ trả lời, tác tử quyết định giữ hay chuyển | sơ đồ minh họa có một câu đề thật | mới |
| 2.1 | Cấu trúc VLM và trạng thái ẩn | sơ đồ | dựng lại |
| 2.2 | Các họ tín hiệu theo thời điểm và chi phí | sơ đồ | dựng lại |
| 2.3 | Dự đoán có chọn lọc và AUROC trên ví dụ nhỏ | minh họa | giữ, chỉnh |
| 3.1 | Pipeline tổng thể ba giai đoạn: chuẩn bị, xử lý từng câu, đánh giá | sơ đồ | bản nháp đã có |
| 3.2 | Kiến trúc tác tử: tầng giải bài, tầng giám sát, tầng điều khiển, có đường bao tác tử; Gemini và người ở ngoài | sơ đồ | mới, thay hình kiến trúc cũ |
| 3.3 | Hai vị trí đọc trạng thái | sơ đồ | dựng lại |
| 3.4 | Học chéo cho bộ gộp | sơ đồ | dựng lại |
| 3.5 | Workflow xử lý một câu, có khối quyết định hình thoi và các nhánh | sơ đồ luồng | mới, gộp hình kế hoạch ngân sách cũ |
| 3.6 | Bộ chuẩn: nguồn đề theo phần và trình tự chấm | sơ đồ | dựng lại |
| 4.1 | Khảo sát lỗi ban đầu | biểu đồ | giữ |
| 4.2–4.12 | Các biểu đồ kết quả hiện có | biểu đồ | soát lại |
| mới | AUROC của self-consistency theo k trên 917 câu, cạnh tác tử, kèm chi phí | biểu đồ | mới |
| mới | Đổi chi phí: bộ định tuyến cũ, dò lại, tác tử | biểu đồ | mới |
| mới | Tác tử leo thang: lợi ích theo ô chi phí so với các quy tắc | biểu đồ | mới |

## 4. Danh sách bảng

| Bảng | Nội dung | Ghi chú |
|---|---|---|
| 2.1 | So sánh các hướng liên quan: tín hiệu dùng, loại mô hình, có suy nghĩ dài không, có hành động không | mới, đặt ở mục vị trí của khóa luận |
| 3.1 | Các công cụ tự đánh giá | giữ |
| 3.2 | Tóm tắt thành phần tác tử: đầu vào, đầu ra, tham số, cách chọn tham số | mới |
| 4.1 | Thống kê dữ liệu theo phần | mới, thay chỗ trong hình chia dữ liệu |
| 4.2 | Thiết lập và siêu tham số: mô hình, lượng tử, ngân sách, nhiệt độ, lớp, C, k láng giềng, số phần học chéo, số lần bootstrap | mới |
| 4.3–4.6 | Kiểm định xác nhận, nguồn kiểm chứng ngoài, năm mô hình, nhãn sạch | giữ, rút gọn |
| 4.7 | Tổng hợp: mỗi tiêu chí, phương pháp tốt hơn, bằng chứng | mới, ở mục Thảo luận |

## 5. Hộp thuật toán

- Thuật toán 3.1: Tác tử Kế hoạch chọn ngân sách suy nghĩ.
- Thuật toán 3.2: Quyết định sau khi trả lời theo lợi ích kỳ vọng, gồm giữ, gửi kiểm và từ chối có bảo đảm.

Dùng gói `algorithm2e` hoặc `algorithmicx`; kiểm tra gói nào đã có trong TinyTeX trước khi dùng.

## 6. Trình tự làm

1. Chốt bản thiết kế này.
2. Viết lại chương 3, vì đây là xương sống, kèm các hình 3.1, 3.2 và 3.5 cùng hai thuật toán.
3. Viết lại chương 4, thêm ba kết quả mới, bảng 4.1, 4.2, 4.7 và mục Thảo luận.
4. Viết lại chương 2, thêm quy tắc Chow, khung giám sát và điều khiển, bảng 2.1; sau đó viết lại chương 1, chương 5 và tóm tắt.
5. Với mỗi chương: chạy dàn ý ngược theo `research-paper-writing`, rồi `academic-humanizer`, `humanizer`, công cụ văn phong, công cụ đối chiếu số liệu.
6. Chạy `peer-review` cho toàn bộ khóa luận, sửa, rồi biên dịch và kiểm tra trang.
7. Làm slide theo skill `beamer`, dùng lại các hình 3.1, 3.2, 3.5.
