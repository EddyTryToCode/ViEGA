# Báo cáo công việc tuần 22–28/10/2026

Sinh viên: Hoàng Minh Quyền · Đề tài: *Nghiên cứu chẩn đoán lỗi và xây dựng tác tử tự đánh giá độ tin cậy cho mô hình suy luận
đa phương thức trên đề thi tiếng Việt và tiếng Anh* · Chuẩn bị cho buổi báo cáo tiến độ 29/10/2026.

## 0. Đọc nhanh: đề tài đang làm gì

- **Mô hình nhỏ chạy tại máy (Qwen)** giải đề thi trắc nghiệm có hình, đúng khoảng 2/3 số câu. Nó miễn phí, nhưng có câu nó "nghĩ" rất lâu mà vẫn sai.
- **Mô hình lớn (Gemini)** đúng hơn nhiều (khoảng 91%), nhưng tính tiền mỗi lần hỏi.
- Mục tiêu: một **tác tử** tự đoán **trước** câu nào Qwen sẽ làm sai hoặc nghĩ mãi không xong. Câu đó gửi cho Gemini; câu còn lại để
  Qwen tự làm với thời gian nghĩ vừa đủ. Như vậy đạt độ chính xác cao với ít chi phí.

**Một số từ dùng trong báo cáo**

| Từ | Nghĩa |
|---|---|
| Giả thuyết | Một khẳng định cụ thể cần kiểm, ví dụ "tác tử tốn ít tính toán hơn cách đơn giản". |
| Đăng ký trước | Viết sẵn giả thuyết, cách đo và mức "đạt" **trước khi chạy**, rồi chấm đúng một lần, nên không thể chỉnh cách đo cho đẹp số. |
| Token | Đơn vị độ dài phần "suy nghĩ" của mô hình. Nhiều token thì tốn thời gian và tính toán. |
| Không hội tụ | Mô hình nghĩ mãi tới giới hạn 12.000 token mà không ra kết luận. Khoảng 1/4 số câu, chỉ đúng khoảng 30%. |
| Limit token | Cách đơn giản để so sánh: cho Qwen nghĩ tối đa một số token cố định, quá thì hỏi Gemini. |
| Cùng lượt gọi | So hai cách khi cả hai hỏi Gemini **cùng số lần** (cùng chi phí), để so công bằng. |
| AUROC | Thước đo khả năng phân biệt câu sẽ sai với câu sẽ đúng: 0,5 là đoán bừa, 1 là hoàn hảo. |
| Chạy thật / phát lại | *Chạy thật*: mô hình giải lại từ đầu, tác tử quyết định ngay lúc chạy. *Phát lại*: mô phỏng trên kết quả đã lưu. |

## 1. Tóm tắt tuần

- Làm theo góp ý buổi 22/10 ("tác tử phải ra chất tác tử, không khóa cứng 6.000 token"): xây xong tác tử cuối (tác tử tự lập kế hoạch).
  Tác tử không có ngưỡng đặt tay. Với từng câu, nó tự chọn hỏi Gemini ngay, hoặc cho Qwen nghĩ tối đa bao nhiêu token.
- Kiểm **21 giả thuyết** đăng ký trước, **17 đạt**. Tính từ đầu đề tài: 24/34 đạt. Các lần không đạt đều được ghi lại.
- **Chạy thật hai lần**, so với Limit token ở cùng số lần hỏi Gemini:
  - Lần 1 (400 câu): tác tử tốn **ít hơn 46%** token, độ chính xác bằng nhau.
  - Lần 2 (1.126 câu, lớn hơn và chặt hơn): ít hơn **25%** token, nhưng độ chính xác **thấp hơn 2,6 điểm**. Mức này vẫn trong mức cho phép 5 điểm đặt trước, nhưng không phải do may.
- Đã đưa kết quả vào khóa luận, rút slide 29/10 còn 23 trang chính (khoảng 20–25 phút) và cập nhật mã nguồn trên GitHub.

## 2. Các thí nghiệm trong tuần

| Ngày | Câu hỏi được kiểm | Kết quả |
|---|---|---|
| 22/10 | Theo dõi mô hình **đang nghĩ** có giúp dừng sớm các câu sắp sai không? | **Không đạt** (0/3): giữa chừng, tín hiệu bên trong mô hình chưa tốt hơn tín hiệu đơn giản (độ dài lời giải). |
| 23/10 | Có đoán được câu sẽ **không hội tụ** ngay khi mô hình vừa đọc đề, **trước khi nghĩ** không? | **Đạt** (4/4). Kiểm lại ở 6 bối cảnh (mô hình khác, đề tiếng Anh, cách giải khác…), lần nào cũng tốt hơn cách đơn giản: AUROC 0,84–0,92 so với 0,70–0,82. |
| 23/10 | Như trên, khi mô hình giải có yếu tố ngẫu nhiên | Đạt một phần (1/2). |
| 25/10 | Trên **câu mới chưa dùng**, cách "đoán trước rồi đặt Limit token" có tốn ít token hơn chỉ đặt Limit token không? | **Đạt** (3/3): dùng 57,9% so với 68,6% token, độ chính xác như nhau (66,5% so với 66,6%). |
| 26/10 | Bộ đoán còn đúng không khi mô hình chạy ở bản nén 4-bit (nhẹ hơn)? | **Đạt** (3/3): AUROC 0,895, so với 0,894 ở bản đầy đủ. |
| 26/10 | **Chạy thật lần 1**: tác tử trên 400 câu, dùng 2 GPU miễn phí của Kaggle | **Đạt** (3/3): 1.452 so với 2.674 token mỗi câu, độ chính xác 75,2% = 75,2%; kết quả khớp mô phỏng. |
| 26–27/10 | **Chạy thật lần 2**: 1.126 câu, gọi Gemini thật, tác tử không bao giờ trả lời câu nó từng "thấy" | **Đạt** (3/3): 1.948 so với 2.608 token mỗi câu (ít hơn 25%), khớp mô phỏng. Độ chính xác 66,9% so với 69,4%: thấp hơn nhưng trong mức cho phép. |

Số trong ngoặc là số giả thuyết đạt trên số giả thuyết kiểm cho câu hỏi đó.

**Lần chạy thật 2 sửa ba điểm yếu của lần 1:**
1. Lần 1 phải chạy thêm một bản mô hình riêng chỉ để "đọc tín hiệu bên trong". Lần 2, em sửa phần mềm chạy mô hình (llama.cpp) để chính mô hình đang giải trả luôn tín hiệu đó.
2. Lần 1 dùng câu trả lời Gemini đã lưu từ trước. Lần 2 gọi Gemini thật: 305 lần, tốn 2,64 USD.
3. Lần 1, phần "kinh nghiệm" của tác tử có chứa lời giải cũ của chính các câu thi. Lần 2 chia đề làm đôi, mỗi nửa do một tác tử chưa từng thấy nửa đó trả lời.

**Vì sao lần 2 thấp hơn 2,6 điểm?** Phần này phân tích sau khi đã chấm, nên chỉ để tham khảo.
- Đưa cùng một bộ dữ liệu cho cả hai cách thì tác tử và Limit token đúng như nhau (69,3% so với 69,4%). Vậy phần thấp hơn không do cách tác tử quyết định.
- Phần thấp hơn đến từ chỗ khác:
  - lần chạy mới Qwen giải kém lần cũ một chút, khoảng 2 điểm;
  - Gemini gọi thật trả lời hơi khác bản đã lưu, khoảng 0,6 điểm.
- Em không chạy thêm "chỉ Qwen" hay "chỉ Gemini", vì hai mốc này đã có trên đúng 1.126 câu (59,1% và 83,9%). Chạy lại Qwen tốn khoảng 30 USD và 19 giờ mà không đổi kết luận về tác tử.

## 3. Khóa luận, slide, mã nguồn

- **Khóa luận:**
  - Thêm phần chạy thật lần 2 và phần phân tích khoảng chênh.
  - Cập nhật mở đầu, kết luận, tóm tắt, phụ lục.
  - Ghi rõ: các kế hoạch từ 20/10 được viết thành tệp trước khi chạy, nhưng chỉ được đưa lên kho mã sau khi chạy (lần đầu ngày 27/10).
- **Slide 29/10:**
  - Rút từ 73 trang xuống **23 trang chính**. Các trang chi tiết chuyển vào phần dự phòng, có mục lục bấm được để mở khi bị hỏi.
  - Thêm bốn trang mới:
    - tóm tắt chẩn đoán lỗi;
    - lý do bỏ kế hoạch cũ;
    - giới thiệu bộ đề tiếng Anh MMMU-Pro, đặt đúng chỗ bắt đầu dùng;
    - sơ đồ đầy đủ của bài toán mới.
  - Viết lại kịch bản nói (có thời lượng từng phần) và bộ câu hỏi đáp.
- **Mã nguồn:**
  - Script phân tích khoảng chênh.
  - Gói gán nhãn cho người thứ hai.
  - README trên GitHub viết lại theo đúng trạng thái đề tài.
  - Bộ kiểm thử tự động qua 22/22.

## 4. Kiểm tra số liệu (28/10)

- **Đối chiếu:** khoảng 60 con số trên 23 trang slide chính được so với các bảng kết quả.
- **Tính lại từ dữ liệu gốc:** độ chính xác khi thay đổi cách đưa hình cho mô hình, số câu theo từng nhóm lỗi, độ chính xác của Qwen một mình và Gemini một mình, thời gian và chi phí lần chạy 2. Tất cả khớp.
- **Sửa một chỗ:** slide 6 ghi "65 câu sai", nhưng có 2 thí nghiệm chạy trên 55 và 60 câu; đã sửa thành "55–65 câu".

## 5. Hạn chế và việc còn tồn

- **Nhãn lỗi chưa đo độ đồng thuận.** Nhãn "loại lỗi" (đọc sai hình, thiếu kiến thức…) do máy đề xuất và một người duyệt, chưa có người thứ hai gán độc lập. Gói gán nhãn đã sẵn sàng nhưng tạm hoãn.
  Kết quả chính không dựa vào nhãn này: bộ đoán và tác tử chỉ dùng thông tin đúng/sai lấy từ đáp án.
- **Lần chạy 2 chưa tách nguyên nhân:** chưa biết phần thấp hơn do ngẫu nhiên hay do khác máy (GPU L4 so với T4).
- **Việc tùy chọn, chờ góp ý:**
  - kiểm thêm một cách sửa lỗi (khoảng 5 giờ GPU);
  - kiểm bộ đoán sau khi nghĩ trên phần đề tiếng Việt chưa dùng (khoảng 25 giờ GPU);
  - chạy lại Qwen trên L4.

## 6. Xin thầy cô góp ý

1. Thời lượng trình bày khi bảo vệ.
2. Có nên chạy thêm phép kiểm cho cách sửa lỗi "tự đọc chữ", hay giữ kết luận "không được ủng hộ"?
3. Có cần kiểm bộ đoán sau khi nghĩ trên phần đề tiếng Việt chưa dùng không?
4. Khoảng chênh 2,6 điểm của lần chạy thật 2: báo cáo như hiện tại đã đủ chưa, hay cần chạy thêm để tách nguyên nhân?
5. Có cần đo độ đồng thuận nhãn lỗi trước khi bảo vệ không?
6. Quy định của Khoa về sử dụng công cụ AI trong khóa luận.
