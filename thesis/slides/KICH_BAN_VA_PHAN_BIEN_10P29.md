# Kịch bản bảo vệ 10 phút 29 giây và phản biện, KLTN 2026

Bản chốt. Khớp với bộ slide KLTN-2026 trên Canva sau lượt sửa chữ cuối, 28 trang, và bản khóa luận FINAL, 73 trang. Số slide là số ở góc phải dưới, từ 1 đến 25. Trang bìa viện, trang tên đề tài và trang cảm ơn không đánh số.

Tài liệu gồm bốn phần:

1. Bộ slide chốt và kết quả đối chiếu số liệu.
2. Kịch bản nói 10 phút 29 giây, có mốc đồng hồ cho từng slide.
3. Phản biện: các câu hỏi một người phản biện, có dùng AI đọc khóa luận, dễ đặt ra, kèm câu trả lời nên dùng. Nhóm L, Hỏi 100 đến 115, là các câu hỏi về chính bộ slide chốt.
4. Các câu trong khóa luận viết chưa chính xác và cách nói khi bị bắt lỗi.

## Phần 1. Bộ slide chốt và kết quả đối chiếu

Mỗi slide có một thứ để nhìn:

| Slide | Nội dung chính | Thứ để nhìn |
|---|---|---|
| 3 | Bối cảnh: Qwen giải tại chỗ, độ tự tin báo ra quá cao | Ảnh một câu VMMU và biểu đồ cột 66,2% so với 91,2% |
| 4 | Phân tích bài toán: bốn bước, mỗi bước một khó khăn | Bốn khối; hàng dưới là việc khóa luận làm ở từng bước |
| 6 | Khoảng trống: mỗi công trình đo ở một thời điểm | Bảng bốn thời điểm, trích dẫn [1] đến [5] |
| 7 | Khoảng trống: độ tin cậy chưa nối với hành động, chưa kiểm khi đáp án chuẩn sai | Bảng hai cột Đã có và Còn thiếu, trích dẫn [6] đến [9] |
| 9 | Chẩn đoán lỗi của mô hình và của bộ đề | Hai cột và bảng tình huống với hành động |
| 10 | Tác tử ba tầng | Sơ đồ ba tầng, màu dịu |
| 11 | Hai lần quyết định | Lưu đồ trước khi nghĩ và sau khi trả lời |
| 13 | Bộ chuẩn và quy trình chấm một lần | Bảng Học, Chọn, Chấm, Dự trữ |
| 14 | Lỗi của mô hình | Biểu đồ cột loại lỗi trên 58 câu sai |
| 15 | Lỗi của đáp án chuẩn | Ảnh câu Hóa có đáp án chuẩn sai |
| 16 | So sánh tín hiệu | Bảng bảy dòng, ba cột |
| 17 | Chuyển lên | Biểu đồ cột nhóm: tác tử, Dò-sau, chọn ngẫu nhiên |
| 18 | Chạy thật: bớt 25–46% token | Bảng hai lần chạy |
| 19 | Giá chuyển lên đổi thì tác tử tự đổi ngưỡng | Hai ô: giá giữ nguyên thì ngang nhau; giá đổi thì tác tử hơn 1,8–4,4 điểm; một dòng ví dụ |
| 20 | Đáp án chuẩn sai tạo kết quả tốt giả | Biểu đồ cột tỉ lệ câu nghi đáp án sai |
| 21 | Năm mô hình, phần lớn kết luận giữ | Bảng AUROC năm mô hình |
| 23 | Bốn kết quả chính | Bốn thẻ: Chẩn đoán lỗi, Tự đánh giá, Hành động, Độ vững |
| 24 | Hạn chế và hướng phát triển | Hai cột |
| 25 | Tài liệu tham khảo | Chín tài liệu [1] đến [9] |

Kết quả đối chiếu: mọi con số trên slide đã được so với khóa luận bản FINAL và với tệp kết quả trong kho mã, và đều khớp. Có sáu chỗ người nghe có thể tự tính ra khác, cần nhớ cách trả lời ở nhóm L của Phần 3:

- Slide 16: hai cột AUROC tính trên hai tập câu khác nhau, 917 câu Chấm và 1.612 câu có đáp án đã sửa.
- Slide 16: 0,832 trừ 0,808 ra 0,024, còn khóa luận ghi 0,025, vì hiệu tính trên số chưa làm tròn.
- Slide 18: 69,4 trừ 66,9 ra 2,5, còn slide ghi 2,6 điểm, cùng lý do làm tròn.
- Slide 16 và 21: bộ gộp của Qwen3-VL-8B-Thinking là 0,832 và 0,816, do khác tập câu và cách học.
- Slide 3, lời nói ở slide 17 và Chương 1: ba cặp độ chính xác của Qwen và Gemini, tính trên các tập câu và phiên bản đáp án khác nhau.
- Slide 21: đoạn văn khóa luận ghi Entropy của GLM 0,739 và của Instruct 0,547, còn bảng slide ghi 0,743 và 0,549, vì slide tính trên 870 câu chung của cả năm mô hình.

## Phần 2. Kịch bản nói

Nguyên tắc khi nói:

- Mỗi slide kết quả chỉ nói một ý và tối đa ba con số. Chi tiết để dành cho hỏi đáp.
- Khi lật slide kết quả, đọc ý của tiêu đề trước, vì tiêu đề là kết luận của slide.
- Dùng thống nhất: "chuyển lên", "Dò-trước", "Dò-sau", "bộ gộp", "Hạn token", "đáp án gốc", "đáp án đã sửa", "độ vững". Đáp án đã sửa trên slide chính là nhãn đã kiểm, hay bộ chuẩn tổng hợp, trong khóa luận.
- Slide không còn chữ kiểm định, Holm, khoảng tin cậy, giả thuyết. Chỉ nói các từ này khi hội đồng hỏi.
- Không nói phần Chấm "chưa từng dùng" hay "chưa từng giải". Nói "không dùng để học hay chọn cấu hình".

Lời nói: 1701 tiếng. Cộng 46 giây ngừng và lật 27 trang, đọc ở 175 tiếng mỗi phút, tốc độ của các lần tập trước, thì dài 10:29. Nói chậm lại 165 tiếng mỗi phút thì dài 11:05; nói nhanh 185 tiếng mỗi phút thì dài 9:58.

| Đồng hồ | Slide | Thời lượng |
|---|---|---|
| 0:00–0:20 | Trang tên đề tài | 20 giây |
| 0:20–0:23 | Slide 1. Mục lục | 3 giây |
| 0:23–0:26 | Slide 2. Chuyển phần | 3 giây |
| 0:26–1:03 | Slide 3. Bối cảnh bài toán | 37 giây |
| 1:03–1:44 | Slide 4. Phân tích bài toán | 40 giây |
| 1:44–1:47 | Slide 5. Chuyển phần | 3 giây |
| 1:47–2:18 | Slide 6. Khoảng trống thứ nhất | 31 giây |
| 2:18–2:52 | Slide 7. Khoảng trống thứ hai và thứ ba | 35 giây |
| 2:52–2:55 | Slide 8. Chuyển phần | 2 giây |
| 2:55–3:27 | Slide 9. Chẩn đoán lỗi | 32 giây |
| 3:27–3:57 | Slide 10. Tác tử ba tầng | 30 giây |
| 3:57–4:28 | Slide 11. Hai lần quyết định | 31 giây |
| 4:28–4:30 | Slide 12. Chuyển phần | 2 giây |
| 4:30–4:52 | Slide 13. Bộ chuẩn | 22 giây |
| 4:52–5:19 | Slide 14. Lỗi của mô hình | 27 giây |
| 5:19–5:50 | Slide 15. Lỗi của đáp án chuẩn | 31 giây |
| 5:50–6:16 | Slide 16. So sánh tín hiệu | 26 giây |
| 6:16–6:44 | Slide 17. Chuyển lên | 27 giây |
| 6:44–7:18 | Slide 18. Chạy thật | 34 giây |
| 7:18–7:59 | Slide 19. Tác tử và quy tắc ngưỡng | 41 giây |
| 7:59–8:34 | Slide 20. Độ vững với nhãn | 35 giây |
| 8:34–9:02 | Slide 21. Năm mô hình | 28 giây |
| 9:02–9:05 | Slide 22. Chuyển phần | 2 giây |
| 9:05–9:43 | Slide 23. Kết luận | 38 giây |
| 9:43–10:18 | Slide 24. Hạn chế và hướng phát triển | 35 giây |
| 10:18–10:22 | Slide 25. Tài liệu tham khảo | 4 giây |
| 10:22–10:29 | Trang cảm ơn | 7 giây |

Mốc kiểm tra: bắt đầu slide 13 lúc 4:30, slide 17 lúc 6:16, slide 23 lúc 9:05. Nếu trễ quá 20 giây ở slide 17, bỏ câu cuối của slide 18 về chỉ Qwen và câu cuối của slide 21 về giải nhiều lần.

## Lời nói từng slide
### Trang tên đề tài, 0:00–0:20
Nói: Em xin kính chào thầy cô trong hội đồng. Em là Hoàng Minh Quyền. Em xin trình bày khóa luận: Nghiên cứu chẩn đoán lỗi và xây dựng tác tử tự đánh giá độ tin cậy cho mô hình suy luận đa phương thức trên đề thi tiếng Việt và tiếng Anh.

### Slide 1. Mục lục, 0:20–0:23
Nói: Bài trình bày gồm năm phần.

### Slide 2. Chuyển phần, 0:23–0:26
Nói: Phần một, phân tích bài toán.

### Slide 3. Bối cảnh bài toán, 0:26–1:03
Nói: Mô hình mở như Qwen3-VL-8B-Thinking giải được đề thi in trong ảnh ngay trên máy, nên đề không phải gửi ra ngoài. Trên 2.548 câu VMMU, Qwen đúng 66,2%, còn Gemini Flash đúng 91,2% nhưng phải gửi đề ra ngoài. Độ chắc chắn Qwen tự báo quá cao: trên 417 câu VMMU của phần Chấm, cứ 10 câu Qwen làm sai thì 9 câu vẫn được gán xác suất trên 99%. Con số này vẫn xếp hạng được phần nào, nhưng không dùng thẳng làm xác suất sai được. Vì vậy cần một ước lượng xác suất sai đáng tin cho từng câu.
Chỉ: ảnh đề bên trái, rồi hai con số.
Số cần nhớ: 66,2% và 91,2% trên 2.548 câu. 9 trên 10 tính trên 417 câu VMMU của phần Chấm. Không nói mô hình không biết câu nào sai.

### Slide 4. Phân tích bài toán, 1:03–1:44
Nói: Em phân tích bài toán theo bốn bước xử lý một câu. Bước một, Qwen giải đề; câu bị chấm sai có thể do mô hình, cũng có thể do đáp án chuẩn, nên khóa luận phân loại lỗi và kiểm đáp án chuẩn. Bước hai, ước lượng xác suất sai khi không có đáp án; khóa luận so các tín hiệu tự đánh giá. Bước ba, chọn hành động khi mỗi lần chuyển lên tốn chi phí; tác tử quyết định khi nào chuyển lên. Bước bốn, đánh giá khi đáp án chuẩn có thể sai; khóa luận thử trên năm mô hình và chấm cả bằng đáp án đã sửa.
Chỉ: bốn khối từ trái sang phải, mỗi khối đọc dòng xám rồi ô xanh nhạt.
Số cần nhớ: Qwen không được huấn luyện lại. Nếu hỏi AUROC: xác suất một câu sai bị xếp rủi ro cao hơn một câu đúng.

### Slide 5. Chuyển phần, 1:44–1:47
Nói: Phần hai, khoảng trống nghiên cứu.

### Slide 6. Khoảng trống thứ nhất, 1:47–2:18
Nói: Tín hiệu tự đánh giá là một con số tính lúc chạy, không cần đáp án, cho biết câu trả lời có thể sai. Các nghiên cứu trước đo ở bốn thời điểm: vừa đọc đề, đang nghĩ, lúc chốt đáp án và sau khi trả lời. Nhưng mỗi nghiên cứu chỉ đo một thời điểm. Câu hỏi còn mở là: trên cùng các câu, với mô hình suy nghĩ dài đọc đề in trong ảnh, thời điểm nào báo câu sai tốt nhất.
Chỉ: bảng bốn thời điểm từ trái sang phải, rồi câu hỏi ở dưới.
Số cần nhớ: [1] Lugoloobi, [2] ReLope, [3] DeepConf, [4] Azaria và Mitchell, [5] Kadavath.

### Slide 7. Khoảng trống thứ hai và thứ ba, 2:18–2:52
Nói: Từ độ tin cậy đến hành động, các nghiên cứu chuyển câu hay từ chối đều dùng một điểm cho một hành động, trong khi Chow cho phép tính ngưỡng từ chi phí. Về đáp án chuẩn, Northcutt và cộng sự chỉ ra trung bình ít nhất 3,3% nhãn kiểm tra của mười bộ dữ liệu phổ biến bị sai. Nhưng phép đo tự đánh giá vẫn coi đáp án chuẩn là đúng. Khóa luận dùng một xác suất sai cho mọi hành động, và chấm bằng cả đáp án gốc lẫn đáp án đã sửa.
Chỉ: cột trái, cột phải, rồi dòng kết luận ở dưới.
Số cần nhớ: [6] FrugalGPT, [7] Geifman và El-Yaniv, [8] Chow, [9] Northcutt.

### Slide 8. Chuyển phần, 2:52–2:55
Nói: Phần ba, phương pháp.

### Slide 9. Chẩn đoán lỗi, 2:55–3:27
Nói: Chẩn đoán tách hai loại lỗi. Với lỗi của mô hình, em bỏ hình, thêm chữ hoặc mô tả hình; đọc đoạn suy nghĩ để gán loại lỗi; và cho mô hình tự sửa, luôn so với giải lại. Với lỗi của đáp án chuẩn, em lọc câu Qwen và Gemini cùng chọn một đáp án khác đáp án chuẩn, giải lại mà không xem đáp án, và nhờ chuyên gia hóa học kiểm câu Hóa. Bảng dưới cho biết mỗi tình huống ứng với hành động nào.
Chỉ: cột trái, cột phải, rồi bảng ở dưới: hàng tình huống, hàng hành động.
Số cần nhớ: Hai mẫu của chuyên gia: 30 câu trong 84 câu Hóa bị kết luận đáp án sai, và 30 câu rút ngẫu nhiên trong 327 câu Hóa.

### Slide 10. Tác tử ba tầng, 3:27–3:57
Nói: Tác tử có ba tầng. Tầng giải bài là Qwen: nghĩ trong số token được cấp rồi chốt đáp án. Tầng giám sát đoán xác suất câu sai: Dò-trước đọc trạng thái bên trong Qwen lúc vừa đọc đề, Dò-sau đọc lúc chốt đáp án, và bộ gộp hợp năm công cụ thành một xác suất sai. Tầng điều khiển cấp token trước khi nghĩ; sau khi trả lời thì giữ, chuyển lên hoặc từ chối. Qwen không được huấn luyện lại.
Chỉ: ba tầng từ dưới lên, rồi mũi tên từ tầng điều khiển xuống tầng giải bài.
Số cần nhớ: Dò-trước và Dò-sau đọc trạng thái ẩn lớp 24.

### Slide 11. Hai lần quyết định, 3:57–4:28
Nói: Mỗi câu có hai lần quyết định. Trước khi nghĩ, tác tử tìm 200 câu cũ giống câu này nhất theo điểm Dò-trước, rồi chọn số token cho lợi nhất. Nếu số token bằng 0 thì chuyển lên ngay; nghĩ hết token mà chưa chốt thì cũng chuyển lên. Sau khi trả lời, nếu xác suất sai vượt ngưỡng thì chuyển lên hoặc từ chối. Ngưỡng tính từ giá chuyển lên, từ số câu được phép chuyển lên, hoặc từ mức sai cho phép.
Chỉ: ô hình thoi bằng 0 và nhánh có sang chuyển lên, rồi hai dòng chữ dưới.

### Slide 12. Chuyển phần, 4:28–4:30
Nói: Phần bốn, thực nghiệm.

### Slide 13. Bộ chuẩn, 4:30–4:52
Nói: Mọi lựa chọn được làm trên phần Học và Chọn, rồi khóa lại. Phần Chấm gồm 917 câu VMMU và EXAMS-V, không câu nào dùng để học hay chọn cấu hình, và chỉ chấm một lần. Tập Dự trữ 697 câu dùng để kiểm lại sau cùng. MMMU-Pro đã dùng khi phát triển, nên chỉ để tham khảo.
Chỉ: cột Chấm của bảng, rồi dòng các bước ở dưới.
Số cần nhớ: Không nói chưa từng giải. Câu đúng là không dùng để học hay chọn cấu hình, lời giải để chấm sinh mới.

### Slide 14. Lỗi của mô hình, 4:52–5:19
Nói: Trước hết là lỗi của mô hình. Trên 58 câu sai, thiếu kiến thức có 24 câu, đọc sai hình có 19 câu. Cho mô hình tự sửa 65 câu sai: chỉ giải lại đã sửa được 15%; cách tốt nhất sửa 31% nhưng chưa chắc hơn giải lại. Câu nghĩ hết 12.000 token chỉ đúng 38% và chiếm gần nửa số câu sai, nên cần dự báo ngay khi đọc đề.
Chỉ: hai thanh đậm, rồi gạch đầu dòng thứ nhất bên phải.
Số cần nhớ: 24 và 19 trên 58 câu sai; 15,4% và 30,8%; 38,1% đúng, 46,6% số câu sai. Nếu hỏi vì sao chưa chắc: mẫu 65 câu nhỏ, và khi so nhiều cách cùng lúc thì chênh lệch này không còn đủ chắc.

### Slide 15. Lỗi của đáp án chuẩn, 5:19–5:50
Nói: Lỗi còn nằm ở đáp án chuẩn. Ở câu Hóa này, Mn từ cộng 7 xuống cộng 2 là bị khử, nhưng đáp án chuẩn chọn bị oxi hóa. Trong các câu nghi đáp án chuẩn sai, VMMU có 15 trên 30 câu sai thật, EXAMS-V có 103 trên 113. Ở môn Hóa, Qwen bị chấm sai 50%; sửa đáp án thì chỉ còn 19%. Một chuyên gia hóa học giải lại độc lập 30 câu, và cả 30 câu đáp án chuẩn đều sai.
Chỉ: câu Hóa bên trái.
Số cần nhớ: 15 trên 30; 103 trên 113, 84 câu là Hóa; 50,3% và 19% ở môn Hóa tập Dự trữ; chuyên gia 30 trên 30; mẫu ngẫu nhiên khoảng 30% câu Hóa sai.

### Slide 16. So sánh tín hiệu, 5:50–6:16
Nói: Tiếp theo là tín hiệu. Hai cột đầu là AUROC: 0,5 là đoán mò, 1 là tách đúng hết câu sai. Theo đáp án gốc, ba cách tốt nhất ngang nhau, quanh 0,75, kể cả xác suất đáp án. Khi đáp án đã sửa, trên 1.612 câu, bộ gộp tốt nhất với 0,832, sau đó là Dò-sau. Nếu chỉ trả lời 70% câu, tỉ lệ sai giảm từ 17,5% xuống 6,7%.
Chỉ: hàng Dò-sau, rồi hàng bộ gộp trên cùng, rồi chữ bên phải.
Số cần nhớ: 0,767 xác suất đáp án, 0,748 bộ gộp, 0,743 Dò-sau trên 917 câu đáp án gốc; 0,832 và 0,808 khi đáp án đã sửa; 17,5% xuống 6,7%. 1.612 câu = 917 câu Chấm, gồm 417 VMMU và 500 EXAMS-V, cộng 695 câu EXAMS-V Dự trữ.

### Slide 17. Chuyển lên, 6:16–6:44
Nói: Sang hành động. Mục tiêu là lấy lại ba phần tư khoảng cách độ chính xác giữa Qwen và Gemini. Hình cho biết mỗi cách phải chuyển lên bao nhiêu phần trăm số câu, thanh càng ngắn càng tốt. Chọn ngẫu nhiên phải chuyển 74 đến 75%. Tác tử chỉ cần 39% câu VMMU và 26% câu EXAMS-V, tức giảm khoảng một nửa đến hai phần ba. Trên MMMU-Pro, tác tử chỉ ngang Dò-sau.
Chỉ: thanh xanh đậm của tác tử, rồi thanh nhạt của chọn ngẫu nhiên.
Số cần nhớ: 39% và 26% so với 74 đến 75%. VMMU: Qwen 77,2%, Gemini 96,4%, mục tiêu 91,6%, theo đáp án đã sửa.

### Slide 18. Chạy thật, 6:44–7:18
Nói: Phần cấp token được chạy thật hai lần. Đối chứng là Hạn token: mọi câu cùng một giới hạn token, và chuyển lên cùng số câu với tác tử. Lần một, trên 400 câu, tác tử bớt 46% token mà độ chính xác vẫn 75,2%. Lần hai, trên 1.126 câu, bớt 25% token nhưng đúng ít hơn 2,6 điểm. Trước khi chạy, em đặt mức cho phép là kém tối đa 5 điểm; cả hai lần đều trong mức này. Nếu để Qwen nghĩ hết, mỗi câu tốn 3.908 token mà chỉ đúng 59,1%.
Chỉ: hai hàng Tác tử, rồi hàng Chỉ Qwen dưới cùng.
Số cần nhớ: bớt 46% và 25%; kém 2,6 điểm, từ 0,669 và 0,694. Nếu hỏi: lần 2 kém thật, không do ngẫu nhiên, trong khoảng 0,3 đến 4,5 điểm, nhưng vẫn trong mức 5 điểm. Lần 2 gồm 196 câu VMMU và 930 câu MMMU-Pro.

### Slide 19. Tác tử và quy tắc ngưỡng, 7:18–7:59
Nói: Slide này so tác tử với quy tắc ngưỡng. Quy tắc ngưỡng dò ngưỡng trên câu đã có đáp án, rồi giữ cố định. Tác tử tính ngưỡng thẳng từ giá chuyển lên, nên không cần đáp án. Giá 0,05 nghĩa là mỗi lần chuyển lên bị trừ 0,05 câu đúng. Khi giá giữ nguyên, hai cách ngang nhau, chênh dưới 0,5 điểm trên 100 câu. Khi giá đổi sau khi đặt ngưỡng, tác tử hơn 1,8 đến 4,4 điểm. Ví dụ, đặt ngưỡng khi giá là 0,05, rồi giá tăng lên 0,3: quy tắc vẫn chuyển lên nhiều như cũ, còn tác tử tự chuyển lên ít lại nên được thêm 4,4 điểm.
Chỉ: hai dòng định nghĩa, ô trái, ô phải, rồi dòng ví dụ.
Số cần nhớ: Giá giữ nguyên: chênh −0,4 đến +0,2 điểm. Giá đổi: +1,8 đến +4,4 điểm. 50 lần chia đôi ngẫu nhiên 1.612 câu, một nửa để dò ngưỡng, nửa kia để đo. Ví dụ 0,05 lên 0,3: tác tử 0,840, quy tắc dò lại ngưỡng 0,837, tức tác tử ngang quy tắc dò lại mà không cần đáp án mới. Câu hỏi chuẩn bị: Hỏi 46, 47, 107, 115.

### Slide 20. Độ vững với nhãn, 7:59–8:34
Nói: Cuối cùng là độ vững. Ở EXAMS-V, câu nghi đáp án chuẩn sai chiếm 32 đến 46% số câu Qwen bị chấm sai, so với 9 đến 11% ở hai bộ kia. Đáp án sai từng tạo một kết quả tốt giả. Cho Dò-sau học thêm 500 câu EXAMS-V, AUROC tăng 0,154; nhưng sửa đáp án thì mức tăng về 0. Lý do là nó học nhận ra câu có đáp án sai, không phải câu Qwen làm sai. Vì vậy mọi kết quả đều chấm bằng cả đáp án gốc và đáp án đã sửa.
Chỉ: hai thanh đậm EXAMS-V, rồi chữ bên phải.
Số cần nhớ: Trên câu Qwen sai thật, hai bản Dò-sau bằng nhau, 0,851. Nhận ra câu đáp án sai: 0,832 so với 0,553. Mức sai đặt 10% bị vượt lên 16,4%, sửa đáp án thì 3,8%.

### Slide 21. Năm mô hình, 8:34–9:02
Nói: Em chạy lại trên bốn mô hình khác, tổng cộng năm mô hình thuộc ba họ. Dò-sau hơn Entropy ở cả năm mô hình; bộ gộp cao nhất ở bốn, trừ bản Instruct. Tác tử chỉ cần chuyển lên 38 đến 56% số câu, so với 75% khi chọn ngẫu nhiên. Với Qwen 8B, bộ gộp báo sai tốt hơn cách giải hai, ba lần rồi so đáp án, mà chỉ tốn 1,26 lần một lời giải.
Chỉ: cột Dò-sau và Bộ gộp tô xanh, rồi gạch đầu dòng thứ hai.
Số cần nhớ: 0,813 so với 0,678 và 0,739 trên 917 câu. Bảng 870 câu, đáp án đã sửa, nên bộ gộp 8B-Thinking là 0,816, khác 0,832 ở slide 16. Nếu hỏi phần nào không giữ: 13 trên 15 so sánh đặt trước giữ được; ở GLM Dò-sau chỉ hơn Entropy 0,015, chưa đủ chắc; ở Instruct bộ gộp kém Dò-sau một chút. Xem Hỏi 76.

### Slide 22. Chuyển phần, 9:02–9:05
Nói: Phần cuối, kết luận.

### Slide 23. Kết luận, 9:05–9:43
Nói: Tóm lại có bốn kết quả. Một, chẩn đoán lỗi: mô hình khó tự sửa lỗi lúc giải; ở EXAMS-V, câu nghi đáp án sai chiếm 32 đến 46% số câu bị chấm sai. Hai, tự đánh giá: khi đáp án đã sửa, bộ gộp báo câu sai tốt nhất, sau đó là Dò-sau. Ba, hành động: số câu phải chuyển lên giảm một nửa đến hai phần ba; khi giá chuyển lên thay đổi, tác tử hơn quy tắc cố định. Bốn, độ vững: phần lớn kết luận giữ trên năm mô hình, và đáp án chuẩn sai từng tạo một kết quả tốt giả.
Chỉ: bốn thẻ, hàng trên từ trái sang phải rồi hàng dưới.

### Slide 24. Hạn chế và hướng phát triển, 9:43–10:18
Nói: Hạn chế lớn nhất là đáp án chuẩn chưa được kiểm hết: mới kiểm ở câu nghi sai, phần lớn bằng trợ lý AI. Cấp token và chuyển lên mới thử riêng, chưa chạy chung trên cùng các câu. Khóa luận mới thử đề trắc nghiệm, và đề mới cần thêm câu có đáp án để học lại. Hướng tiếp theo là kiểm đáp án cùng chuyên gia cho Lý, Sinh, Khoa học; chạy chung cấp token và chuyển lên trên một tập câu mới; và thay Gemini bằng một mô hình mở chạy tại chỗ.
Chỉ: cột hạn chế, rồi cột hướng phát triển.

### Slide 25. Tài liệu tham khảo, 10:18–10:22
Nói: Đây là tài liệu em trích ở phần khoảng trống.

### Trang cảm ơn, 10:22–10:29
Nói: Em xin cảm ơn thầy cô đã lắng nghe, và mong nhận được câu hỏi, góp ý.


## Phần 3. Phản biện: câu hỏi và câu trả lời

Phần này đóng vai một người phản biện đọc kỹ khóa luận, có thể nhờ một AI khác tìm chỗ yếu. Câu hỏi được viết theo giọng chất vấn, dựa trên chính câu chữ và số liệu trong khóa luận. Mỗi câu hỏi có câu trả lời nên dùng, và với câu khó có thêm một câu ngắn để nói khi bị ngắt lời.

Cách trả lời chung:

- Nghe hết câu hỏi, nhắc lại ý chính trong một câu, rồi trả lời bằng con số và số mục.
- Với điểm yếu đã ghi trong khóa luận: thừa nhận trước, rồi nêu phần kết luận vẫn đứng và bằng chứng.
- Với câu chữ viết chưa chính xác: nhận ngay, nói sự thật đúng, rồi nói vì sao kết luận không đổi. Không cãi câu chữ.
- Không hứa điều khóa luận chưa làm. Nói "đây là hướng phát triển".
- Nếu không nhớ số: nói "em xin phép tra Bảng 4.x" thay vì đoán.
- Nói ý trước, thuật ngữ sau. Ví dụ: "chưa đủ chắc" rồi mới nói "p sau hiệu chỉnh Holm là 0,21". Chỉ nói Holm, khoảng tin cậy, kiểm định khi thầy cô hỏi đúng chỗ đó.

Quy đổi chữ trên slide với chữ trong khóa luận:

- Đáp án đã sửa là nhãn đã kiểm, hay bộ chuẩn tổng hợp, trong khóa luận.
- Giá chuyển lên là c_g. Giá 0,3 nghĩa là mỗi lần chuyển lên bị trừ 0,3 câu đúng.
- Cấp token là cấp ngân sách suy nghĩ; số token là ngân sách b.
- Điểm trên slide 19 là hiệu lợi ích nhân 100, tức số câu đúng trên 100 câu sau khi trừ giá chuyển lên.
- Ba giả thuyết của phần chính. Một: bộ gộp hơn Dò-sau. Hai: khi chuyển lên 30% câu VMMU, chọn câu theo xác suất sai tốt hơn chọn ngẫu nhiên. Ba: Dò-sau học thêm 500 câu EXAMS-V cũ thì tốt hơn trên tập Dự trữ.
- Ba so sánh trên năm mô hình khác ba giả thuyết trên: Dò-sau hơn Entropy; bộ gộp không kém Dò-sau quá 0,01; chọn câu theo xác suất sai tốt hơn ngẫu nhiên.

### A. Đề tài, đóng góp và tính mới

Hỏi 1: Phần lớn giả thuyết quan trọng không đạt: bộ gộp không hơn Dò-sau, giải lại tại chỗ không đạt, lặp lại giả thuyết 2 trên tiếng Anh không đạt. Vậy đóng góp thực sự của khóa luận là gì?

Đáp: Em xin nêu bốn kết quả có bằng chứng, đúng bốn thẻ ở slide 23. Một, chẩn đoán: mô hình khó tự sửa lỗi lúc giải, và ở EXAMS-V, 32 đến 46% số câu bị chấm sai là câu nghi đáp án chuẩn sai. Hai, tự đánh giá: khóa luận so bốn họ tín hiệu trên cùng các câu; Dò-sau hơn Entropy ở cả năm mô hình, và khi đáp án đã sửa thì bộ gộp tốt nhất. Ba, hành động: số câu phải chuyển lên giảm 47% trên VMMU và 65% trên EXAMS-V; chạy thật bớt 25 đến 46% token. Bốn, độ vững: đáp án chuẩn sai từng tạo một kết quả tốt giả, và chuyên gia hóa học xác nhận 30 trên 30 câu. Bảng 4.13 cho thấy quy luật chung: kết quả về hành động phần lớn giữ; kết quả đòi tác tử hơn hẳn một tín hiệu mạnh hay một quy tắc tốt thì không giữ. Các kết quả âm được báo cáo đủ vì kế hoạch đã viết trước.

Câu ngắn: Đó là bốn kết quả ở slide 23. Lỗi khó tự sửa và nhiều lỗi do đáp án chuẩn. Tín hiệu được so trên cùng câu. Số câu chuyển lên giảm một nửa đến hai phần ba. Đáp án sai có thể tạo kết quả tốt giả. Kết quả âm cũng được báo cáo.

Hỏi 2: Gọi là "tác tử" nhưng thực chất chỉ là vài hồi quy logistic và một phép tra bảng. Có phải phóng đại?

Đáp: Tác tử ở đây theo nghĩa cổ điển của Russell và Norvig: cảm nhận, lập kế hoạch, hành động và tự kiểm, có công cụ để gọi. Trong mã, `ViEGAAgent.solve` ở `src/thesis/agent.py` dòng 283 gọi lần lượt `sense` đọc Dò-trước, `Planner.plan` chọn số token theo lợi ích kỳ vọng, `think` cho Qwen nghĩ, `Planner.keep` tự kiểm sau khi trả lời và `ask_gemini` để chuyển lên. Mỗi bước dựa trên xác suất đã hiệu chuẩn, không có ngưỡng đặt tay. Em chủ ý không dùng một mô hình ngôn ngữ tự sinh hành động, vì như vậy khó hiệu chuẩn và khó kiểm tra.

Hỏi 3: Lý thuyết từ chối tối ưu của Chow có từ năm 1970, SGR có từ 2017. Khóa luận mới ở đâu?

Đáp: Khóa luận không đề xuất lý thuyết quyết định mới, và Chương 3 dẫn rõ Chow và SGR. Phần mới là tạo ra điểm rủi ro đã hiệu chuẩn cho mô hình đa phương thức suy nghĩ dài, đọc ở hai thời điểm cho hai loại quyết định. Khóa luận đo trên dữ liệu thật xem khung này cho gì. Kết quả ở Mục 4.4.4 đúng như Chow, và slide 19 nói đúng điều này: khi giá chuyển lên giữ nguyên, quy tắc ngưỡng dò trên câu có đáp án ngang tác tử. Tác tử chỉ hơn khi giá đổi sau khi đặt ngưỡng.

Hỏi 4: Azaria và Mitchell, Lugoloobi và cộng sự, ReLope đều đã đọc trạng thái ẩn để đoán đúng sai. Khóa luận khác gì?

Đáp: Có ba điểm khác. Một, các công trình đó đọc ở một thời điểm. Khóa luận đọc ở hai thời điểm: trước khi nghĩ để cấp token, và lúc chốt đáp án để chuyển lên. Lý do là với mô hình suy nghĩ dài, đáp án hình thành qua hàng nghìn token. Ở lớp 24 trên VMMU, AUROC là 0,659 trước khi nghĩ và 0,770 lúc chốt. Hai, khóa luận so bộ dò với các họ tín hiệu khác trên cùng câu. Ba, khóa luận kiểm đáp án chuẩn. Em cũng đã thử bộ dò chú ý trên mọi token theo ý của ReLope; không cách đọc nào thêm được 0,02 AUROC ở cả hai ngôn ngữ.

Hỏi 5: Khác gì DeepConf?

Đáp: DeepConf dùng độ tin cậy từ entropy token để lọc lời giải khi giải nhiều lần. Khóa luận dùng entropy kiểu DeepConf làm mốc so sánh. Trên phần Chấm, entropy đạt AUROC 0,657, Dò-sau 0,743, và AURC của Dò-sau thấp hơn entropy 0,075 [0,044; 0,108].

Hỏi 6: Vì sao chọn Qwen3-VL-8B-Thinking?

Đáp: Đây là mô hình mở có suy nghĩ dài, đọc được tiếng Việt in trong ảnh, và chạy được trên GPU phổ thông sau khi nén khoảng 4 bit. Để tránh kết luận chỉ đúng với một mô hình, quy trình được chạy lại trên bốn mô hình khác thuộc ba họ ở Mục 4.5.2.

Hỏi 7: Bài toán này có thật sự cần? Cứ dùng Gemini cho mọi câu là xong.

Đáp: Gemini đúng hơn nhiều, 95,0% so với 75,8% trên 417 câu VMMU của phần Chấm, nhưng phải gửi đề ra ngoài. Với đề chưa công bố hay bài làm của học sinh, việc gửi ra ngoài có thể không được phép, và còn tốn phí. Tác tử giữ phần lớn câu tại chỗ và chỉ gửi câu đáng ngờ. Nếu hoàn toàn không được gửi, chế độ mức sai cho phép từ chối câu rủi ro và chuyển cho người.

Hỏi 8: Chẩn đoán lỗi và tác tử là hai phần rời nhau, ghép vào một khóa luận cho đủ khối lượng?

Đáp: Chẩn đoán quyết định thiết kế tác tử. Lỗi của mô hình khó tự sửa: chạy lại sửa 15,4%, cách tốt nhất 30,8% nhưng chưa chắc hơn chạy lại, nên hành động hợp lý là chuyển lên nguồn bên ngoài. Lời giải dùng hết 12.000 token chỉ đúng 38,1% và chiếm 63% tổng số token, nên cần dự báo ngay khi đọc đề, đó là Tác tử Kế hoạch. Đáp án chuẩn sai thì phải sửa đáp án trước khi kết luận. Bảng 4.5 ghép mỗi nhóm lỗi với một hành động.

### B. Dữ liệu, chia tập và rò rỉ

Hỏi 9: Khóa luận viết phần Chấm là "câu chưa từng dùng". Nhưng 417 câu VMMU của phần Chấm đã có trong lần chạy đủ 2.548 câu và trong vài phân tích trước khi dựng bộ chuẩn. Đây có phải rò rỉ dữ liệu?

Đáp: Em xin nói đúng sự thật. 417 câu này có đáp án tham lam trong lần chạy đầu trên toàn bộ VMMU; lần đó chỉ lưu đáp án, không lưu lời giải. Chúng cũng có trạng thái trước khi nghĩ và xuất hiện trong vài phân tích khám phá. Vì vậy chữ "chưa từng dùng" là chưa chính xác; câu đúng là "không dùng để học hay chọn cấu hình". Lúc chấm, kết quả tương đương chấm mù vì bốn lý do. Một, Qwen không được huấn luyện lại. Hai, lời giải để chấm được sinh mới bằng lấy mẫu. Ba, bộ dò và bộ gộp học trên 2.293 lời giải có nhãn, trùng 0 câu với 917 câu Chấm; con số này tính lại được bằng mã. Bốn, lớp, công cụ, số token và giả thuyết được chốt trên Học và Chọn, niêm phong cùng mã chấm, và mã chấm từ chối chạy lần hai.

Câu ngắn: Các câu này từng được giải thử, nhưng không câu nào nằm trong dữ liệu học của bộ dò hay bộ gộp, và lời giải để chấm được sinh mới. Em sẽ sửa chữ "chưa từng dùng" thành "không dùng để học hay chọn cấu hình".

Hỏi 10: Nếu 417 câu VMMU từng được giải mà vẫn được chấm, sao không dùng luôn 500 câu MMMU-Pro làm phần Chấm chính?

Đáp: Mức tiếp xúc khác nhau. 500 câu MMMU-Pro có lời giải đầy đủ kèm đoạn suy nghĩ, nằm trong tập 1.330 câu dùng để so nhiều phương pháp trong lúc phát triển, và 488 câu còn có trong các lần lấy mẫu sau. Tức là chúng đã ảnh hưởng đến việc chọn phương pháp. 417 câu VMMU chỉ có đáp án của lần chạy đầu, không có lời giải và không có trạng thái lúc chốt đáp án. Quy tắc này được viết trước khi chấm trong tài liệu dựng bộ chuẩn, nên MMMU-Pro chỉ để tham khảo.

Hỏi 11: 488 câu MMMU-Pro của phần Chấm nằm trong bộ nhớ của tác tử. Kết quả MMMU-Pro có bị thổi phồng?

Đáp: Có thể, và đó là lý do MMMU-Pro chỉ để tham khảo, như slide 13 ghi. Thực tế MMMU-Pro lại là nơi kết quả kém nhất: NLL không hơn chọn ngẫu nhiên, +0,002; mức sai cho phép 20% và 30% bị vượt; và slide 17 ghi tác tử chỉ ngang việc chọn câu theo Dò-sau. Bộ dò và bộ gộp dùng ở Bảng 4.6 không học câu nào của 500 câu này.

Hỏi 12: Slide 3 ghi Qwen đúng 66,2%, Chương 1 ghi 75,8%. Số nào đúng?

Đáp: Cả hai đúng, trên hai tập khác nhau. 66,2% là lần chạy đầu trên toàn bộ 2.548 câu VMMU, Gemini 91,2%. 75,8% là trên 417 câu VMMU của phần Chấm, Gemini 95,0%. Phần Chấm có ít câu sai hơn phần Học, 24% so với 33%. Riêng trên 417 câu này, lần chạy đầu cho 77,7%; khác 75,8% vì sinh lời giải không tất định.

Hỏi 13: Bộ nhớ của tác tử có 1.496 lời giải, còn bộ dò học trên 1.251 lời giải. Cộng lại nhiều hơn phần Học và Chọn. Dữ liệu đó từ đâu ra, có vi phạm quy tắc chấm?

Đáp: Các thí nghiệm cấp token được làm trước khi dựng bộ chuẩn, với kế hoạch, tập học và tập thử riêng, mỗi giả thuyết chấm một lần. Bộ dò trước khi nghĩ học trên 1.251 lời giải tham lam. Bộ nhớ gồm 1.496 lời giải lấy mẫu từ ba lần chạy 130, 240 và 1.126 câu. Bộ chuẩn dựng sau, và không câu nào của 1.251 lời giải, 1.496 lời giải bộ nhớ hay 1.126 câu thử nằm trong 917 câu Chấm chính hay 695 câu Dự trữ. Trùng lặp chỉ có với 500 câu MMMU-Pro, đúng lý do nó là cột phụ.

Hỏi 14: Mục 4.4.3 viết bộ nhớ "không chứa câu nào của tập thử". Nhưng 1.496 lời giải gồm cả 1.126 câu thử?

Đáp: Câu chữ đó chưa chính xác, em xin nhận. Đúng là: ở lần chạy 1 và khi mô phỏng, câu đang giải bị loại khỏi bộ nhớ của chính nó, nhưng giá V và R được chọn trên bộ nhớ có chứa lời giải cũ của các câu thử. Điểm yếu này đã được ghi trong kế hoạch lần 2, và lần 2 sửa bằng học chéo hai nửa. 1.126 câu chia đôi 563 và 563; nửa này dùng bộ nhớ và giá dựng từ 933 lời giải không chứa câu nào của nửa đó. Lần 2 vẫn bớt 25% token và nằm trong mức kém tối đa 5 điểm đặt trước.

Câu ngắn: Lần 1 chỉ loại chính câu đang giải; lần 2 học chéo hai nửa để không câu nào dùng dữ liệu của chính nó.

Hỏi 15: V và R ở đâu ra? Tác tử phải "sạch" mà lại có hai con số được chọn?

Đáp: V là giá trị một câu đúng và R là giá một lượt chuyển lên, cùng tính bằng token suy nghĩ. Chúng được chọn bằng hàm `calibrate` trong `agent.py` theo luật viết trước. Hàm thử lưới 5 giá trị V và 9 giá trị R, phát lại tác tử trên bộ nhớ với cách bỏ một câu ra. Nó giữ các cặp có tỉ lệ chuyển lên 25% cộng trừ 2 điểm và độ chính xác không thua Hạn token, rồi lấy cặp ít token nhất. Chỉ dùng bộ nhớ, không dùng câu thử. Bộ nhớ thực chất là dữ liệu học của một phương pháp láng giềng gần nhất, và nó được đóng băng trước khi chạy.

Hỏi 16: Đổi mô hình hay đổi bộ đề thì V, R và bộ nhớ có dùng lại được?

Đáp: Không dùng nguyên được. Với mô hình mới, cần giải một tập học có đáp án, học lại hai bộ dò và dựng bộ nhớ mới. Slide 24 cũng ghi đề mới cần thêm câu có đáp án để học lại. V và R chọn lại bằng cùng luật. Với bộ đề mới cùng mô hình, bộ dò vẫn chạy nhưng nên có nhãn của chính bộ đề, vì chỉ học trên MMMU-Pro thì Dò-sau chỉ đạt 0,752 trên VMMU. Quy trình giữ nguyên, chỉ dữ liệu thay đổi.

Hỏi 17: 930 câu MMMU-Pro ở Mục 4.4.3 được ghi là "chưa từng được chạy". Nhưng tập 1.330 câu giữ riêng đã có lời giải tham lam?

Đáp: Đúng, em xin chỉnh: 930 câu này chưa từng được chạy bằng cấu hình lấy mẫu của tác tử và không nằm trong dữ liệu học của bộ dò hay bộ nhớ. Chúng có lời giải tham lam trong tập giữ riêng 1.330 câu, chỉ dùng để đo.

Hỏi 18: Bộ chuẩn không cân bằng: Lái xe chỉ ở phần Chấm, chiếm 28% số câu VMMU; tỉ lệ sai 33%, 29% và 24% ở ba phần. Kết quả có lệch?

Đáp: Khóa luận ghi rõ hạn chế này ở Mục 4.1. Độ lệch làm kết quả bất lợi hơn chứ không lạc quan: Lái xe không có trong phần Học, nên trên 118 câu Lái xe Dò-sau chỉ đạt 0,661. Chia theo mã đề là để các câu cùng một đề không rơi vào hai phần. Học chéo theo đề và theo câu cho AUROC gần nhau, 0,770 và 0,750.

Hỏi 19: 917 câu có đủ lớn? Nhiều khoảng tin cậy rất rộng.

Đáp: Với tỉ lệ sai 24 đến 29%, phần Chấm có khoảng 245 câu sai. Như vậy đủ để thấy khác biệt lớn như Dò-sau hơn entropy, nhưng không đủ cho khác biệt nhỏ như bộ gộp so với Dò-sau. Vì vậy "không đạt" ở đây nghĩa là chưa đủ chắc, không phải chắc chắn là không có khác biệt.

Hỏi 20: Tập Dự trữ 697 câu nhưng chỉ đo 695?

Đáp: 2 câu không có dấu mở đáp án nên không đọc được trạng thái lúc chốt. Tính cả 2 câu theo trường hợp xấu nhất thì kết luận không đổi.

Hỏi 21: Tập Dự trữ học trên cả 500 câu EXAMS-V của phần Chấm. Thế có phải dùng lại phần Chấm?

Đáp: Đó là kế hoạch viết trước: sau khi chấm phần Chấm một lần, công cụ học trên Học, Chọn và Chấm, tổng 3.710 câu có nhãn, rồi đo một lần trên 697 câu EXAMS-V chưa dùng. Phần Chấm không được chấm lại; nó chỉ trở thành dữ liệu học cho tập Dự trữ.

Hỏi 22: Sinh lời giải ngẫu nhiên, chạy lại thì 15% câu đổi kết quả. Kết quả có tái lập được?

Đáp: Mọi lời giải, hạt ngẫu nhiên và kết quả từng câu được lưu trong kho mã. Mọi phương pháp được so trên cùng lời giải đã lưu, nên phép so không bị dao động sinh lời giải. Ở phần chẩn đoán, mọi cách sửa được so với một lần chạy lại và dùng McNemar ghép cặp. Notebook kiểm tra tính lại các con số từ kết quả đã lưu.

Hỏi 23: Dùng chung câu lệnh tiếng Việt cho cả đề tiếng Anh có làm Qwen kém đi?

Đáp: Trên MMMU-Pro, đổi sang câu lệnh tiếng Anh cho 57,0% so với 55,0%, chênh không đủ chắc, p = 0,40.

### C. Chẩn đoán lỗi

Hỏi 24: Phân bố loại lỗi chỉ dựa trên 58 câu. Mẫu quá nhỏ để kết luận.

Đáp: Em đồng ý, và khóa luận ghi phân bố này chỉ cho thấy xu hướng: thiếu kiến thức 24 câu và đọc sai hình 19 câu, gần bằng nhau. Các kết luận dùng cho thiết kế tác tử dựa trên phép thử nhiều câu hơn. Đó là 648 lời giải nghĩ hết 12.000 token trên 2.548 câu, 544 câu thử tự mô tả ảnh, và thí nghiệm bỏ hình trên 210 câu.

Hỏi 25: Nhãn loại lỗi do một mô hình ngôn ngữ đề xuất. Có người gán thứ hai và hệ số đồng thuận không?

Đáp: Không có người gán thứ hai, em xin nhận đây là hạn chế. Tác giả duyệt lại toàn bộ 100 câu, đồng ý 97 câu, 3 câu chưa chắc, và loại 42 câu khỏi phân tích chính, trong đó 20 câu không đủ căn cứ. Các kết luận về cách sửa không phụ thuộc nhãn loại lỗi, vì chúng đo bằng việc câu sai có thành đúng theo đáp án hay không.

Hỏi 26: Tự đọc chữ sửa được 30,8%, gấp đôi chạy lại. Sao lại kết luận không hiệu quả?

Đáp: Khóa luận nói "chưa tốt hơn rõ rệt", không nói vô dụng; slide 14 ghi "chưa chắc hơn giải lại". So riêng với chạy lại thì p = 0,041. Nhưng em thử năm cách sửa cùng lúc, nên phải chỉnh cho việc so nhiều lần, gọi là hiệu chỉnh Holm; sau đó p = 0,21, tức chưa đủ chắc. Với 65 câu, cũng chưa loại trừ được một tác dụng vừa phải. Thử trên 544 câu nghĩ hết token, tự mô tả ảnh đúng 39,2%, không hơn chạy lại 41,4%.

Câu ngắn: Có vẻ hơn, nhưng mẫu 65 câu và năm cách so cùng lúc nên chưa đủ chắc.

Hỏi 27: Cách sửa khớp loại lỗi sửa 11 trên 30 câu, không khớp sửa 29 trên 90 câu. Vậy chẩn đoán loại lỗi vô ích?

Đáp: Chẩn đoán loại lỗi chưa giúp chọn cách sửa tốt hơn, khoảng 37% so với 32%. Giá trị của chẩn đoán nằm ở chỗ khác: nó cho thấy lỗi chủ yếu cần thông tin bên ngoài, và có nhóm lỗi do đáp án chuẩn. Kết quả cùng hướng với Huang và cộng sự: mô hình khó tự sửa khi không có phản hồi bên ngoài.

Hỏi 28: Thay hình bằng mô tả bằng lời làm độ chính xác tăng lên 71,0%. Sao không đưa bước mô tả hình vào tác tử?

Đáp: Mô tả đó do người làm, nên mang thông tin từ bên ngoài. Khi chính mô hình tự mô tả ảnh rồi giải lại, trên 544 câu chỉ đúng 39,2% so với 41,4% của chạy lại. Tức là thông tin phải đến từ nguồn mạnh hơn, khớp với hành động chuyển lên.

Hỏi 29: Lời giải nghĩ hết token là vòng lặp. Sao không dừng sớm khi thấy lặp?

Đáp: Đã thử và báo cáo. Dừng sớm bằng tín hiệu giữa lời giải trên 1.330 câu MMMU-Pro không đạt cả ba giả thuyết. Ở mốc 1.024 token, bộ dò đạt 0,716 so với 0,685 của đối chứng, chưa đủ chắc, p sau hiệu chỉnh Holm 0,21. Ngược lại, dự báo không hội tụ ngay khi đọc đề đạt AUROC 0,836 đến 0,921 ở sáu bối cảnh, nên tác tử quyết định số token trước khi nghĩ.

Hỏi 30: Cho nghĩ gấp đôi số token có giúp không?

Đáp: Trên 55 câu nghĩ hết token, tăng lên 24.000 token chỉ đổi độ chính xác từ 29,1% lên 30,9%, vì 8 câu được sửa nhưng 7 câu khác từ đúng thành sai.

### D. Tín hiệu, bộ dò và bộ gộp

Hỏi 31: Slide 3 nói 9 trên 10 câu sai vẫn chắc trên 99%. Nhưng Bảng 4.6 cho thấy xác suất đáp án ngang Dò-sau trên VMMU và EXAMS-V. Hai điều này mâu thuẫn?

Đáp: Không mâu thuẫn, vì đo hai thứ khác nhau. 9 trên 10 nói về giá trị: con số quá cao nên không dùng thẳng làm xác suất sai được. AUROC nói về thứ tự: xác suất đáp án vẫn xếp câu khá tốt. Theo đáp án gốc, hiệu xác suất đáp án trừ Dò-sau là +0,024 [−0,019; +0,064] trên phần Chấm, tức ngang nhau. Nhưng Dò-sau hơn rõ trên MMMU-Pro, 0,095, và khi đáp án đã sửa, 0,118. Trên 1.612 câu với đáp án đã sửa, khi chỉ trả lời 70% câu tự tin nhất, tỉ lệ sai là 12,4% với xác suất đáp án, 7,9% với Dò-sau và 6,7% với bộ gộp.

Hỏi 32: Nếu một tín hiệu miễn phí ngang Dò-sau thì bộ dò còn cần làm gì?

Đáp: Em thừa nhận trên hai bộ chính theo đáp án gốc, xác suất đáp án đã gần bằng. Bộ dò vẫn cần vì ba lý do. Một, nó ổn định hơn qua bộ đề và phiên bản đáp án. Hai, Dò-trước là tín hiệu duy nhất có trước khi nghĩ để cấp token. Ba, bộ gộp cho xác suất đã hiệu chuẩn, ECE 0,043, cần cho tính lợi ích kỳ vọng. Khóa luận ghi kết quả này là khám phá.

Hỏi 33: Xác suất đáp án được thêm sau khi chấm. Đó có phải đặt giả thuyết sau khi thấy kết quả?

Đáp: Đúng là thêm sau, nên nó được ghi là khám phá và không dùng để kiểm giả thuyết. Em thêm vì đây là câu hỏi tự nhiên của người đọc, và kết quả bất lợi cho khóa luận vẫn được báo cáo.

Hỏi 34: Giả thuyết 1, bộ gộp hơn Dò-sau, không đạt với pHolm = 0,93. Vậy bộ gộp năm công cụ là thừa?

Đáp: Theo đáp án gốc, bộ gộp ngang Dò-sau, AURC cao hơn 0,0118 [−0,0032; +0,0302]. Lý do là các công cụ trùng thông tin, tương quan hạng 0,44 đến 0,73. Bộ gộp vẫn có ích ở ba chỗ. Một, hơn Dò-sau khi đáp án đã sửa, +0,025, đúng như tiêu đề slide 16. Hai, chuyển sang bộ đề khác tốt hơn, 0,816 và 0,814 so với 0,810 và 0,752. Ba, cao nhất ở bốn trong năm mô hình. Chi phí thêm gần như bằng 0 vì các công cụ dùng chung một lượt đọc lại. Nếu chỉ cần xếp hạng trên một bộ đề quen, Dò-sau là đủ.

Hỏi 35: Tiêu đề slide 16 dựa trên đáp án đã sửa, mà cách sửa thiên về phía có lợi cho Qwen.

Đáp: Đúng, khóa luận ghi điều này ở Mục 4.3.1: chỉ những câu Qwen và Gemini cùng chọn một đáp án khác đáp án chuẩn mới được sửa, nên một phần mức tăng lên 0,832 đến từ cách chọn câu. Vì vậy tiêu đề slide 16 chỉ nói về đáp án đã sửa, và dòng bên phải ghi rõ theo đáp án gốc ba cách ngang nhau. Khóa luận không nói bộ gộp hơn Dò-sau theo đáp án gốc. Ngoài đáp án đã sửa, bộ gộp còn chuyển sang bộ đề khác tốt hơn và cao nhất ở bốn trong năm mô hình.

Câu ngắn: Tiêu đề chỉ nói về đáp án đã sửa; theo đáp án gốc em ghi là ngang nhau.

Hỏi 36: Dò-sau đạt 0,848 trên Dự trữ nhưng chỉ 0,743 trên phần Chấm. Có quá khớp hay rò rỉ?

Đáp: Mục 4.5.1 giải thích mức chênh: 500 câu EXAMS-V cũ mang đáp án sai cùng kiểu đã dạy bộ dò nhận ra dạng đề có đáp án sai. Bộ dò có EXAMS-V cũ nhận ra câu nghi đáp án sai với AUROC 0,832, bộ dò không có chỉ 0,553; còn với câu Qwen sai thật, cả hai cùng 0,851. Không phải do câu trùng: chỉ 7 câu Dự trữ, tức 1%, có câu cùng đề trong 500 câu cũ. Khi sửa đáp án theo quy tắc thay thế, tức coi câu nghi đáp án chuẩn sai là Qwen đúng, lợi thế về +0,000. Đây chính là kết quả tốt giả ở slide 20. Khóa luận không dùng 0,85 làm kết quả chính.

Hỏi 37: AUROC 0,75 là thấp. Dùng thực tế được không?

Đáp: AUROC không phải mục tiêu cuối; lợi ích của hành động mới là. Khi được chuyển lên 30% số câu, bộ gộp bắt 73% số câu sai và Dò-sau bắt 68%, so với 30% khi chọn ngẫu nhiên. Số câu phải chuyển lên để thu hẹp ba phần tư khoảng cách tới Gemini giảm một nửa đến hai phần ba.

Hỏi 38: Vì sao lớp 24, trong khi lớp 22 cao nhất?

Đáp: Lớp được chọn bằng luật viết trước, chỉ trên phần Học. Trạng thái lớp 22 chỉ được đọc cho một phần dữ liệu, muốn dùng phải đọc lại toàn bộ. Lớp 24 thấp hơn lớp 22 là 0,006 trên MMMU-Pro và 0,020 trên VMMU. Khi chọn lớp trên một nửa số đề, lặp 200 lần, lớp 22 thắng 124 lần, tức chưa chắc ổn định. Trên phần Chọn, lớp 24 hơn lớp 16 đăng ký trước +0,012. Ở năm mô hình, dùng lớp tốt nhất chỉ thêm +0,007 cho GLM và +0,000 cho Ministral.

Hỏi 39: Vì sao dùng hồi quy logistic, không dùng mạng nơ-ron hay tinh chỉnh mô hình?

Đáp: Dữ liệu có nhãn chỉ vài nghìn lời giải, còn vectơ có 4.096 chiều. Mô hình tuyến tính ít tham số, ít quá khớp, dễ hiệu chuẩn và nhanh, theo cách của Alain và Bengio. Em đã thử các cách đọc phức tạp hơn, gồm bộ dò chú ý trên mọi token, nhưng không thêm được 0,02 AUROC. Tinh chỉnh Qwen sẽ thay đổi chính mô hình giải, tốn GPU và cần nhiều nhãn hơn, trái với mục tiêu giữ nguyên mô hình.

Hỏi 40: Bộ dò cần nhãn của chính bộ đề mới. Vậy khả năng tổng quát kém?

Đáp: Em xin nhận, khóa luận ghi ở Mục 4.3.2 và Chương 5. Chỉ học trên MMMU-Pro thì đạt 0,752 trên VMMU; Lái xe chưa có trong phần Học thì chỉ 0,661. Đường học cho thấy AUROC tăng từ 0,732 với 112 lời giải lên 0,780 với 2.293 lời giải, nên vài trăm nhãn của bộ đề mới đã có ích. Bộ gộp chuyển tốt hơn, 0,814 đến 0,816.

Hỏi 41: Dò-trước chỉ đạt 0,661 trên phần Chấm. Dựa vào nó để cấp token có hợp lý?

Đáp: 0,661 là khi Dò-trước đoán câu trả lời sai. Để cấp token, tác tử cần biết lời giải có hội tụ không, và dự báo không hội tụ trước khi nghĩ đạt AUROC 0,836 đến 0,921 ở sáu bối cảnh. Tác tử dùng cả hai điểm, khả năng không hội tụ và khả năng sai, để tìm 200 câu cũ gần nhất.

Hỏi 42: Bộ dò học trên trạng thái của bản 4 bit hay bản đầy đủ? Hai bản khác nhau có làm lệch?

Đáp: Lời giải sinh bằng bản nén, còn trạng thái lúc chốt được đọc lại bằng bản đầy đủ fp16 để mọi công cụ dùng cùng một bản. Đã kiểm bộ dò trên trạng thái 4 bit không kém bản fp16, đạt cả ba so sánh đặt trước trên 930 và 196 câu. Ở lần chạy thật thứ 2, trạng thái trước khi nghĩ được đọc ngay trong máy chủ bằng bản vá llama.cpp.

Hỏi 43: Tự chấm là gì, có phải gọi thêm một mô hình?

Đáp: Tự chấm hỏi lại chính Qwen xem đáp án vừa chốt đúng hay sai, rồi đọc xác suất mô hình trả lời "đúng". Nó chạy trong cùng lượt đọc lại, không gọi mô hình khác. AUROC là 0,735 theo đáp án gốc và 0,780 khi đáp án đã sửa.

Hỏi 44: Số token và entropy rất kém trên EXAMS-V. Phải chăng các tín hiệu này vốn vô dụng?

Đáp: Phần lớn mức giảm do đáp án chuẩn sai. Trên phần Chấm, AUROC của số token giảm từ 0,662 trên VMMU xuống 0,523 trên EXAMS-V; khi sửa đáp án, AUROC của số token tăng lên khoảng 0,73. Đó là lý do khóa luận nhấn mạnh phải kiểm đáp án chuẩn trước khi so tín hiệu.

Hỏi 45: So đáp án Qwen với Gemini là tín hiệu mạnh nhất, sao không dùng?

Đáp: Khóa luận có đo: một mình nó đạt AUROC 0,891 trên phần Chọn. Nhưng muốn có tín hiệu này thì phải gửi mọi câu ra ngoài, trái với mục tiêu. Gemini vì vậy chỉ là hành động chuyển lên, không phải tín hiệu tự đánh giá.

### E. Tác tử, quyết định và quy tắc ngưỡng

Trên slide, chi phí chuyển lên được gọi là giá chuyển lên. Khi trả lời, dùng chữ giá chuyển lên.

Hỏi 46: Slide 19 ghi khi giá giữ nguyên thì quy tắc ngưỡng ngang tác tử. Vậy tác tử để làm gì?

Đáp: Điều này đúng như lý thuyết của Chow, và khóa luận báo cáo thẳng. Lợi thế của tác tử nằm ở ba chỗ. Một, khi giá đổi sau khi đặt ngưỡng, quy tắc giữ ngưỡng cũ thua 1,8 đến 4,4 điểm trên 100 câu, còn tác tử chỉ cần biết giá mới. Hai, một xác suất sai dùng chung cho cấp token, chuyển lên và từ chối. Ba, cấp token theo từng câu: trên 196 câu VMMU, tác tử dùng 36,8% token so với 49,9% của quy tắc Kết hợp khi mô phỏng.

Câu ngắn: Giá giữ nguyên thì ngang, đúng lý thuyết. Giá đổi thì tác tử hơn, vì nó không cần câu có đáp án để đặt lại ngưỡng.

Hỏi 47: Thí nghiệm đổi chi phí có thiên vị tác tử? Quy tắc ngưỡng chỉ cần dò lại là xong.

Đáp: Quy tắc được dò tối ưu trên câu có đáp án ở giá lúc đặt ngưỡng, nên là đối chứng mạnh nhất có thể. Khi được dò lại ở giá mới, quy tắc ngang tác tử, chênh không quá 0,005, tức dưới nửa điểm trên 100 câu. Ví dụ giá từ 0,05 lên 0,3: quy tắc giữ ngưỡng cũ được 0,797, quy tắc dò lại 0,837, tác tử 0,840. Điểm mấu chốt là dò lại cần câu có đáp án mới, còn tác tử chỉ cần một con số giá. Slide 19 ghi "không cần dò lại ngưỡng" là ý này. Thí nghiệm được ghi là khám phá vì đáp án của bộ chuẩn đã mở.

Hỏi 48: Khóa luận viết ở chi phí 0,1 tác tử kém 0,004 "ở mọi lần chia". Chạy lại có đúng không?

Đáp: Em đã chạy lại cùng hạt giống: tác tử kém ở 48 trong 50 lần chia, hai lần còn lại hơn tối đa 0,0019. Chữ "mọi" là sai, em xin sửa thành "48 trong 50 lần chia". Kết luận không đổi: ở cùng chi phí, hai cách chênh rất nhỏ.

Hỏi 49: Vì sao khi giá giữ nguyên tác tử lại hơi kém quy tắc ở giá 0,05 và 0,1?

Đáp: Quy tắc được dò thẳng trên câu có đáp án để tối đa lợi ích ở đúng giá đó. Tác tử suy ngưỡng từ xác suất đã hiệu chuẩn, nên chịu sai số hiệu chuẩn. Mức kém 0,004 tương đương 0,4 câu đúng trên 100 câu; ở giá 0,2 và 0,3 tác tử lại hơn chút ít. Slide 19 gộp lại là chênh dưới 0,5 điểm.

Hỏi 50: Giá chuyển lên, c_g, vẫn do người đặt. Vậy khác gì đặt ngưỡng bằng tay?

Đáp: c_g là thông số nghiệp vụ, không phải siêu tham số: giá một lượt chuyển lên tính bằng phần của một câu đúng, gồm phí, độ trễ hay rủi ro riêng tư. Người vận hành biết giá mà không cần câu có đáp án. c_g = 0,3 nghĩa là một lượt chuyển lên tốn bằng 0,3 câu đúng. Ngưỡng được suy ra là ĝ + c_g. Quy tắc ngưỡng cũng cần biết giá, và còn cần câu có đáp án để dò.

Hỏi 51: ĝ, xác suất Gemini sai, ước lượng từ đáp án gốc có thể sai. Tác tử có bị lệch?

Đáp: Có thể. Rủi ro chính là đáp án gốc sai làm ĝ cao giả, khiến tác tử bớt chuyển lên ở các câu đó. ĝ chỉ dùng trong chế độ theo giá, tính một lần trên dữ liệu học theo 10 nhóm của p̂, và thường chỉ vài phần trăm. Khi chạy không cần gửi câu cho Gemini để tính ĝ.

Hỏi 52: Ba chế độ theo giá, theo số câu được chuyển lên và theo mức sai cho phép có mâu thuẫn không?

Đáp: Mỗi triển khai chọn một chế độ theo ràng buộc của mình. Biết giá thì dùng chế độ theo giá. Giới hạn số lần gọi thì chỉ cho chuyển lên k% số câu. Không được gửi ra ngoài thì dùng mức sai cho phép α, từ chối và chuyển cho người. Cả ba dùng chung một p̂.

Hỏi 53: Bảo đảm mức sai bị vượt trong ba trường hợp. Vậy chữ "bảo đảm" có ý nghĩa gì?

Đáp: Bảo đảm chỉ đúng khi câu mới cùng phân bố với tập hiệu chuẩn và nhãn đúng. Nó giữ trên VMMU ở mọi lần chấm và trên EXAMS-V khi đáp án đã sửa. Nó bị vượt khi đáp án chuẩn sai, khi dữ liệu học không có EXAMS-V, và trên MMMU-Pro ở mức 20% và 30%. Khóa luận dùng các trường hợp vượt để chỉ ra điều kiện của bảo đảm, và đề xuất chấm tay một mẫu của bộ đề mới để đặt lại ngưỡng.

Hỏi 54: Khóa luận không chia δ cho số ngưỡng đã thử như SGR. Vậy bảo đảm không còn hợp lệ về mặt thống kê?

Đáp: Đúng, và Mục 3.5.2 ghi rõ 1 − δ chỉ là mức danh nghĩa, tức chưa chắc đúng như lý thuyết. Vì vậy khóa luận không dựa vào mức tin cậy lý thuyết, mà đo sai thực tế trên tập chấm ở Bảng 4.8. Dùng đúng thủ tục chia δ của SGR là một sửa đổi đơn giản, đổi lại ngưỡng chặt hơn và giữ ít câu hơn.

Hỏi 55: Ở Ministral, mức 10% chỉ giữ 2% số câu và sai 11,8%. Bảo đảm vô dụng?

Đáp: Ministral sai một nửa số câu, nên muốn sai không quá 10% thì phải từ chối gần hết; đó là hành vi đúng. 11,8% đo trên rất ít câu nên dao động lớn. Ở bốn mô hình còn lại, sai thực tế nằm dưới mức cho phép ở cả ba mức.

Hỏi 56: Kiến trúc giải bài, giám sát và điều khiển thể hiện ở đâu trong mã?

Đáp: Ở `src/thesis/agent.py`. Hàm `ViEGAAgent.solve` dòng 283 là vòng lặp một câu. Tầng giám sát là `tools.sense` đọc hai điểm Dò-trước, và `PostCheck` dòng 132 tự kiểm sau khi trả lời. Tầng điều khiển là `Planner.plan` dòng 165, tính lợi ích kỳ vọng trên 200 câu gần nhất trong `Memory` dòng 91, và `Planner.keep` dòng 186. Tầng giải bài là `tools.think`, cho Qwen nghĩ trong số token được cấp. `Tools` ở dòng 256 là một giao thức, nên cùng tác tử chạy được với máy chủ thật hoặc với nhật ký. Notebook kiểm tra phát lại 1.126 trên 1.126 quyết định trùng nhật ký.

Hỏi 57: Giải lại tại chỗ không đạt cả hai giả thuyết, quy tắc ba vùng còn có lợi ích cao hơn. Vì sao vẫn trình bày?

Đáp: Vì kế hoạch đã viết trước, kết quả âm phải được báo cáo. Hiệu trung bình là −0,003 nhưng có thể kém tới 0,006, vượt mức cho phép 0,005. So sánh thứ hai có p = 0,041 nhưng sau khi chỉnh cho việc so nhiều lần thì không còn đủ chắc. Khóa luận còn ghi một thiếu sót của kế hoạch: chi phí chuyển lên và chi phí riêng tư chỉ vào lợi ích dưới dạng tổng, nên nhiều ô của lưới trùng nhau.

Hỏi 58: Ngưỡng có phải lúc nào cũng suy ra từ chi phí?

Đáp: Không, chỉ chế độ theo giá suy ngưỡng từ c_g. Chế độ theo số câu lấy ngưỡng từ số câu được phép chuyển lên, chế độ mức sai lấy ngưỡng từ α bằng cận Clopper–Pearson. Slide 11 chỉ ghi "xác suất sai vượt ngưỡng" cho gọn; lời nói ở slide 11 và Thuật toán 3.2 nêu đủ ba nguồn.

Hỏi 59: Một quy tắc đơn giản chuyển lên k% câu có Dò-sau cao nhất đã đạt gần như tác tử?

Đáp: Đúng, khóa luận ghi ở đầu Mục 4.4.4, và slide 17 vẽ cả thanh Dò-sau: quy tắc đó cần 44% câu VMMU và 28% câu EXAMS-V, so với 39% và 26% của tác tử. Phần lớn lợi ích đến từ chính tín hiệu tự đánh giá.

### F. Chạy thật và cấp token

Hỏi 60: Lần chạy 2 thấp hơn 2,6 điểm và có ý nghĩa thống kê. Sao vẫn nói đạt?

Đáp: Mức đặt trước khi chạy là không kém quá 5 điểm. Lần 2 kém thật, không phải do ngẫu nhiên: mức kém nằm trong khoảng 0,3 đến 4,5 điểm, nhưng vẫn dưới 5 điểm. Vì vậy slide 18 ghi thẳng lần 2 đúng ít hơn 2,6 điểm, và khóa luận không nói tác tử giữ nguyên độ chính xác ở lần 2. Phân tích sau khi chấm tách mức chênh thành −2,1 điểm do lời giải mới và −0,6 điểm do Gemini được gọi thật. Khi phát lại đúng các quyết định trên lời giải đã lưu, tác tử đúng 69,3% so với 69,4% của Hạn token.

Câu ngắn: Lần 2 kém thật 2,6 điểm, vẫn trong mức 5 điểm đặt trước; phần lớn mức chênh đến từ lời giải sinh mới.

Hỏi 61: Mức 5 điểm quá rộng. Ai chấp nhận mất 5 điểm?

Đáp: Mức này được chọn trước khi chạy, dựa trên sai số chuẩn khoảng 1,9 điểm giữa hai lần lấy mẫu của cùng một tác tử trên 400 câu. Mức hẹp hơn cần nhiều câu hơn mức có thể chạy. Thực tế mức chênh là 2,6 điểm, và người dùng điều chỉnh đánh đổi qua V và R.

Hỏi 62: Lần 1 bớt 46% token, lần 2 chỉ 25%. Kết quả không ổn định?

Đáp: Hai lần khác điều kiện. Lần 1 có 400 câu, câu trả lời Gemini lấy từ nhật ký. Lần 2 có 1.126 câu, trạng thái đọc ngay trong máy chủ, Gemini gọi thật, và học chéo hai nửa nên bộ nhớ mỗi nửa nhỏ hơn. Cả hai đều bớt token và nằm trong mức 5 điểm đặt trước.

Hỏi 63: Tác tử đúng 66,9%, Hạn token 69,4%, Gemini đúng hơn nhiều. Vậy sao không dùng Gemini cho mọi câu?

Đáp: Vì mục tiêu là giữ đề tại chỗ và bớt chi phí. Ở lần 2, tác tử chuyển lên 27,1% số câu; còn lại xử lý tại chỗ. Nếu chỉ dùng Qwen và để nghĩ hết, mỗi câu tốn 3.908 token mà chỉ đúng 59,1%.

Hỏi 64: Hạn token là đối chứng yếu?

Đáp: Hạn token cho mọi câu cùng một giới hạn token, nghĩ hết mà chưa xong thì chuyển lên; giới hạn được chọn để có cùng số câu chuyển lên như tác tử, như slide 18 ghi. So ở cùng mức dùng Gemini nên công bằng. Trên MMMU-Pro, tác tử chỉ ngang quy tắc Kết hợp, 63,0% so với 63,5% token, và khóa luận báo cáo như vậy.

Hỏi 65: Slide 24 ghi cấp token và chuyển lên mới thử riêng. Vậy tác tử chưa từng chạy đủ?

Đáp: Em xin nhận, đây là hạn chế ghi ở Chương 5 và ở slide 24. Phần cấp token trước khi nghĩ đã chạy thật hai lần, slide 18. Phần giữ, chuyển lên hoặc từ chối sau khi trả lời được đánh giá trên lời giải đã lưu của 1.612 câu, slide 16 và 17. Mã `ViEGAAgent` đã nối hai bước thành một vòng, nhưng đo chung hai bước trên cùng một tập câu mới là hướng phát triển thứ hai.

Câu ngắn: Hai bước đều có kết quả, nhưng đo riêng; chạy chung trên tập câu mới là việc tiếp theo.

Hỏi 66: Câu thi ở lần chạy thật là câu đã có lời giải trong bộ nhớ. Đây có phải câu mới?

Đáp: Câu hỏi giống, nhưng lời giải được sinh mới với hạt khác. Kế hoạch lần 2 ghi rõ câu thật sự mới, như đề năm 2026, chỉ có vài chục câu, không đủ để kết luận. Lần 2 dùng học chéo để không câu nào dựa vào dữ liệu của chính nó.

Hỏi 67: 71 giây mỗi câu có thực tế?

Đáp: Trên một GPU L4, so với 226 giây nếu để mô hình nghĩ hết. Với bài thi không cần trả lời tức thì, mức này chấp nhận được. Cấp token chính là cách rút thời gian này.

### G. Đáp án chuẩn sai và đáp án đã sửa

Hỏi 68: Kết luận "đáp án chuẩn sai" chủ yếu do trợ lý AI Claude đưa ra. Đó là AI chấm AI?

Đáp: Em xin nhận phần lớn người giải độc lập là trợ lý AI, nên "đáp án chuẩn sai" trước hết nghĩa là ba mô hình độc lập cùng không đồng ý với đáp án chuẩn. Để kiểm, một chuyên gia hóa học giải lại theo phiếu chỉ có ảnh câu hỏi, không có đáp án chuẩn hay đáp án mô hình. Ở 30 câu rút ngẫu nhiên, chuyên gia khác đáp án chuẩn ở cả 30 câu, khoảng tin cậy 88,4% đến 100%, và trùng người giải độc lập ở cả 30 câu. Lý, Sinh và Khoa học chưa có chuyên gia kiểm.

Hỏi 69: Có thể Qwen, Gemini và Claude cùng sai vì học chung dữ liệu?

Đáp: Đúng là có khả năng đó, nên mới cần chuyên gia giải mù. Chuyên gia trùng kết luận ở 30 trên 30 câu. Khóa luận cũng xét khả năng lệch thứ tự phương án: độ lệch phân bố từ −3 đến +3 vị trí, không có xu hướng hệ thống, và hai lần tải độc lập khớp ở cả 1.197 câu.

Hỏi 70: Mẫu ngẫu nhiên của chuyên gia cho thấy 30% câu Hóa có đáp án sai mà bộ lọc chỉ bắt 6 trên 9. Vậy đáp án đã sửa vẫn còn sai, kết luận nào còn đứng?

Đáp: Số câu được sửa chỉ là cận dưới, khóa luận ghi rõ, và slide 24 nêu đây là hạn chế lớn nhất. Kết luận chính về hành động, giả thuyết 2, được chấm trên đáp án gốc của VMMU, nơi đáp án sai ít. Các kết luận phụ thuộc nhãn được báo cáo theo cả hai phiên bản ở Bảng 4.11, nên người đọc thấy kết luận nào đổi chiều.

Hỏi 71: Quy tắc thay thế coi câu nghi đáp án sai là Qwen đúng. Đó có phải sửa đáp án cho có lợi?

Đáp: Thực tế quy tắc này bất lợi cho khóa luận: nó xóa kết quả đạt của giả thuyết 3 và xóa khoảng cách giữa Dò-sau và entropy trên EXAMS-V. Khóa luận vẫn báo cáo.

Hỏi 72: Giả thuyết 3 đạt nhưng slide 20 gọi là kết quả tốt giả. Vậy lần chấm xác nhận có giá trị gì?

Đáp: Lần chấm làm đúng thủ tục; vấn đề nằm ở đáp án chuẩn. Dò-sau học thêm 500 câu EXAMS-V cũ hơn bản không học 0,154 trên Dự trữ, nhưng sửa đáp án thì về 0. Nó học nhận ra câu có đáp án sai, AUROC 0,832 so với 0,553, còn trên câu Qwen sai thật hai bản bằng nhau, 0,851. Đây là bài học phương pháp chính: với bài toán dự đoán lỗi, phải kiểm đáp án chuẩn trước mọi kết luận.

Câu ngắn: Thủ tục đúng, nhưng đáp án chuẩn sai làm kết quả trông tốt; sửa đáp án thì mức tăng về 0.

Hỏi 73: VMMU có bao nhiêu câu đáp án sai?

Đáp: Ít hơn nhiều. Trong 30 câu nghi sai, 15 câu có đáp án chuẩn sai. Trên toàn bộ VMMU, ít nhất 94 câu có đáp án hoặc đề đáng ngờ, bằng 3,7%. Câu nghi đáp án sai chỉ chiếm 8,9% số câu Qwen bị tính sai trên VMMU, như biểu đồ slide 20.

Hỏi 74: Lặp lại giả thuyết 2 trên tiếng Anh: độ chính xác cao hơn ngẫu nhiên nhưng NLL lại tệ hơn. Giải thích thế nào?

Đáp: Chuyển 30% câu rủi ro nhất cho độ chính xác 84,3% so với 81,1%, nhưng NLL cao hơn 0,034. Lý do là đáp án sai: ở các câu Gemini chọn cùng đáp án với Qwen, Qwen vẫn bị tính sai 11,1% trên Dự trữ, so với 3,9% trên VMMU, nên bộ gộp quá tự tin ở những câu đó. Hiệu chuẩn lại bộ gộp trên EXAMS-V bằng học chéo hai nửa thì hiệu đổi chiều thành −0,012.

Hỏi 75: Xác suất sai có giúp phát hiện đáp án chuẩn sai không?

Đáp: Có, nhưng cần đọc thận trọng. Trong 290 câu EXAMS-V bị chấm sai theo đáp án gốc, xác suất sai tách câu có đáp án sai khỏi câu sai thật với AUROC 0,812. Các câu có đáp án sai thường là câu dễ, vì được chọn từ các câu Qwen và Gemini cùng một đáp án.

### H. Độ vững: năm mô hình và self-consistency

Hỏi 76: Slide 21 ghi phần lớn kết luận vẫn giữ. Phần nào không giữ, và AUROC của hai họ mới chỉ 0,75 đến 0,77 thì tổng quát hóa có yếu?

Đáp: 13 trên 15 so sánh đặt trước giữ được, nên slide ghi phần lớn. Hai so sánh không giữ chỉ ra ranh giới. Slide ghi Dò-sau hơn Entropy ở cả năm mô hình là theo con số; riêng ở GLM mức hơn +0,015 chưa đủ chắc. Mô hình Instruct trả lời thẳng với trung vị 4 token, nên entropy gần như đoán mò, 0,547, và các công cụ đọc lời giải ít thông tin. Ở GLM, entropy tốt gần bằng Dò-sau, 0,739 so với 0,754, nhưng bộ gộp vẫn hơn Dò-sau rõ, +0,016. Khoảng cách với họ Qwen không do chọn lớp. Hành động vẫn có ích ở cả năm mô hình: chỉ cần chuyển lên 38 đến 56% số câu, và ECE từ 0,041 đến 0,049. Nếu bị hỏi vì sao bảng slide 21 ghi Instruct 0,549 và GLM 0,743: đoạn văn tính trên số câu riêng của từng mô hình. Hình 4.12 và slide 21 tính trên 870 câu chung của cả năm mô hình.

Câu ngắn: 13 trên 15 giữ được. Ở GLM, Dò-sau chỉ nhỉnh hơn Entropy 0,015, chưa đủ chắc. Ở Instruct, bộ gộp kém Dò-sau một chút, vượt mức cho phép 0,01, vì lời giải chỉ dài khoảng 4 token.

Hỏi 77: Thí nghiệm năm mô hình dùng đáp án đã sửa và học chéo trên chính 917 câu Chấm đã xem đáp án. Có phải dùng lại phần Chấm?

Đáp: Đúng, khóa luận ghi ở Chương 5 rằng các phép thử sau lần chấm chính thức dùng lại phần Chấm đã xem đáp án. Bù lại, kế hoạch được niêm phong trước khi có lời giải nào của bốn mô hình mới. Học chéo 5 phần theo đề nên mỗi câu được chấm bởi công cụ chưa thấy nó. Lớp đọc được chọn trước theo độ sâu tương đối và không chọn lại.

Hỏi 78: Gemma 4 bị thay bằng Ministral. Có phải bỏ mô hình cho kết quả xấu?

Đáp: Việc thay được làm trước khi xem đáp án, vì Gemma viết phần trả lời quá dài, trung vị hơn 3.000 token; lời giải của Gemma không được chấm. Đây là một trong ba điểm lệch kế hoạch đã ghi lại.

Hỏi 79: Quy tắc đọc đáp án được sửa riêng cho GLM. Đó có phải chỉnh để đạt?

Đáp: Quy tắc được bổ sung trước khi xem đáp án, áp cho mọi mô hình, và không đổi câu nào của các mô hình khác. Khóa luận báo cáo cả hai cách: theo đúng chữ kế hoạch, giả thuyết thứ nhất của GLM thành đạt, còn hai giả thuyết kia không đạt. Tức quy tắc mới không có lợi một chiều; nó chỉ tránh chấm sai một lỗi trình bày.

Hỏi 80: Self-consistency, tức giải 2 đến 3 lần rồi so đáp án như slide 21 ghi, chỉ dùng 2 đến 3 lời giải, trong khi các công trình dùng hàng chục. So sánh có công bằng?

Đáp: Kết luận chỉ giới hạn tới 3 lời giải, khóa luận ghi rõ. So sánh này đặt ở mức chi phí gần nhau: tác tử tốn khoảng 1,26 lần thời gian một lời giải, self-consistency với 3 lời giải tốn gấp 3. Ở mức đó, bộ gộp hơn 0,134 và 0,074 AUROC. Hai cách bổ sung cho nhau: trung bình thứ hạng hai điểm cao nhất, 0,827 đến 0,865.

Hỏi 81: 1,26 lần chưa tính bộ nhớ để nạp bản đầy đủ. Chi phí thật lớn hơn?

Đáp: Đúng, khóa luận ghi điều này. Bản đầy đủ cần thêm khoảng 16 GB. Hướng khắc phục là đọc trạng thái lúc chốt ngay trong máy chủ suy luận, như lần chạy 2 đã làm cho trạng thái trước khi nghĩ. Bộ dò trên trạng thái 4 bit đã được kiểm là không kém bản fp16.

Hỏi 82: Có câu sai chỉ vì ngẫu nhiên, giải lại là đúng. Tác tử có phân biệt được?

Đáp: Chưa. Trong 95 câu VMMU sai thật, 27 câu, tức 28%, giải lại thì đúng. Tác tử xếp 56% số câu này vào 30% rủi ro nhất, so với 66% ở nhóm giải lại vẫn sai. Độ tin cậy cho biết câu nào cần xử lý, nhưng chưa biết câu nào chỉ cần giải lại.

### I. Thống kê và quy trình

Hỏi 83: Nhiều giả thuyết, nhiều bảng, nhiều phân tích. Có phải câu cá p-value?

Đáp: Mỗi giả thuyết được viết trước, khóa tệp kế hoạch và mã chấm bằng mã băm, và mã chấm từ chối chạy lần hai. Khi so nhiều giả thuyết cùng lúc, mức chắc chắn được chỉnh bằng Holm trong từng nhóm, để không ăn may. Mọi kết quả không có trong Bảng 4.13 đều ghi là khám phá. Các giả thuyết không đạt được báo cáo đầy đủ.

Hỏi 84: Vì sao giả thuyết dùng p một phía mà bảng lại ghi khoảng tin cậy hai phía? Ô NLL của Ministral đạt dù khoảng chạm 0.

Đáp: Tiêu chí viết trước là p một phía sau hiệu chỉnh Holm dưới 0,05, vì giả thuyết có hướng, ví dụ chỉ hỏi tác tử có hơn không. Khoảng hai phía 95% chỉ để mô tả. Hai thước đo không cùng mức nên có ô ở biên như Ministral, và khóa luận ghi rõ điều đó.

Hỏi 85: Vì sao giả thuyết 1 dùng AURC mà không dùng AUROC?

Đáp: AURC đo trực tiếp tỉ lệ sai khi từ chối dần các câu rủi ro, gắn với hành động. AUROC chỉ đo thứ tự. Khóa luận báo cáo cả hai.

Hỏi 86: Giả thuyết 2 dùng NLL. Sao không dùng độ chính xác?

Đáp: NLL của xác suất cuối đo cả việc đúng sai lẫn mức tin. Chọn đúng câu để kiểm thì xác suất cuối vừa đúng hơn vừa hiệu chuẩn hơn. Độ chính xác cũng được báo cáo ở Hình 4.7: chuyển một nửa số câu VMMU cho 92,8% so với 85,3% khi chọn ngẫu nhiên.

Hỏi 87: Bootstrap, McNemar, Clopper–Pearson, Holm: dùng mỗi cái ở đâu?

Đáp: Bootstrap ghép cặp cho khoảng tin cậy của hiệu AUROC, AURC và NLL. McNemar ghép cặp cho các cách sửa lỗi trên cùng câu. Clopper–Pearson cho ngưỡng từ chối có bảo đảm và cho tỉ lệ của mẫu chuyên gia. Holm để chỉnh khi so nhiều giả thuyết cùng lúc, tránh ăn may.

Hỏi 88: Các giả thuyết đăng ký trước, nhưng đăng ký ở đâu, ai xác nhận?

Đáp: Tệp kế hoạch nằm trong kho mã, được viết và khóa bằng mã băm trước khi sinh lời giải hoặc trước khi xem đáp án, và mã chấm từ chối chạy lần hai. Không có cơ quan đăng ký bên ngoài; em xin nhận đây là đăng ký nội bộ.

### J. Triển khai, riêng tư và chi phí

Hỏi 89: Gửi 26 đến 39% số câu cho Gemini là mất tính riêng tư. Mâu thuẫn với mục tiêu chạy tại chỗ?

Đáp: Em xin nhận đây là đánh đổi, khóa luận ghi ở Mục 4.4.1. Nếu đề không được rời máy, dùng chế độ mức sai cho phép: từ chối câu rủi ro và chuyển cho người. Chi phí riêng tư có thể đưa vào c_g. Hướng phát triển thứ tư là thay Gemini bằng một mô hình mở đủ mạnh. Hiện tại chưa có: trên 77 câu VMMU khó, Gemma đúng 70,1% so với 94,8% của Gemini.

Hỏi 90: Toàn bộ hệ thống phụ thuộc một nguồn kiểm thương mại. Gemini đổi phiên bản thì sao?

Đáp: Phần tự đánh giá không phụ thuộc Gemini. Chỉ ĝ trong chế độ chi phí cần ước lượng lại trên một mẫu có nhãn với nguồn kiểm mới. Khóa luận nêu việc chỉ có một nguồn kiểm là hạn chế ở Chương 5.

Hỏi 91: Cần phần cứng gì để chạy?

Đáp: Lời giải sinh bằng llama.cpp với trọng số nén Q4_K_M trên hai GPU T4 16 GB hoặc một GPU L4, mỗi câu nghĩ tối đa 12.000 token. Lượt đọc lại dùng bản đầy đủ fp16 qua Transformers.

Hỏi 92: Kết quả demo hôm nay có phải chạy lại mô hình?

Đáp: Notebook kiểm tra tính lại mọi con số và hình từ kết quả đã lưu bằng mã, không chép số từ khóa luận. Phần chạy mô hình thật nằm trong notebook Kaggle, chạy tám câu qua `ViEGAAgent.solve` trên GPU T4; hai lần chạy trên Kaggle ra trùng từng token. Lần chạy thật gốc dùng GPU L4 nên token khác, nhưng đường đi của tác tử trùng nhật ký ở 8 trên 8 câu.

### K. Câu hỏi bẫy và câu hỏi tổng quát

Hỏi 93: Nếu chỉ được giữ một kết luận, em giữ kết luận nào?

Đáp: Độ tin cậy đọc từ bên trong mô hình giúp chọn câu cần chuyển lên. Số câu phải chuyển lên giảm một nửa đến hai phần ba, giữ trên năm mô hình, và đã được chấm một lần trên phần Chấm.

Hỏi 94: Nếu làm lại, em sẽ làm khác điều gì?

Đáp: Ba điều. Kiểm đáp án chuẩn cùng chuyên gia trước khi dựng bộ chuẩn. Giữ riêng một nửa VMMU ngay từ đầu, trước cả lần chạy đầu tiên. Chạy chung cấp token và chuyển lên trên một tập câu mới.

Hỏi 95: Kết quả có dùng được cho đề tự luận không?

Đáp: Chưa. Khóa luận chỉ dùng ba bộ đề trắc nghiệm. Dò-sau đọc ở dấu mở đáp án và việc chấm đúng sai cần đáp án chuẩn rõ ràng. Slide 24 ghi đây là hạn chế. Mở rộng sang tự luận cần cách chấm đáp án và vị trí đọc khác.

Hỏi 96: Tại sao không so với mô hình lớn hơn chạy tại chỗ, ví dụ 32B hay 72B?

Đáp: Mục tiêu là GPU phổ thông. Khóa luận đã thử các nguồn kiểm chạy tại chỗ ở Bảng 4.7. VisualPRM-8B không giúp gì trên phần Chọn, còn Gemma có ích trên mẫu nhỏ nhưng không lặp lại trên nhiều câu hơn. Mô hình rất lớn cần phần cứng vượt phạm vi đề tài.

Hỏi 97: Câu hỏi nghiên cứu 1 nói lỗi nằm ở "mô hình hay bộ đề". Tỉ lệ đó là bao nhiêu?

Đáp: Câu nghi đáp án sai chiếm 8,9% và 10,8% số câu Qwen bị tính sai trên VMMU và MMMU-Pro, nhưng 32% trên phần Chấm và 46% trên tập Dự trữ của EXAMS-V.

Hỏi 98: Số trích dẫn trên slide khác số trong khóa luận?

Đáp: Slide đánh số lại theo thứ tự xuất hiện, từ [1] đến [9], còn khóa luận đánh số theo tên tác giả. Slide 25 liệt kê đủ 9 tài liệu. Ví dụ [1] trên slide là [24] trong khóa luận, ReLope [2] là [37], Northcutt [9] là [27].

Hỏi 99: Slide 6 nói mỗi nghiên cứu chỉ đo một thời điểm. Có chắc không có công trình nào so nhiều thời điểm?

Đáp: Câu đó nói về các công trình em khảo sát ở Bảng 2.1, và khóa luận viết là "thường được đánh giá riêng lẻ". Em không khẳng định là chưa ai làm, chỉ nói trong phạm vi em khảo sát, chưa có phép so bốn họ trên cùng các câu với mô hình suy nghĩ dài đọc đề in trong ảnh.

### L. Câu hỏi về chính bộ slide chốt

Hỏi 100: Khóa luận có bốn câu hỏi nghiên cứu ở Mục 1.2, sao slide không nêu câu hỏi nào?

Đáp: Bốn câu hỏi vẫn có trong slide, dưới dạng bốn bước ở slide 4. Bước giải đề ứng với câu hỏi 1 về lỗi, ước lượng xác suất sai ứng với câu hỏi 2, chọn hành động ứng với câu hỏi 3, đánh giá ứng với câu hỏi 4. Phần kết quả đi đúng thứ tự đó: slide 14 và 15 cho câu hỏi 1, slide 16 cho câu hỏi 2, slide 17 đến 19 cho câu hỏi 3, slide 20 và 21 cho câu hỏi 4. Bốn thẻ ở slide 23 là bốn câu trả lời ngắn, cùng thứ tự với Bảng 4.13.

Câu ngắn: Bốn bước ở slide 4 chính là bốn câu hỏi ở Mục 1.2, và bốn thẻ ở slide 23 trả lời lần lượt từng câu.

Hỏi 101: Slide 16, cột AUROC đáp án gốc và cột đáp án đã sửa có tính trên cùng các câu không? Mức tăng lớn như vậy là do sửa đáp án hay do đổi tập?

Đáp: Hai cột khác tập câu, em xin nói rõ. Cột đáp án gốc là 917 câu Chấm, chấm một lần, là cột dùng để kiểm giả thuyết. Cột đáp án đã sửa và cột tỉ lệ sai là 1.612 câu: chính 917 câu Chấm đó, gồm 417 VMMU và 500 EXAMS-V, cộng 695 câu EXAMS-V của tập Dự trữ; công cụ học trên Học và Chọn. Trên chính 1.612 câu đó theo đáp án gốc, Dò-sau đạt 0,747, nên mức tăng lên 0,808 đến từ việc sửa đáp án. Bảng 4.6 có đủ năm cột.

Câu ngắn: Cột đầu là 917 câu Chấm, hai cột sau là 917 câu đó cộng 695 câu Dự trữ; so trên cùng 1.612 câu thì Dò-sau tăng từ 0,747 lên 0,808 nhờ sửa đáp án.

Hỏi 102: Bộ gộp của Qwen3-VL-8B-Thinking là 0,832 ở slide 16, 0,816 ở slide 21, và 0,813 khi so với self-consistency. Số nào đúng?

Đáp: Cả ba đúng, mỗi số thuộc một thiết lập, và mỗi phép so luôn đặt hai phương pháp trên cùng câu, cùng nhãn. 0,832 là bộ gộp học trên Học và Chọn, đo trên 1.612 câu có đáp án đã sửa. Ở thí nghiệm năm mô hình, mô hình mới không có phần học riêng, nên mọi phương pháp, kể cả của 8B-Thinking, học chéo 5 phần theo đề trên chính các câu Chấm. Đo trên 870 câu mà cả năm mô hình đều có trạng thái thì được 0,816; đo trên đủ 917 câu ở phần so với self-consistency thì được 0,813.

Câu ngắn: 0,832 là công cụ học trên Học và Chọn; 0,816 và 0,813 là học chéo trên chính phần Chấm, để năm mô hình được so cùng một cách.

Hỏi 103: Slide 21 nói tác tử cần chuyển lên 38 đến 56% số câu, slide 17 lại là 26 đến 39%. Sao khác nhau?

Đáp: Hai slide khác tập câu và cách học. Slide 17 tính riêng từng bộ đề, với đáp án đã sửa, cho Qwen3-VL-8B-Thinking, công cụ học trên Học và Chọn. Slide 21 tính trên 870 câu Chấm gộp hai bộ đề, cho từng mô hình, với công cụ học chéo. Mốc chọn ngẫu nhiên ở cả hai slide đều quanh 75%, nên kết luận giống nhau: tác tử cần chuyển lên ít hơn hẳn.

Hỏi 104: Slide 16, bộ gộp 0,832 và Dò-sau 0,808 chỉ chênh 0,024. Chênh như vậy có đủ chắc không?

Đáp: Trên 1.612 câu với đáp án đã sửa thì đủ chắc: tính trên số chưa làm tròn, bộ gộp hơn 0,025, và qua lấy mẫu lại thì nằm trong khoảng +0,011 đến +0,039, luôn dương. Khóa luận ghi 0,025, còn trừ hai số đã làm tròn ra 0,024. Theo đáp án gốc thì không đủ chắc, nên slide ghi ba cách ngang nhau.

Hỏi 105: Slide 18 ghi 69,4% và 66,9%, tức chênh 2,5 điểm. Sao tiêu đề ghi 2,6?

Đáp: Cùng lý do làm tròn. Độ chính xác chưa làm tròn là 0,669 và 0,694, hiệu tính trực tiếp là −2,6 điểm, khoảng tin cậy từ −4,5 đến −0,3. Hai số trong bảng đã làm tròn một chữ số thập phân nên trừ ra 2,5.

Hỏi 106: Slide 17 nói lấy lại ba phần tư khoảng cách giữa Qwen và Gemini. Cụ thể từ bao nhiêu lên bao nhiêu, và sao khác số 75,8% và 95,0% ở Chương 1?

Đáp: Với VMMU là từ 77,2% lên 91,6%. Cùng 417 câu VMMU của phần Chấm, chỉ khác phiên bản đáp án. 75,8% và 95,0% là theo đáp án gốc. 77,2% và 96,4% là theo đáp án đã sửa, dùng cho Hình 4.8 và slide 17. Sửa đáp án làm cả hai mô hình cùng tăng 1,4 điểm, vì ở các câu được sửa, hai mô hình chọn cùng một đáp án. Mức cần đạt là 77,2% cộng ba phần tư khoảng cách, tức 91,6%.

Hỏi 107: Slide 19 ghi "Ngang nhau" và "Tác tử hơn 1,8–4,4 điểm". Các số đó đo thế nào?

Đáp: 1.612 câu có đáp án đã sửa được chia đôi ngẫu nhiên 50 lần. Mỗi lần, một nửa dùng để học và để dò ngưỡng tối ưu cho quy tắc, nửa kia dùng để đo lợi ích. Lợi ích là số câu đúng trừ giá các lần chuyển lên, tính trung bình mỗi câu; nhân 100 thành điểm trên 100 câu. Giá giữ nguyên, thử ở 0,05, 0,1, 0,2 và 0,3: chênh từ −0,4 đến +0,2 điểm, nên ghi ngang nhau. Giá đổi, bốn cặp 0,05 và 0,3, 0,1 và 0,3 theo hai chiều: tác tử hơn 1,8 đến 4,4 điểm, và ở cả bốn cặp gần như mọi lần chia đều cho tác tử hơn. Đây là phân tích khám phá vì đáp án của bộ chuẩn đã mở.

Câu ngắn: 50 lần chia đôi 1.612 câu; giá giữ nguyên thì chênh dưới nửa điểm, giá đổi thì tác tử hơn 1,8 đến 4,4 điểm trên 100 câu.

Hỏi 108: Tiêu đề slide 16 nói bộ gộp tốt nhất khi đáp án đã sửa. Còn theo đáp án gốc thì sao, xác suất đáp án 0,767 còn cao hơn?

Đáp: Đúng vậy, nên tiêu đề chỉ nói về đáp án đã sửa. Theo đáp án gốc trên 917 câu, xác suất đáp án 0,767, bộ gộp 0,748, Dò-sau 0,743, chênh nhau không đủ chắc, nên slide ghi ba cách ngang nhau quanh 0,75. Giả thuyết bộ gộp hơn Dò-sau theo đáp án gốc không đạt, pHolm 0,93. Khi đáp án đã sửa, trên 1.612 câu, bộ gộp 0,832, Dò-sau 0,808, xác suất đáp án 0,690.

Hỏi 109: Slide 18, hàng Chỉ Qwen nghĩ hết chỉ đúng 59,1%. Đặt cạnh tác tử như vậy có công bằng không?

Đáp: Hàng đó không phải đối chứng, vì nó không chuyển câu nào lên. Nó chỉ cho thấy cái giá khi không cấp token: 3.908 token mỗi câu mà độ chính xác không cao hơn. Đối chứng là Hạn token, có cùng số lượt chuyển lên với tác tử. Lần 2 gồm 196 câu VMMU và 930 câu MMMU-Pro, không câu nào thuộc phần Chấm chính.

Hỏi 110: Slide 15 ghi chuyên gia hóa học kiểm 30 câu và cả 30 câu đáp án chuẩn đều sai. 30 câu đó chọn thế nào, có thiên vị không?

Đáp: Mẫu thứ nhất gồm 30 câu rút ngẫu nhiên trong 84 câu Hóa bị kết luận có đáp án chuẩn sai; chuyên gia khác đáp án chuẩn ở cả 30 câu. Mẫu thứ hai gồm 30 câu rút ngẫu nhiên trong toàn bộ 327 câu Hóa, không qua sàng lọc. Ở mẫu này đáp án chuẩn sai 9 câu, tức 30%, và bộ lọc bắt được 6. Phiếu kiểm chỉ có ảnh câu hỏi, không có đáp án chuẩn hay đáp án của mô hình. Con số 30 trên 30 trên slide là mẫu thứ nhất.

Hỏi 111: Slide 15 ghi môn Hóa Qwen bị chấm sai 50%, sửa đáp án thì còn 19%. Tính trên tập nào?

Đáp: Môn Hóa của tập Dự trữ EXAMS-V. Theo đáp án gốc, Qwen bị tính sai 50,3%; theo đáp án đã sửa chỉ còn 19,0%. Câu nghi đáp án sai được chọn từ các câu Qwen và Gemini cùng một đáp án khác đáp án chuẩn, rồi giải lại độc lập. Ở EXAMS-V, 103 trên 113 câu như vậy có đáp án chuẩn sai; ở VMMU là 15 trên 30.

Hỏi 112: Slide 20 ghi Dò-sau học thêm 500 câu EXAMS-V thì AUROC tăng 0,154. Tăng so với cái gì, và sửa đáp án ở đây là gì?

Đáp: So với chính Dò-sau nhưng không học 500 câu EXAMS-V cũ, cùng đo trên tập Dự trữ: +0,154, khoảng +0,108 đến +0,202. Bỏ 500 câu MMMU-Pro cũ thì gần như không đổi, +0,001. Sửa đáp án ở đây là quy tắc thay thế: câu nghi đáp án chuẩn sai được coi là Qwen đúng. Khi đó mức tăng về +0,000. Lý do: 500 câu cũ có đáp án sai cùng kiểu, nên bộ dò học nhận ra dạng câu có đáp án sai, AUROC 0,832 so với 0,553; còn trên câu Qwen sai thật hai bản bằng nhau, 0,851.

Câu ngắn: So với Dò-sau không học EXAMS-V cũ; sửa đáp án thì mức tăng về 0, vì nó chỉ học được câu có đáp án sai.

Hỏi 113: Slide 18 ghi "đặt trước khi chạy: được kém tối đa 5 điểm". Đặt ở đâu, ai kiểm?

Đáp: Mức 5 điểm được viết trong tệp kế hoạch trước khi sinh lời giải, khóa bằng mã băm cùng mã chấm, và mã chấm từ chối chạy lần hai. Không có cơ quan bên ngoài xác nhận, em xin nhận đây là kế hoạch nội bộ. Mức 5 điểm dựa trên sai số khoảng 1,9 điểm giữa hai lần lấy mẫu của cùng một tác tử trên 400 câu, như Hỏi 61.

Hỏi 114: Slide 16 ghi chỉ trả lời 70% câu thì sai 6,7% thay vì 17,5%. 17,5% là gì?

Đáp: 17,5% là tỉ lệ sai khi trả lời mọi câu, tức không dùng tự đánh giá, trên 1.612 câu với đáp án đã sửa. Nếu bỏ 30% câu mà bộ gộp cho là rủi ro nhất, tỉ lệ sai trên 70% câu còn lại là 6,7%. Với Dò-sau là 7,9%, với xác suất đáp án là 12,4%.

Hỏi 115: Slide 19 nói quy tắc "vẫn chuyển lên nhiều như cũ". Nhiều là bao nhiêu?

Đáp: Bảng kết quả chỉ lưu lợi ích, không lưu tỉ lệ chuyển lên của từng lần chia, nên em không ghi con số trên slide. Ý của câu là cơ chế: ngưỡng dò ở giá 0,05 là ngưỡng thấp, vì chuyển lên rẻ thì nên chuyển nhiều. Khi giá tăng lên 0,3, quy tắc vẫn dùng ngưỡng thấp đó, nên chuyển lên quá nhiều so với mức có lợi. Tác tử tính lại ngưỡng từ giá 0,3 nên chuyển lên ít lại. Kết quả là quy tắc giữ ngưỡng cũ được 0,797, tác tử 0,840, hơn 4,4 điểm.


## Phần 4. Câu chữ khóa luận chưa chính xác và cách nói khi bị bắt lỗi

Các câu dưới đây là chỗ một AI phản biện dễ tìm ra nhất khi đối chiếu khóa luận với kho mã. Khi bị hỏi, nhận ngay và nói câu đúng. Không câu nào làm đổi kết luận chính.

| Vị trí trong khóa luận | Câu hiện tại | Sự thật | Cách nói |
|---|---|---|---|
| Tóm tắt và Chương 1 | Trên các câu chưa từng dùng, Qwen đúng 75,8% VMMU và 55,6% MMMU-Pro | 500 câu MMMU-Pro đã có lời giải đầy đủ; 417 câu VMMU có đáp án của lần chạy đầu | Câu đúng là phần Chấm, không dùng để học hay chọn cấu hình; MMMU-Pro chỉ tham khảo |
| Mục 4.1.1 | Phần Chấm chỉ gồm câu chưa từng có lời giải; mã nguồn chặn mọi truy cập | Nửa VMMU dành cho Chấm từng có đáp án tham lam, trạng thái trước khi nghĩ, và xuất hiện trong vài phân tích khám phá | Không câu nào vào dữ liệu học của bộ dò hay bộ gộp, trùng 0 câu; lời giải chấm sinh mới |
| Mục 4.4.3 | Bộ nhớ 1.496 lời giải không chứa câu nào của tập thử | Bộ nhớ chứa lời giải cũ của các câu thử; mỗi câu chỉ loại chính nó; giá V, R lần 1 chọn trên bộ nhớ có câu thử | Lần 2 sửa bằng học chéo hai nửa 563 và 563, vẫn bớt 25% token |
| Mục 4.4.3 | 930 câu MMMU-Pro chưa từng được chạy | Có lời giải tham lam trong tập giữ riêng 1.330 câu | Chưa từng được chạy bằng cấu hình lấy mẫu và không nằm trong dữ liệu học |
| Mục 4.4.4 | Ở chi phí 0,1 tác tử kém 0,004 ở mọi lần chia | Kém ở 48 trong 50 lần chia, hai lần còn lại hơn tối đa 0,0019 | Ở cùng chi phí hai cách chênh rất nhỏ; kết luận không đổi |
| Hình 4.10 | Nhãn dạng "dò 0,05, dùng 0,3" | Slide 19 không vẽ lại hình, chỉ ghi hai ô "Ngang nhau" và "Tác tử hơn 1,8–4,4 điểm" cùng ví dụ giá 0,05 tăng lên 0,3 | Điểm trên slide là hiệu lợi ích nhân 100: 0,018 đến 0,044 trong khóa luận là 1,8 đến 4,4 điểm trên 100 câu |

Câu ngắn chung: Em xin nhận câu chữ chỗ này chưa chính xác. Sự thật là như sau, và nó không làm đổi kết luận vì dữ liệu học của các công cụ không trùng câu nào với phần Chấm chính.
