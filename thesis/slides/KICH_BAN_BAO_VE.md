# Kịch bản bảo vệ khóa luận

Khớp với `bao_ve.pdf`: 27 trang chính, trong đó có 5 trang mục lục chuyển phần, và 23 trang dự phòng từ trang 28.

Thời lượng nhắm tới là khoảng 13 phút, nằm trong khung 10–15 phút. Lời nói dưới đây dài khoảng 2.300 tiếng; nói ở tốc độ 175 tiếng mỗi phút thì hết 13 phút 12 giây. Bản rút gọn 10 phút ở cuối tài liệu.

## Mạch của bài nói

Cả bài là một chuỗi năm ý. Thuộc chuỗi này trước rồi mới thuộc từng trang.

1. Mô hình mở giải đề ngay trên máy, nhưng không biết câu nào mình làm sai.
2. Chẩn đoán cho thấy lỗi của mô hình khó tự sửa, và một phần lỗi lại nằm ở đáp án chuẩn.
3. Vì vậy, khóa luận xây một tác tử tự đánh giá rồi chọn hành động, thay vì để mô hình tự sửa.
4. Tác tử giảm số câu phải chuyển lên Gemini, bớt token suy nghĩ, và chỉ hơn quy tắc ngưỡng khi chi phí thay đổi.
5. Kết luận đứng vững trên năm mô hình, nhưng đáp án chuẩn sai có thể tạo kết quả đạt giả, nên phải kiểm nhãn trước.

Mỗi trang kết quả có nhãn "Câu hỏi n" ở góc phải. Khi lật trang, nói số câu hỏi trước để hội đồng biết mình đang ở đâu.

## Dòng thời gian

| Đồng hồ | Phần | Trang |
|---|---|---|
| 0:00–0:25 | Tên đề tài, mục lục | 1–2 |
| 0:25–2:10 | 1. Đặt vấn đề: bài toán và bốn câu hỏi | 3–5 |
| 2:10–3:25 | 2. Cơ sở lý thuyết: bốn họ tín hiệu, dự đoán có chọn lọc | 6–8 |
| 3:25–5:40 | 3. Phương pháp: chẩn đoán lỗi, tác tử ba tầng, quy trình một câu | 9–12 |
| 5:40–11:45 | 4. Thực nghiệm: bộ chuẩn, rồi lần lượt câu hỏi 1, 2, 3, 4 | 13–22 |
| 11:45–13:15 | 5. Kết luận, hạn chế, cảm ơn | 23–27 |

Mốc kiểm tra khi tập: lật sang trang 13 khi đồng hồ chưa quá 6:00. Nếu đã quá 6:30, nói phần còn lại theo bản rút gọn ở cuối tài liệu.

## Lời nói từng trang

Mỗi trang gồm bốn phần. "Nói" là lời nói đầy đủ, tập đọc thành tiếng. "Chỉ" là chỗ cần đưa tay hoặc con trỏ tới trên hình. "Số cần nhớ" là các con số phải nói đúng. "Chuyển" là câu nối sang trang sau.

### Trang 1. Tên đề tài, 20 giây

Nói: Em xin kính chào thầy cô trong hội đồng. Em là Hoàng Minh Quyền. Hôm nay em xin trình bày khóa luận "Nghiên cứu chẩn đoán lỗi và xây dựng tác tử tự đánh giá độ tin cậy cho mô hình suy luận đa phương thức trên đề thi tiếng Việt và tiếng Anh", do PGS.TS. Nguyễn Việt Hà và ThS. Nguyễn Thị Thùy Linh hướng dẫn.

### Trang 2. Mục lục, 5 giây

Nói: Bài trình bày gồm năm phần, theo đúng năm chương của khóa luận.

### Trang 3. Chuyển phần, 3 giây

Nói: Trước hết là phần đặt vấn đề.

### Trang 4. Bài toán, 55 giây

Nói: Các mô hình ngôn ngữ thị giác mã nguồn mở hiện đã giải được đề thi in trong ảnh, như câu luật giao thông này của bộ VMMU. Lời dẫn, hình và phương án nằm chung trong một ảnh. Mô hình em dùng là Qwen3-VL-8B-Thinking. Mô hình chạy ngay trên máy nên đề thi không phải gửi ra ngoài, và đúng 75,8% câu VMMU chưa từng dùng. Gemini Flash đúng 95%, nhưng muốn dùng thì phải gửi đề tới dịch vụ bên ngoài. Vấn đề là Qwen không cho biết câu nào nó đang sai. Xác suất mà Qwen gán cho đáp án của mình chỉ đạt AUROC 0,697 trên MMMU-Pro. AUROC bằng 0,5 là đoán mò, bằng 1 là tách hoàn hảo câu sai khỏi câu đúng. Vì vậy, câu hỏi thực tế là: làm sao biết câu nào đáng ngờ, để chỉ những câu đó mới phải chuyển lên mô hình mạnh hơn hoặc cho người kiểm tra.

Chỉ: ảnh đề bên trái, rồi ba con số màu xanh.

Số cần nhớ: 75,8%; 95,0%; AUROC 0,697 trên MMMU-Pro, khoảng 0,77 trên VMMU và EXAMS-V.

Chuyển: Từ bài toán đó, khóa luận đặt ra bốn câu hỏi.

### Trang 5. Mục tiêu và bốn câu hỏi, 45 giây

Nói: Khóa luận có hai mục tiêu theo đúng tên đề tài: chẩn đoán lỗi, rồi xây dựng một tác tử ước lượng xác suất sai của từng câu trả lời để chọn hành động. Cụ thể có bốn câu hỏi. Một: lỗi nằm ở mô hình hay ở bộ đề, và có sửa được ngay lúc giải không. Hai: chỉ dùng thông tin bên trong mô hình, độ tin cậy đo được tốt tới đâu, tín hiệu nào tốt nhất. Ba: dùng độ tin cậy để cấp ngân sách suy nghĩ, chuyển lên và từ chối có hơn cách làm đơn giản không. Bốn: kết luận có còn đúng khi đáp án chuẩn có sai và khi đổi mô hình không. Em không huấn luyện lại mô hình giải.

Chỉ: lướt bốn cột từ trái sang phải.

Chuyển: Để trả lời các câu hỏi này, em cần hai khái niệm nền.

### Trang 6. Chuyển phần, 3 giây

Nói: Phần hai là cơ sở lý thuyết, em trình bày ngắn hai ý.

### Trang 7. Bốn họ tín hiệu tự đánh giá, 35 giây

Nói: Ý thứ nhất: mô hình có bốn họ tín hiệu tự đánh giá, xếp theo thời điểm đọc: khi vừa đọc xong đề, trong lúc suy nghĩ, lúc chốt đáp án và sau khi trả lời. Hàng dưới cùng là tên các công cụ sẽ gặp lại ở phần kết quả. Trạng thái ẩn là vectơ mà mỗi lớp tính cho từng vị trí; bộ dò là một hồi quy logistic đọc vectơ đó. Các công trình trước thường chỉ thử trên mô hình văn bản; khóa luận so cả bốn họ trên cùng các câu.

Chỉ: trục thời gian ở trên, rồi hàng tên công cụ ở dưới cùng: Dò-trước, Dò-sau, Tự chấm, self-consistency.

Chuyển: Có tín hiệu rồi, ta dùng nó để quyết định như thế nào?

### Trang 8. Dự đoán có chọn lọc, 40 giây

Nói: Ý thứ hai là dự đoán có chọn lọc. Hình xếp 20 câu theo điểm rủi ro tăng dần; chấm xanh là câu đúng, dấu nhân cam là câu sai. Khi đặt một ngưỡng, ta giữ 14 câu bên trái và chỉ sai 1 câu, còn 6 câu bên phải thì chuyển lên hoặc từ chối. AUROC là xác suất một câu sai bị xếp rủi ro cao hơn một câu đúng, ở đây là 67 trên 75. Theo Chow, nếu biết đúng xác suất sai thì quyết định tối ưu là so nó với một ngưỡng do chi phí đặt ra. Ý này sẽ quay lại ở phần kết quả.

Chỉ: vạch ngưỡng τ màu xanh; dấu ngoặc "giữ 14 câu" và "từ chối 6 câu".

Chuyển: Sang phần phương pháp.

### Trang 9. Chuyển phần, 3 giây

Nói: Phần ba là phương pháp đề xuất.

### Trang 10. Chẩn đoán lỗi, 40 giây

Nói: Phương pháp bắt đầu bằng chẩn đoán lỗi ở hai nơi. Với lỗi của mô hình, em đổi đầu vào, gán loại lỗi cho từng câu sai dựa trên đoạn suy nghĩ thật, và thử các cách sửa ngay lúc giải, luôn so với một lần chạy lại. Với lỗi của bộ đề, em lọc các câu mà Qwen và Gemini cùng chọn một đáp án khác đáp án chuẩn, rồi giải lại độc lập mà không xem đáp án chuẩn. Kết quả chia câu thành bốn nhóm, mỗi nhóm một hành động. Qwen đúng thì giữ; đáp án chuẩn sai thì sửa nhãn. Qwen sai mà Gemini đúng thì chuyển lên; cả hai cùng sai thì từ chối và chuyển cho người.

Chỉ: hai cột trên, rồi lướt bốn ô ở dưới từ trái sang phải.

Chuyển: Tác tử được thiết kế để nhận ra hai nhóm cuối ngay lúc chạy.

### Trang 11. Tác tử ba tầng, 50 giây

Nói: Tác tử theo khung giám sát và điều khiển của Nelson và Narens, gồm ba tầng. Tầng dưới là Qwen giải bài: đọc đề, suy nghĩ trong ngân sách được cấp, rồi chốt đáp án. Tầng giữa là tầng giám sát. Dò-trước đọc trạng thái lớp 24 khi mô hình vừa đọc xong đề, Dò-sau đọc lúc mô hình mở ngoặc để viết đáp án, và bộ gộp hợp năm công cụ thành xác suất sai p mũ. Tầng trên là tầng điều khiển: trước khi nghĩ thì cấp ngân sách, sau khi trả lời thì giữ, chuyển lên hoặc từ chối. Gọi là tự đánh giá vì câu trả lời được đánh giá bằng thông tin bên trong của chính hệ thống; Gemini chỉ được hỏi sau khi đã quyết định chuyển lên. Tác tử không huấn luyện lại Qwen.

Chỉ: đi từ dưới lên: ô "Đọc đề", hai ô Dò-trước và Dò-sau, ô "Bộ gộp", rồi ô "Giữ, chuyển lên hoặc từ chối" và ô Gemini ở trên cùng.

Chuyển: Trên một câu cụ thể, các tầng này phối hợp như sau.

### Trang 12. Quy trình một câu, 40 giây

Nói: Với mỗi câu, tác tử quyết định hai lần. Trước khi nghĩ, Dò-trước dự báo lời giải có nguy cơ không hội tụ và có nguy cơ sai không. Tác tử Kế hoạch tìm các câu giống nhất trong bộ nhớ lời giải, rồi chọn ngân sách có lợi ích kỳ vọng lớn nhất. Nếu ngân sách tốt nhất bằng 0, câu được chuyển lên ngay mà không tốn token. Nếu mô hình không chốt kịp trong ngân sách, câu cũng được chuyển lên. Sau khi trả lời, tác tử tính xác suất sai và chọn giữ, chuyển lên hay từ chối theo lợi ích kỳ vọng.

Chỉ: hàng trên là trước khi nghĩ, hàng dưới là sau khi trả lời; ô hình thoi "b* = 0?" và "Chốt kịp?".

Chuyển: Sang phần thực nghiệm, đi lần lượt theo bốn câu hỏi.

### Trang 13. Chuyển phần, 3 giây

Nói: Phần bốn là thực nghiệm và kết quả.

### Trang 14. Bộ chuẩn đánh giá, 32 giây

Nói: Trước hết là cách đánh giá. Mọi phương pháp được so trên cùng một bộ chuẩn. Phần Học dùng để học bộ dò, phần Chọn dùng để chọn cấu hình. Mọi lựa chọn được làm trên hai phần này, rồi kế hoạch và mô hình được niêm phong. Phần Chấm gồm 917 câu chưa từng được nhìn thấy, 417 câu VMMU và 500 câu EXAMS-V, và chỉ được chấm một lần. Tập Dự trữ gồm 697 câu EXAMS-V khác, để dành cho một lần kiểm định xác nhận. MMMU-Pro đã dùng nhiều khi phát triển nên chỉ là cột phụ.

Chỉ: cột "Chấm", rồi hàng "Trình tự chấm".

Chuyển: Câu hỏi một là chẩn đoán lỗi.

### Trang 15. Câu hỏi 1: lỗi của mô hình, 40 giây

Nói: Ô trái là loại lỗi trên 58 câu sai: nhiều nhất là thiếu kiến thức, 24 câu, và đọc sai hình, 19 câu; đọc sai chữ chỉ có 1 câu. Ô phải là các cách sửa trên 65 câu sai; vạch cam là một lần chạy lại, sửa được 15,4%. Cách tốt nhất sửa 30,8%, nhưng không qua hiệu chỉnh Holm. Đây là mẫu nhỏ, chỉ mang tính định hướng. Ngoài ra, lời giải dùng hết 12.000 token chỉ đúng 38,1% và chiếm 46,6% số câu sai, nên cần dự báo ngay khi đọc đề. Vì vậy, thay vì để mô hình tự sửa, tác tử nhận ra câu đáng ngờ rồi xử lý.

Chỉ: hai thanh dài nhất ở ô trái; vạch cam ở ô phải.

Số cần nhớ: 24 và 19 trên 58; 15,4% và 30,8%; 38,1% và 46,6%.

Chuyển: Nhưng không phải câu nào bị chấm sai cũng là lỗi của mô hình.

### Trang 16. Câu hỏi 1: lỗi của đáp án chuẩn, 45 giây

Nói: Phát hiện thứ hai là lỗi còn nằm ở đáp án chuẩn. Câu này của EXAMS-V hỏi Mn trong ion MnO4 trừ chuyển thành Mn hai cộng là bị oxi hóa hay bị khử. Mn đi từ cộng 7 xuống cộng 2, tức là bị khử, nhưng đáp án chuẩn lại chọn bị oxi hóa. Trong các câu nghi sai, VMMU có 15 trên 30 câu đáp án chuẩn sai, còn EXAMS-V có tới 103 trên 113, phần lớn ở môn Hóa. Ở môn Hóa của tập Dự trữ, Qwen bị tính sai 50,3% theo đáp án gốc, nhưng chỉ 19% theo nhãn đã kiểm. Một chuyên gia hóa học giải lại độc lập và xác nhận cả 30 câu rút kiểm. Mẫu ngẫu nhiên của chuyên gia còn cho thấy khoảng 30% câu Hóa có đáp án sai.

Chỉ: phương án cuối cùng trong ảnh là đáp án đúng.

Số cần nhớ: 15 trên 30; 103 trên 113, trong đó 84 câu Hóa; 50,3% và 19,0%; chuyên gia 30 trên 30; khoảng 30%.

Chuyển: Câu hỏi hai: các tín hiệu tự đánh giá tốt tới đâu.

### Trang 17. Câu hỏi 2: so sánh tín hiệu, 45 giây

Nói: Ô trái là AUROC của từng tín hiệu trên 1.612 câu VMMU và EXAMS-V, với nhãn đã kiểm. Ô phải là tỉ lệ sai khi chỉ trả lời 70% câu tự tin nhất. Trên nhãn này, bộ gộp năm công cụ cao nhất, AUROC 0,832, hơn Dò-sau 0,025. Nếu chỉ trả lời 70% câu thì tỉ lệ sai giảm từ 17,5% xuống 6,7%. Trong các công cụ đơn cần học, Dò-sau tốt nhất. Em xin nói rõ hai giới hạn. Cột nhãn đã kiểm chỉ mang tính mô tả. Theo đáp án gốc, tín hiệu tốt nhất chỉ đạt khoảng 0,75 đến 0,78, xác suất đáp án ngang Dò-sau, và giả thuyết đăng ký trước rằng bộ gộp hơn Dò-sau không đạt.

Chỉ: chấm xanh trên cùng ở ô trái; thanh xanh 6,7% và thanh cam 17,5% ở ô phải.

Số cần nhớ: 0,832; +0,025; 17,5% xuống 6,7%; theo đáp án gốc 0,75–0,78.

Chuyển: Câu hỏi ba: dùng độ tin cậy này để hành động thì được gì.

### Trang 18. Câu hỏi 3: chuyển câu lên Gemini, 40 giây

Nói: Câu hỏi thực tế là: phải chuyển bao nhiêu câu lên Gemini để thu hẹp ba phần tư khoảng cách độ chính xác giữa Qwen và Gemini. Với VMMU, đó là đưa độ chính xác từ 77,2% lên 91,6%. Thanh cam là chọn ngẫu nhiên, cần 74 đến 75% số câu. Tác tử là thanh xanh dương, chỉ cần 39% câu VMMU và 26% câu EXAMS-V, tức giảm 47% và 65%. Trên MMMU-Pro, tác tử ngang Dò-sau, cùng 53%. Giả thuyết đăng ký trước số 2, chọn câu theo độ bất định cho NLL thấp hơn chọn ngẫu nhiên, đạt với p sau hiệu chỉnh Holm là 0,008.

Chỉ: cặp thanh xanh dương và cam của VMMU, rồi của EXAMS-V.

Số cần nhớ: 39% và 26% so với 74% và 75%; giảm 47% và 65%; p Holm 0,008.

Chuyển: Hành động thứ hai là cấp ngân sách suy nghĩ, và phần này được chạy thật.

### Trang 19. Câu hỏi 3: cấp ngân sách khi chạy thật, 40 giây

Nói: Tác tử Kế hoạch được chạy thật hai lần theo kế hoạch đăng ký trước. Đối chứng là Hạn token: nghĩ tối đa một số token cố định, chưa xong thì chuyển lên, với cùng số câu chuyển lên. Lần 1, trên 400 câu, tác tử dùng 1.452 token mỗi câu so với 2.674, bớt 46%, với cùng độ chính xác 75,2%. Lần 2, trên 1.126 câu, tác tử bớt 25% token nhưng thấp hơn 2,6 điểm. Mức này nằm trong biên 5 điểm đã đăng ký nhưng có ý nghĩa thống kê, và phần lớn đến từ lời giải mới của lần chạy. Để Qwen nghĩ hết thì tốn 3.908 token mỗi câu và chỉ đúng 59,1%.

Chỉ: hai cặp thanh của lần 1 và lần 2; thanh xám cuối.

Số cần nhớ: 1.452 so với 2.674, cùng 75,2%; lần 2 bớt 25%, thấp hơn 2,6 điểm; 3.908 token, 59,1%.

Chuyển: Một câu hỏi tự nhiên là: tác tử có hơn một quy tắc ngưỡng đơn giản không?

### Trang 20. Câu hỏi 3: tác tử và quy tắc ngưỡng, 40 giây

Nói: Theo Chow, quyết định của tác tử cuối cùng cũng là so một xác suất với một ngưỡng. Khác biệt chỉ là ngưỡng lấy từ đâu: quy tắc dò ngưỡng trên nhãn, còn tác tử suy ra ngưỡng từ chi phí. Hình là hiệu lợi ích của tác tử trừ quy tắc, qua 50 lần chia đôi dữ liệu. Ở bốn hàng trên, chi phí lúc dò và lúc dùng như nhau, và hai bên ngang nhau, hiệu chỉ từ âm 0,004 đến 0,002. Ở bốn hàng dưới, chi phí đổi sau khi đặt ngưỡng, và quy tắc giữ ngưỡng cũ thua tác tử từ 0,018 đến 0,044. Biến thể cho giải lại tại chỗ trước khi chuyển lên thì không đạt.

Chỉ: bốn điểm sát vạch 0 ở trên, bốn điểm lệch phải ở dưới.

Số cần nhớ: từ −0,004 đến +0,002; từ 0,018 đến 0,044.

Chuyển: Câu hỏi cuối là các kết luận này có đứng vững không.

### Trang 21. Câu hỏi 4: ảnh hưởng của đáp án chuẩn sai, 40 giây

Nói: Ô trái cho thấy câu nghi đáp án sai chỉ chiếm 9 đến 11% số câu Qwen bị tính sai ở VMMU và MMMU-Pro, nhưng 32 đến 46% ở EXAMS-V. Hậu quả rõ nhất là ở giả thuyết 3 của kiểm định xác nhận: học thêm 500 câu EXAMS-V cũ làm Dò-sau tốt hơn hẳn, cộng 0,154, và được chấm là đạt. Nhưng khi tính câu nghi đáp án sai là Qwen đúng, hiệu này về 0. Bộ dò chỉ học cách nhận ra dạng đề có đáp án sai. Ô phải cho thấy AUROC của cùng một tín hiệu đổi mạnh khi sửa đáp án. Vì vậy, phải kiểm tra đáp án chuẩn trước khi kết luận.

Chỉ: hai thanh EXAMS-V dài nhất ở ô trái; các đường dốc lên ở ô phải.

Số cần nhớ: 9–11% so với 32–46%; +0,154 về 0.

Chuyển: Ngoài nhãn, em kiểm thêm khi đổi mô hình.

### Trang 22. Câu hỏi 4: năm mô hình và self-consistency, 40 giây

Nói: Em chạy lại toàn bộ quy trình trên bốn mô hình khác, với kế hoạch niêm phong trước: hai mô hình cùng họ Qwen, và hai mô hình khác họ là GLM-4.6V-Flash và Ministral 3. Kết quả là 13 trên 15 kiểm định đạt. Dò-sau là công cụ đơn tốt nhất ở cả năm mô hình, bộ gộp cao nhất ở bốn. Hai họ mới có AUROC thấp hơn, nhưng mọi mô hình chỉ cần chuyển lên 38 đến 56% số câu, so với 75% khi chọn ngẫu nhiên. So với self-consistency, tức giải nhiều lần, bộ gộp hơn 0,134 và 0,074 AUROC, mà chỉ tốn khoảng 1,26 lần một lời giải.

Chỉ: chấm xanh ở ô trái; các thanh ở ô phải so với vạch cam 75%.

Số cần nhớ: 13 trên 15; 38–56% so với 75%; +0,134 và +0,074; 1,26 lần.

Chuyển: Em xin tóm tắt.

### Trang 23. Chuyển phần, 3 giây

Nói: Phần cuối là kết luận.

### Trang 24. Kết luận, 45 giây

Nói: Câu trả lời cho bốn câu hỏi như sau. Một: lỗi nằm ở cả mô hình và bộ đề; lỗi của mô hình khó sửa ngay lúc giải, còn ở EXAMS-V, đáp án sai chiếm một phần ba đến gần một nửa số câu bị chấm sai. Hai: Dò-sau tốt nhất trong các công cụ cần học; theo đáp án gốc, AUROC tốt nhất khoảng 0,75 đến 0,78, còn trên nhãn đã kiểm, bộ gộp đạt 0,832. Ba: hành động theo độ tin cậy giảm một nửa đến hai phần ba số câu phải chuyển lên và bớt 25 đến 46% token; tác tử chỉ hơn quy tắc ngưỡng khi chi phí thay đổi. Bốn: kết luận về hành động đứng vững trên năm mô hình, nhưng nhãn sai từng tạo một kết quả đạt giả, nên phải kiểm đáp án chuẩn trước.

Chuyển: Khóa luận vẫn còn những hạn chế.

### Trang 25. Hạn chế và hướng phát triển, 28 giây

Nói: Hạn chế lớn nhất nằm ở nhãn. Nhãn mới được kiểm ở những câu nghi sai, phần lớn do trợ lý AI giải lại, và chuyên gia mới kiểm môn Hóa. Hai phần quyết định của tác tử mới được đánh giá riêng, chưa chạy trọn ba tầng trên cùng các câu. Hướng tiếp theo là kiểm đáp án cùng chuyên gia cho các môn khác, chạy trọn ba tầng, đọc trạng thái ngay trong máy chủ suy luận, và thay Gemini bằng một mô hình mở đủ mạnh.

### Trang 26. Tài liệu tham khảo, 2 giây

Lật qua, không cần nói.

### Trang 27. Cảm ơn, 10 giây

Nói: Em xin cảm ơn thầy cô và hội đồng đã lắng nghe. Mã nguồn, kết quả từng câu và các tệp đăng ký trước đều có trong kho mã. Em rất mong nhận được câu hỏi và góp ý của thầy cô.

## Bản rút gọn 10 phút

Giữ nguyên trang 4, 5, 11, 16, 17, 18, 19, 21 và 24. Các trang còn lại nói ngắn như sau.

- Trang 7: một câu. "Có bốn họ tín hiệu theo thời điểm đọc; bộ dò là hồi quy logistic đọc trạng thái ẩn."
- Trang 8: một câu. "Ta giữ câu chắc và chuyển câu đáng ngờ; AUROC đo việc xếp câu sai lên trước câu đúng."
- Trang 10: chỉ nói bốn ô ở dưới.
- Trang 12: một câu. "Mỗi câu có hai lần quyết định: cấp ngân sách trước khi nghĩ, chọn hành động sau khi trả lời."
- Trang 14: một câu. "917 câu Chấm chưa từng dùng, chấm một lần."
- Trang 15: nói 24 và 19 trên 58, rồi "không cách sửa nào hơn rõ rệt một lần chạy lại".
- Trang 20: chỉ nói câu "ngang khi chi phí cố định, hơn 0,018–0,044 khi chi phí đổi".
- Trang 22: nói 13 trên 15 và 38–56%.
- Trang 25: một câu về nhãn.

## Từ ngữ cần nói thống nhất

- "Chuyển lên": gửi câu sang Gemini. Không nói "gọi Gemini".
- "Dò-trước": bộ dò đọc ở cuối đề, trước khi nghĩ. "Dò-sau": bộ dò đọc ở dấu mở ngoặc của đáp án, lúc chốt.
- "Bộ gộp": hồi quy logistic gộp năm công cụ là Dò-trước, entropy, chữ của lời giải, Dò-sau và tự chấm.
- "Hạn token": quy tắc nghĩ tối đa một số token cố định rồi chuyển lên. "Tác tử Kế hoạch": tác tử chọn ngân sách theo lợi ích kỳ vọng.
- "Học, Chọn, Chấm, Dự trữ": bốn phần của bộ chuẩn.
- "Đáp án gốc": đáp án của bộ đề. "Nhãn đã kiểm": nhãn sau khi giải lại độc lập. "Quy tắc thay thế": tính câu nghi đáp án sai là Qwen đúng.

## Câu hỏi khó và trang dự phòng

Trang 28 là mục lục dự phòng, bấm được. Bấm chữ "dự phòng n" ở chân trang để quay về mục lục này.

Hỏi: Vì sao không huấn luyện lại mô hình cho tốt hơn?
Đáp: Mục tiêu là một tác tử áp dụng được cho các mô hình mở khác mà không cần tài nguyên huấn luyện. Tác tử chỉ đọc trạng thái ẩn, xác suất token và chữ của lời giải.

Hỏi: Bộ dò đọc ở đâu, vì sao lớp 24? Trang 30, 31.
Đáp: Lớp 24 trên 36 được chọn bằng luật viết trước, chỉ trên phần Học. Lớp 22 cao nhất, nhưng lớp 24 là lớp đã lưu duy nhất ngang mức cao nhất ở cả hai bộ dò, chỉ thấp hơn 0,006 và 0,020 AUROC.

Hỏi: Tác tử khác gì một chuỗi if-else hay một ngưỡng chỉnh tay? Trang 20, 34, 42.
Đáp: Theo Chow, ở chi phí cố định thì quyết định tối ưu đúng là một ngưỡng, và đo thật cho thấy quy tắc dò ngưỡng tốt ngang tác tử. Tác tử khác ở ba điểm. Ngưỡng suy ra từ chi phí nên tự đổi khi chi phí đổi, và khi đó quy tắc giữ ngưỡng cũ thua 0,018–0,044. Tác tử còn quyết định cả trước khi có câu trả lời. Cuối cùng, ba hành động dùng chung một xác suất sai.

Hỏi: Vì sao gọi là tác tử?
Đáp: Theo Russell và Norvig, tác tử cảm nhận môi trường qua cảm biến và tác động lên môi trường. Ở đây, cảm biến là các tín hiệu tự đánh giá. Hành động là cấp ngân sách, giữ, chuyển lên hoặc từ chối, và mỗi hành động được chọn theo lợi ích kỳ vọng.

Hỏi: Dò-sau cần đọc lại lời giải bằng bản đầy đủ của mô hình, vậy có tốn không? Trang 35, 49.
Đáp: Lượt đọc lại không sinh token mới. Tính cả lượt này, tác tử tốn khoảng 1,26 lần thời gian một lời giải, còn self-consistency ba lời giải tốn gấp 3. Hướng phát triển là đọc trạng thái ngay trong máy chủ suy luận để bỏ lượt đọc lại.

Hỏi: Nhãn đã kiểm do trợ lý AI giải lại, có thiên lệch không? Trang 46, 50.
Đáp: Có, và khóa luận nêu rõ. Chỉ câu Qwen bị chấm sai mới có thể được sửa, nên nhãn đã kiểm có lợi cho Qwen. Vì vậy, kết quả trên nhãn đã kiểm chỉ mang tính mô tả, còn kết luận chính dựa trên lần chấm một lần với đáp án gốc. Chuyên gia hóa học đã xác nhận 30 trên 30 câu, khoảng tin cậy 88,4–100%. Mẫu ngẫu nhiên của chuyên gia còn cho thấy bộ lọc bỏ sót, tức số câu được sửa chỉ là cận dưới.

Hỏi: Có chắc lỗi không nằm ở việc em đọc sai thứ tự phương án?
Đáp: Hai lần tải độc lập khớp ở cả 1.197 câu. Độ lệch giữa đáp án chuẩn và đáp án giải lại phân bố từ −3 đến +3 vị trí, không có xu hướng lệch đều một vị trí. Lý do người giải ghi lại đều dựa trên nội dung môn học.

Hỏi: Chuyển câu lên Gemini thì đề vẫn phải gửi ra ngoài, vậy lợi ích chạy tại chỗ còn không? Trang 41.
Đáp: Vẫn phải gửi 26–39% số câu, đây là cái giá có thật. Nếu đề không được phép rời máy, tác tử dùng chế độ từ chối có bảo đảm và chuyển câu cho người.

Hỏi: Bảo đảm mức sai có đúng không? Trang 41.
Đáp: Bảo đảm giữ được trên VMMU và trên EXAMS-V khi nhãn đã được sửa. Bảo đảm bị vượt trên EXAMS-V theo đáp án gốc, trên tập Dự trữ khi dữ liệu học không có EXAMS-V, và trên MMMU-Pro ở mức 20% và 30%. Mức tin cậy chỉ là danh nghĩa. Với bộ đề mới, cần chấm tay một mẫu câu để đặt lại ngưỡng.

Hỏi: Lần chạy thật thứ hai thấp hơn 2,6 điểm, vậy tác tử có làm giảm độ chính xác không?
Đáp: Mức giảm có ý nghĩa thống kê nên em không nói là giữ nguyên. Phân tích sau khi chấm tách mức chênh thành 2,1 điểm do lời giải mới của lần chạy và 0,6 điểm do Gemini được gọi thật. Khi phát lại đúng các quyết định đó trên lời giải đã lưu, tác tử đúng 69,3% so với 69,4% của Hạn token.

Hỏi: Tập Dự trữ cho AUROC 0,85, sao em nói phần lớn do nhãn? Trang 45, 47.
Đáp: Khi tính câu nghi đáp án sai là Qwen đúng, tỉ lệ Qwen sai giảm từ 0,209 xuống 0,099, và các hiệu của ba giả thuyết gần như biến mất. Bộ dò học có EXAMS-V cũ nhận ra câu nghi đáp án sai với AUROC 0,832, không có thì 0,553. Với câu Qwen sai thật, cả hai cùng 0,851.

Hỏi: Có rò rỉ dữ liệu giữa các phần không? Trang 37.
Đáp: Phần Chấm chỉ gồm câu chưa từng có lời giải trong lúc phát triển. Câu VMMU được xếp theo mã đề nên câu cùng đề nằm cùng phần, và nửa câu VMMU chưa dùng bị chặn bằng mã. Ở tập Dự trữ, khi so ảnh và trạng thái ẩn rồi xem bằng mắt các cặp gần nhất, chỉ 7 câu, tức 1%, có câu cùng đề bài trong 500 câu cũ.

Hỏi: Sao không dùng một mô hình mở chạy tại chỗ để kiểm thay Gemini? Trang 44.
Đáp: Em đã thử OCR rồi giải lại, Gemma 4 12B giải độc lập, VisualPRM chấm từng bước và một giám khảo khác họ. Không nguồn nào đạt điều kiện viết trước là tăng ít nhất 0,02 AUROC với khoảng tin cậy trên 0. Trên các câu khó, Gemma chỉ đúng 70,1%, còn Gemini đúng 94,8%.

Hỏi: Sao không dừng sớm khi đang nghĩ?
Đáp: Đó là một giả thuyết đã đăng ký trước và không đạt. Ở mốc 1.024 token, bộ dò đoán lời giải không hội tụ đạt 0,716 so với 0,685 của đối chứng, nhưng p Holm bằng 0,21. Ngược lại, dự báo ngay khi đọc đề đạt AUROC 0,836–0,921 ở cả sáu bối cảnh, nên tác tử cấp ngân sách trước khi nghĩ.

Hỏi: Trên mô hình khác, tại sao có hai kiểm định không đạt? Trang 48.
Đáp: Mô hình Instruct trả lời thẳng, trung vị chỉ 4 token, nên các công cụ đọc lời giải mang ít thông tin và gộp lại chỉ thêm nhiễu. Ở GLM, entropy tốt gần bằng Dò-sau, 0,739 so với 0,754, nên giả thuyết Dò-sau hơn entropy không đạt. Dù vậy, ở GLM bộ gộp hơn Dò-sau có ý nghĩa.

Hỏi: Định nghĩa AURC, ECE, NLL? Trang 36.

Hỏi: Đóng góp chính của khóa luận là gì?
Đáp: Có năm đóng góp. Một là quy trình chẩn đoán tách lỗi của mô hình khỏi lỗi của bộ đề. Hai là phép so sánh các tín hiệu tự đánh giá trên cùng các câu, ở hai ngôn ngữ và năm mô hình. Ba là tác tử ba tầng dùng một xác suất sai chung cho ba hành động. Bốn là bằng chứng rằng hành động theo độ tin cậy tốt hơn cách làm không dùng độ tin cậy. Năm là phép so trực tiếp giữa tác tử và quy tắc ngưỡng.

## Cách tập

1. Lần 1: đọc to toàn bộ kịch bản theo slide, không bấm giờ. Đánh dấu câu nào nói vấp.
2. Lần 2: chỉ nhìn tiêu đề slide, nói lại ý bằng lời của mình. Tiêu đề mỗi trang chính là câu kết luận của trang đó.
3. Lần 3: bấm giờ. Mốc kiểm tra là trang 13 trước 6:00 và trang 23 trước 12:00.
4. Tập riêng các câu chuyển, vì chúng giữ cho bài nói liền mạch.
5. Tập trả lời phần hỏi đáp bằng cách mở đúng trang dự phòng từ trang 28.
