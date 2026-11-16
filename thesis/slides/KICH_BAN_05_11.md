# Kịch bản nói — báo cáo tiến độ thứ Năm 05/11/2026 (khớp `tien_do_05_11.pdf`: 24 trang chính + 21 trang Dự phòng)

Khoảng **21 phút**. Mạch duy nhất: mô hình cần tự biết khi nào không đáng tin → làm lại mọi thứ trên **một bộ chuẩn** → tín hiệu nội bộ tốt nhất là Dò-sau, gộp thêm không hơn → giá trị thật nằm ở việc **quyết định khi nào hỏi bên ngoài** → thử nguồn ngoài chạy tại chỗ, chưa được → xin góp ý định vị.

Mỗi trang: **câu mở** → số cần nói → **câu chuyển**. Số phút trong ngoặc là mức nên giữ; cột "đồng hồ" là thời điểm nên đang ở.

Nguyên tắc ít bị hỏi vặn: **tự nói điểm yếu trước** (trang 15, 17, 19, 20), luôn nói "so với cái gì, trên bao nhiêu câu", không nói quá mức. Khi bị hỏi, mở đúng trang Dự phòng (DP 1 là mục lục bấm được; bấm số "DP n" ở chân trang để quay lại).

## Dòng thời gian

| Đồng hồ | Phần | Trang | Mục tiêu |
|---|---|---|---|
| 0:00–4:00 | Mở đầu, động lực, dữ liệu | 1–5 | Một vấn đề, một câu hỏi nghiên cứu, ba bộ đề |
| 4:00–8:00 | Hành trình, bộ chuẩn | 6–8 | Vì sao làm lại; chia ra sao, vì sao, vì sao không dùng hết |
| 8:00–12:00 | Kiến trúc, công cụ | 9–13 | Tác tử gồm gì; vì sao lớp 24; bộ dò thấy gì |
| 12:00–16:00 | Kết quả phần Chấm | 14–17 | Hai giả thuyết; hành động thật; điều chưa đạt |
| 16:00–19:00 | Đang thử: nguồn ngoài | 18–21 | Vì sao; OCR; Gemma; dùng mô hình ngoài có ý nghĩa không |
| 19:00–21:00 | Tổng kết | 22–24 | Đóng góp, giới hạn, xin góp ý |

---

## Mở đầu (trang 1–3, ~1 phút 30)
**2. Tóm tắt trong một trang.** Đọc khung trên: "Qwen đọc đề thi in trong ảnh, sai 24 đến 44% số câu mà không tự báo. Em xây một tác tử ước lượng xác suất sai của từng câu từ chính mô hình, rồi quyết định trả lời hay kiểm bằng nguồn ngoài." Rồi đọc bốn dòng kết quả, mỗi dòng một câu, **nói rõ dòng 2 và dòng 4 là không đạt**. Câu chốt ở cuối: "Tín hiệu nội bộ dừng ở khoảng 0,75 đến 0,80; giá trị của tác tử là biết khi nào cần hỏi."

**3. Nội dung và thời lượng.** Chỉ lướt thanh thời gian, không đọc bảng.
→ "Em bắt đầu từ lý do cần tác tử."

## Động lực (trang 4, ~1 phút 30)
**4.** Bên trái: một câu VMMU, đề, hình và phương án nằm trong một ảnh. Bảng dưới: Qwen 75,8% (VMMU), 71,0% (EXAMS-V), 55,6% (MMMU-Pro); Gemini 95,0% và 84,0%.
Ba lý do, mỗi lý do một câu: sai mà tự tin nguy hiểm hơn từ chối (dự đoán có chọn lọc); mô hình lớn đúng hơn nhưng phải gửi đề ra ngoài; độ tự tin của chính mô hình kém (0,697 so với bộ dò 0,756, kết quả đăng ký trước 09/10).
Đọc câu hỏi nghiên cứu trong khung đỏ.
→ "Trước khi vào kết quả, em nói ngắn đã đi qua những bước nào."

## Dữ liệu (trang 5, ~1 phút)
**5. Dữ liệu.** "Em dùng ba bộ đề, câu hỏi đều in trong ảnh." VMMU 2.548 câu, 468 đề, 7 nhóm môn (có Lái xe và IQ): đúng tên đề tài. MMMU-Pro vision 1.730 câu, 30 môn đại học: cùng dạng, thêm nhãn để học. EXAMS-V: lấy 500 trong 1.197 câu tiếng Anh, nguồn đề mới hoàn toàn, chỉ dùng để chấm, đo chuyển giao. Nhấn: mỗi câu cần một lời giải đầy đủ và một lượt đọc trạng thái ẩn, nên mỗi câu tốn tiền GPU.
→ "Dữ liệu này được chia thế nào, em kể từ hành trình."

## Hành trình và bộ chuẩn (trang 6–8, ~3 phút 30)
**6. Hành trình.** Mỗi ô một câu. Nhấn ô vàng: "Góp ý 29/10 là động lực rời rạc, và em tự phát hiện số trên các tập khác nhau không so được; đề VMMU còn bị chia đôi giữa học và kiểm, Dò-sau giảm từ 0,824 xuống 0,799 khi bỏ câu cùng đề. Vì vậy từ 01/11 em làm lại trên một bộ chuẩn." Không giải thích lại các thí nghiệm cũ; nếu hỏi thì mở DP 3.

**7. Bộ chuẩn.** Ba phần **Học / Chọn / Chấm**, chia theo **đề**. Hai tập sạch: VMMU 417 câu chưa từng có lời giải, EXAMS-V 500 câu chưa từng dùng; MMMU-Pro chỉ là phụ vì đã lộ. Thước đo: AUROC, AURC, đúng khi giữ 50/70/90%, ECE, NLL; khoảng tin cậy lấy mẫu lại theo đề. Chỉ vào dải dưới: "Học, Chọn, khóa bằng sha256, chấm một lần."
→ "Câu hỏi tự nhiên là: sao lại chia thế, và sao không dùng hết?"

**8. Vì sao chia thế, vì sao không dùng hết.** Đi theo bảng trái: 436 / 206 / 417 câu cho ba phần; 1.038 câu bỏ vì đã dùng trước nhưng nằm trong đề của phần Chấm (giữ đề không bị chia); 360 câu chưa có lời giải (sinh thêm tốn tiền); 91 câu tập Câu sai bị loại vì được chọn theo kết quả nên nhãn lệch. MMMU-Pro dùng hết.
Bên phải, trả lời ba câu "có cần không": Học cần vì bộ dò phải học; Chọn cần vì có 36 lớp và nhiều công cụ để chọn, và chọn trên phần chấm thì thổi phồng (0,866 xuống 0,804); Chấm cần và chỉ dùng một lần. Chia theo đề vì câu cùng đề giống nhau (0,824 còn 0,799). Tỉ lệ chốt trước, ưu tiên phần Chấm đủ lớn; thêm câu học chỉ thêm 0,016 / 0,043 nên không phải nút thắt.
→ "Trên bộ chuẩn đó, tác tử gồm những gì?"

## Kiến trúc và công cụ (trang 9–13, ~5 phút)
**9. Kiến trúc.** Đi từ trái sang phải: Qwen đọc đề → nghĩ → chốt "Đáp án: {X}". Ba điểm đặt cảm biến: Dò-trước (miễn phí), entropy và chữ của lời giải (miễn phí), Dò-sau và tự chấm (một lượt đọc lại). Bộ gộp là hồi quy logistic, cho ra P(sai). Ba hành động: trả lời, kiểm bằng nguồn ngoài, từ chối. Một câu phân biệt với 29/10: "Lần trước tác tử lập ngân sách suy nghĩ; lần này tác tử đánh giá câu trả lời cuối."

**10. Công cụ.** "Mỗi công cụ em lấy ý tưởng từ một hướng đã công bố, có lý do riêng." Đọc 3 dòng: Dò-sau 0,801 tốt nhất, tự chấm (P(True)) 0,776, entropy (DeepConf) 0,755. Rồi nhóm bỏ: giám khảo Granite chỉ thêm +0,001, gác cổng 2B/4B kém rõ, bộ dò chú ý (ReLope) thua Dò-sau. Dòng cuối: so đáp án Gemini 0,891, là nguồn ngoài.

**11. Vì sao lớp 24.** "Đây là câu em chắc chắn sẽ bị hỏi." Đường xanh MMMU-Pro, đường cam VMMU, 36 lớp, chỉ dùng phần Học. Vùng xanh là các lớp không tách được khỏi lớp tốt nhất ở cả hai ngôn ngữ. Luật chốt trước chọn 24. Trên phần Chọn: lớp 24 0,802, hơn lớp 16 +0,012 nhưng khoảng tin cậy chứa 0. Câu chốt: "Lớp giữa–sau là vùng phẳng, không có lớp vàng."

**12. Đủ thông tin chưa.** Tiêu chí: không cách đọc nào thêm được +0,02 ở cả hai ngôn ngữ. Đọc ba dòng: trung bình các lớp +0,008/+0,026, mỗi câu tự chọn lớp âm, bộ dò chú ý +0,001. Bảng phải: thông tin dồn vào lúc chốt đáp án (0,804/0,770). Nói bài học: so trong không gian chiếu 512 chiều làm bộ dò chú ý trông hơn, so với Dò-sau đầy đủ thì thua.

**13. Bộ dò thấy gì.** Đọc dải 4 ô. Hai số: bỏ hình hay bỏ chữ đều giảm (0,708 → 0,647/0,650); che hình mà giữ lời giải thì đáp án giữ nguyên 97,4%. "Vì vậy đọc ở lúc chốt là đúng chỗ, và công cụ đo độ nhạy với hình không thêm gì."
→ "Giờ là kết quả chấm một lần."

## Kết quả phần Chấm (trang 14–17, ~4 phút)
**14. Bảng Chấm.** Nhấn: học lại trên Học + Chọn, khóa sha256 trước khi đọc nhãn. Dò-sau lớp 24: 0,743 gộp, AURC 0,132 thấp nhất. Chuyển sang đề mới được: Dò-sau và tự chấm khoảng 0,74 trên EXAMS-V. Không chuyển được: entropy 0,598, số token 0,523.

**15. Hai giả thuyết.** Giả thuyết 1 **không đạt**: AURC +0,012, p Holm 0,93. Lý do: trên VMMU tác tử hơn (0,804 so với 0,784) nhưng EXAMS-V kém; các công cụ trùng thông tin. "Trên phần Chọn em đã ghi trước là giả thuyết này có thể không đạt, và em không sửa nó." Giả thuyết 2 **đạt**: NLL −0,047, p Holm 0,008.

**16. Hành động thật.** Biểu đồ: chuyển 30% câu sang Gemini thì 86,6% so với ngẫu nhiên 81,5%; chuyển 50% thì 92,8%, gần Gemini 95,0%. **Tự nói về chi phí**: Gemini rẻ hơn Qwen thuê GPU, nên lý do dùng là không gửi mọi đề ra ngoài và chạy tại chỗ, không phải tiết kiệm tiền.

**17. Điều chưa đạt.** Bốn điểm, mỗi điểm một câu: bảo đảm mức sai vỡ trên EXAMS-V (cho phép 10%, thực tế 16,4%); entropy không chuyển; giảm từ Chọn xuống Chấm; nhãn có nhiễu khoảng 0,02.
→ "Vì tín hiệu nội bộ chạm trần, sau Test em thử tìm nguồn kiểm chứng ngoài."

## Đang thử: nguồn kiểm chứng ngoài (trang 18–21, ~3 phút)
**18. Vì sao.** Dải 4 ô. Ba bằng chứng trần: trùng thông tin, thêm dữ liệu tăng chậm, nhãn nhiễu nhỏ. Ba ý loại với chi phí 0: kiểm phép tính 0,47/0,51, ngân hàng đề không có câu trùng, chạy lại y nguyên không thêm gì.

**19. OCR.** "Giả định: nếu Qwen đọc sai đề, đưa chữ do công cụ khác đọc sẽ làm đáp án đổi." OCR rất tốt (số đúng trung vị 1,0). Nhưng trên toàn bộ phần Chọn chỉ +0,007, bằng chạy lại; mức +0,058 trước đó đến từ 96 câu. **Không chạy phần Chấm.**

**20. Gemma.** Trên 139 câu Chọn +0,071; trên 200 câu khó nhất của phần Chấm không đổi (AURC +0,003, p 0,78). Gemma không chốt được 29–44% số câu; trên câu khó nó cũng không gần Gemini (0,701 so với 0,917). Chỉ chạy được 200/917 câu vì hết ngân sách GPU.

**21. Mô hình ngoài có ý nghĩa không.** Đọc hai khối: là đóng góp chính thì ít ý nghĩa; là công cụ được gọi thì có, vì đóng góp nằm ở quyết định khi nào gọi (bài toán "học khi nào nhường cho chuyên gia"). Đọc khung xanh định vị.
→ "Em tổng kết."

## Tổng kết (trang 22–24, ~2 phút)
**22. Đóng góp và giới hạn.** Đọc cột "Mức": ba mạnh hoặc đạt, ba không. Nói rõ phần kế thừa và phần của đề tài.

**23. Việc còn lại và xin góp ý.** Bốn câu hỏi xin thầy cô, đặc biệt câu 1 (định vị) và câu 3 (gọi Gemini cho EXAMS-V, khoảng 2,3 USD).

**24. Cảm ơn.**

---

## Câu hỏi khó → trang mở
| Câu hỏi | Mở |
|---|---|
| Sao không dùng hết dữ liệu; có cần đủ ba phần; sao chia theo đề? | Trang 8 |
| Sao không chấm thẳng trên trọn một benchmark? EXAMS-V có tập test riêng sao không dùng? | DP 19 |
| Vì sao 500 câu? | DP 20 |
| Tập test tự chế, baseline tự dựng thì có ý nghĩa ngoài đề tài? | DP 21 |
| Vì sao lớp 24, sao không lớp 28 (cao nhất trên Chọn)? | Trang 11, DP 4: luật chốt trước, không chọn theo Chọn |
| Làm sao biết một vector là đủ? | Trang 12 |
| Bộ dò chỉ đọc chữ in trong ảnh? | Trang 13 |
| Tác tử không hơn Dò-sau thì để làm gì? | Trang 15–16, 21 |
| Sao không gọi Gemini mọi câu? | Trang 16 (chi phí, không gửi đề ra ngoài) |
| Test đã mở, Gemma có hợp lệ? | DP 14 (đăng ký mới, lấy đúng 200 câu đầu theo thứ tự cố định) |
| Số trên Chọn cao hơn Chấm? | Trang 17, DP 5 |
| Kết quả +0,058 của OCR đâu? | DP 12 |
| Tốn bao nhiêu tiền? | DP 15 |
| Có rò rỉ dữ liệu không? | DP 16 |
| Tài liệu cho từng công cụ? | DP 18 (những mục ghi "cần đối chiếu bản gốc" phải kiểm trước khi đưa vào khóa luận) |

## Trả lời mẫu cho các câu hỏi về dữ liệu (nói trong khoảng 30 giây mỗi câu)

**"Sao lại lấy benchmark ra mổ xẻ, không chạy thẳng trên một benchmark tử tế?"**
"Dạ, các benchmark này được làm để đo độ chính xác của mô hình, nên chỉ có đề và đáp án. Đề tài của em đo một việc khác: đoán trước câu nào Qwen sai. Nhãn đó chỉ có sau khi chạy đúng Qwen, đúng bản lượng tử, đúng câu lệnh, nên không benchmark nào có sẵn. Hơn nữa bộ dò và bộ gộp phải học, mà chấm trên chính câu đã học là tự lừa, nên phải tách. Các công trình bộ dò như Azaria và Mitchell hay ReLope cũng làm như vậy. Em có cả hai cách: chạy trọn benchmark bằng kiểm định chéo (20/10, Dò-trước trên 2.548 câu VMMU đạt 0,752), và một benchmark không mổ xẻ là EXAMS-V, không học hay chọn gì trên đó, chỉ chấm. Trên EXAMS-V, Dò-sau vẫn đạt 0,741 còn entropy rơi xuống 0,598; đó là lý do việc tách có ý nghĩa." → mở DP 19.

**"Sao không chấm trên cả VMMU?"**
"1.680 câu VMMU đã được dùng trong lúc phát triển trước 02/11. Chấm lại chúng là học tủ. Chỉ 417 câu chưa từng có lời giải và thuộc các đề không dùng để học, nên phần Chấm VMMU là đúng 417 câu đó, không phải con số em chọn." → trang 8.

**"Tại sao lại là 500 câu?"**
"Có bốn lý do. Một, mỗi câu phải chạy một lời giải đầy đủ; 917 câu Chấm đã tốn khoảng 11,6 USD. Hai, kết luận của em là so hai phương pháp trên cùng câu; với 917 câu, khoảng tin cậy của hiệu AUROC là ±0,021, đủ hẹp. Một AUROC đơn có ±0,05, và muốn hẹp đi một nửa phải tăng gấp bốn số câu. Ba, 500 gần bằng 417 câu VMMU nên hai ngôn ngữ cân nhau khi gộp. Bốn, em để dành 697 câu EXAMS-V chưa động tới cho một lần kiểm định xác nhận." → mở DP 20.

**"Giả thuyết 1 không đạt có phải do ít câu?"**
"Dạ không ạ. Hiệu đi ngược chiều: tác tử kém hơn Dò-sau 0,012 AURC. Muốn thấy được một hiệu cỡ 0,012 phải cần khoảng 3.000 đến 3.700 câu, mà thêm câu cũng không đổi chiều kết quả."

**"EXAMS-V có tập test riêng, sao em lấy cả câu thuộc tập train của họ?"**
"Em không học gì trên EXAMS-V, nên với bộ dò mọi câu đều mới. Tách train/test của EXAMS-V dành cho mô hình được tinh chỉnh trên bộ đó. 500 câu lấy theo luật chốt trước khi chạy: lấy hết 175 câu có hình, phần còn lại chia đều theo môn. Nếu thầy cô muốn, có thể báo riêng 81 câu thuộc tập test chính thức." (Chưa tính số riêng cho 81 câu này; chỉ nói nếu được hỏi.)

**"Sao câu lệnh tiếng Việt cho đề tiếng Anh?"**
"Để mọi bộ đề chỉ khác nhau ở đề, không khác câu lệnh. Em đã thử câu lệnh tiếng Anh (09/10): độ chính xác không đổi. Vì vậy số của em không so trực tiếp với bảng xếp hạng công bố."

**"Không bài báo nào đo trên tập test tự chế như em; baseline cũng tự dựng, thì kết quả có ý nghĩa ngoài đề tài không?"**
"Dạ, trong bài toán đoán lỗi mô hình, nhãn 'mô hình sai' không có sẵn ở benchmark nào. Mọi bài như Kadavath, Azaria và Mitchell, ReLope đều chạy mô hình của họ trên dữ liệu công khai để tạo nhãn, rồi chia học và chấm như em. Đề của em lấy từ ba benchmark đã công bố; phần Chấm là tập con chọn theo luật ghi trước. Dùng tập con 500 câu vì chi phí cũng là thông lệ, ví dụ MATH-500. Tập con không bị chọn cho đẹp: Dò-sau trên 500 câu MMMU-Pro đạt 0,767, trên trọn 1.730 câu là 0,777. Baseline em cài theo đúng bài gốc (P(True), DeepConf, số token) và so trên cùng câu, thêm một mốc ngoài mạnh là Gemini. Thứ chuyển được sang bài toán khác không phải con số tuyệt đối mà là thứ hạng: số token luôn cuối, entropy luôn trong nhóm cuối, Dò-sau luôn đứng đầu các công cụ đơn ở cả ba bộ. Ngoài ra là quy trình, và chi phí áp sang mô hình mới chỉ vài trăm câu có nhãn. Em sẽ công bố danh sách câu, nhãn và điểm để người khác so trên đúng các câu này." → mở DP 21.
