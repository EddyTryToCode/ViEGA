# Ghi chú bản nháp khóa luận — lần 1 (12/10/2026)

**Biên dịch:** `latexmk -pdf main` hoặc `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
LaTeX đã cài: TinyTeX (`~/.TinyTeX/bin/x86_64-linux`, thêm vào PATH). Dùng pdfLaTeX + gói `vietnam`, giống mẫu của trường.

## Cấu trúc (theo "Một số gợi ý về trình bày khóa luận tốt nghiệp", Nguyễn Việt Hà)
| Phần | Tệp | Ghi chú theo hướng dẫn |
|---|---|---|
| Bìa, bìa phụ | `content/cover*.tex` | Đã có tên cán bộ hướng dẫn và đồng hướng dẫn |
| Lời cảm ơn | `content/loi_cam_on.tex` | **Sinh viên tự viết**, không dùng AI |
| Tóm tắt | `content/tom_tat.tex` | Ngôi thứ ba ("Khóa luận…") nhất quán; gồm bối cảnh, phương pháp, kết quả, đánh giá |
| Lời cam đoan | `content/loi_cam_doan.tex` | Có câu khai báo dùng AI, trỏ tới Phụ lục A |
| Ch.1 Mở đầu | `chuong1.tex` | 3–5 trang; trích dẫn dày ở phần bối cảnh; không nêu chi tiết thực nghiệm |
| Ch.2 Cơ sở lý thuyết | `chuong2.tex` | ≤ 10 trang; tự diễn đạt, có trích dẫn, có nêu chỗ khóa luận kế thừa |
| Ch.3 Phương pháp chẩn đoán | `chuong3.tex` | Định nghĩa bài toán + ví dụ + phân tích ưu và nhược điểm |
| Ch.4 Tác tử ViEGA | `chuong4.tex` | Tách rõ phần kế thừa và phần đề xuất; có nêu độ phức tạp |
| Ch.5 Thực nghiệm | `chuong5.tex` | Môi trường, dữ liệu, kết quả thống kê, ví dụ, thảo luận; viết "tôi đã…" |
| Ch.6 Kết luận | `chuong6.tex` | Rút ra kết luận, nêu hạn chế và hướng phát triển; không chỉ kể lại việc đã làm |
| Phụ lục A, B | `phu_luc.tex` | Khai báo dùng AI; bảng nguồn của từng kết quả |

Các quy ước đã áp dụng:
- Tiêu đề bảng đặt trên bảng, không có dấu chấm. Tiêu đề hình đặt dưới hình, có dấu chấm.
- Cỡ chữ trong bảng nhỏ hơn thân bài.
- Mọi hình được vẽ lại bằng TikZ/pgfplots từ số liệu của chính đề tài, không có ảnh chụp từ tài liệu khác.
- Tài liệu tham khảo đánh số theo thứ tự xuất hiện (`unsrt`).
- Ngôi thứ nhất "tôi" dùng cho việc của mình, ngôi thứ ba dùng cho công trình của người khác. Chương 1 và các chương phương pháp dùng thời hiện tại; chương thực nghiệm và kết luận dùng thời quá khứ.

## Tên gọi chuẩn (12/10)
Khóa luận và slide không dùng mã một chữ cái (C0–C4, V0–V2, I2/I5/I7, tập H/T/F/X/M, H1–H4, E1–E8, P0–P7). Mọi tên được định nghĩa một lần trong `content/ky_hieu.tex`, và cả `main.tex` lẫn `slides/slides.tex` đều dùng tệp này: sửa ở đó là đổi ở mọi nơi. Bảng tương ứng với mã cũ trong kho mã nằm ở trang "Danh mục thuật ngữ và tên gọi" (Bảng 1), và slide 3 là bảng tên gọi.
- Thang: Gốc, Chạy lại (mốc), Tách chữ, Tách chữ + mô tả, Mô tả thay ảnh, Bỏ hình.
- Tập: Phát triển (210), Kiểm tra (200), Câu sai (200), Cạn ngân sách (550), MMMU-150.
- Can thiệp (đủ 10, I0–I9): Chạy lại, Nhắc chốt đáp án (chưa chạy), Khung lập luận, Tự đọc chữ và Tự phóng to (hủy 07/10), Tự mô tả ảnh, Hỏi Gemini, Nghĩ gấp đôi, Nhớ câu giống, Nhớ ngẫu nhiên. Xem Bảng 3.3 và slide "Toàn bộ 10 can thiệp".
- Thư mục đợt chạy E1–E9: Bảng B.2 ở Phụ lục B.
- Tác tử: ViEGA-Luật, ViEGA-Nhãn, ViEGA-Tự học, ViEGA-Dò.
- Tín hiệu đi cặp: Dò-trước với p_trước (trước khi suy nghĩ), Dò-sau với p_sau (sau khi suy nghĩ), thêm Dò-giữa.
- Giả thuyết: Chính-1/2, Lặp-1/2, Phiếu-1/2, Thích nghi-1/2/3.

## Việc bạn PHẢI làm trước khi nộp (chữ đỏ `[CẦN BỔ SUNG]` trong PDF)
1. ~~Điền tên cán bộ hướng dẫn~~: đã điền TS. Nguyễn Việt Hà (hướng dẫn) và ThS. Nguyễn Thị Thùy Linh (đồng hướng dẫn) vào bìa phụ, lời cam đoan và slide.
2. Tự viết lời cảm ơn.
3. Điền tổng chi phí tiền mặt (Mục 5.1).
4. Phụ lục A: mô tả trung thực mức độ bạn đã tự viết lại và kiểm tra từng chương.
5. Đường dẫn GitHub (Phụ lục B), nếu công khai mã nguồn.
6. **Gán nhãn còn dở (19/10):** đã duyệt đủ 100 nhãn (`diagnosis/annotations_v2/exports/review_Quyen_2026-10-061218.csv`), nhưng:
   - gói 30 câu cho người gán thứ hai (`/home/host/vmmu-thesis/handoff/for_classmate_annotation.zip`) chưa có CSV gửi lại → chưa có κ giữa hai người gán;
   - 20 câu "gán mù" (số trong `claude/blind_holdout_numbers.json`) chưa làm; vì đã duyệt cả 100 nhãn nên 20 câu này không còn mù, không dùng được nữa;
   - gán lại 30 câu để đo độ ổn định (`manifest.csv`, cột `reannotation`) chưa làm.
   Có CSV của người thứ hai thì bổ sung κ vào Mục 3.6 và Chương 6.
7. Kiểm tra lại ngành trên bìa ("Trí tuệ nhân tạo" lấy từ mẫu) và mã sinh viên nếu trường yêu cầu.

## Đạo văn và sử dụng AI — lưu ý
- **Bản nháp này do trợ lý AI soạn từ kết quả thí nghiệm của bạn.** Tài liệu hướng dẫn yêu cầu sinh viên trình bày "bằng các câu văn của mình tự viết". Vì vậy bạn cần đọc, hiểu và **viết lại theo giọng văn của mình**, nhất là Chương 1, 2 và 6. Đồng thời khai báo đúng mức độ dùng AI ở Phụ lục A.
- Văn bản trong bản nháp được viết mới, không chép từ bài báo nào. Ở mức chi tiết, các trích dẫn chỉ dựa trên phần **tóm tắt (abstract)** của bài gốc. Trước khi nêu thêm số liệu của bài khác, cần đọc bản đầy đủ.
- Cả 49 mục trong `refs.bib` đã được kiểm tra lại ngày 12/10 qua arXiv API: mã arXiv, tên bài, tác giả đầu và năm đều khớp, không có mục nào bịa.
- Lần sửa thứ 3 (19/10) thêm 13 bài có dẫn chứng cho các kết luận (tự sửa lỗi, nghĩ lâu hơn, bộ dò, điểm yếu thị giác, kiến thức hiếm). Mã arXiv, tên bài và tác giả đều đã đối chiếu trên arxiv.org; nay có **37** tài liệu được trích dẫn.
- Lần sửa thứ 2 (12/10) giảm số tài liệu được trích dẫn từ 33 xuống **24**. Chỉ giữ những bài khóa luận thực sự dùng: mô hình, bộ dữ liệu, phương pháp được kế thừa, tín hiệu được đo, và công trình gần nhất. Đã bỏ các trích dẫn mang tính trang trí (Transformer, ViT, các bài về router hay cascade không dùng tới…). Mỗi câu có trích dẫn đã được đối chiếu với abstract của bài gốc. Các mục thừa vẫn nằm trong `refs.bib` nhưng không hiện trong PDF.
- Văn phong (lần sửa thứ 2): bỏ đề mục in đậm đầu đoạn, bỏ các chuỗi "Thứ nhất / Thứ hai / Thứ ba", bỏ các cụm như "Đáng chú ý", "Điều này cho thấy", bỏ các ẩn dụ đặt trong ngoặc kép, gộp các danh sách gạch đầu dòng thành văn xuôi, và cắt các đoạn lan man (ngôn ngữ câu lệnh, chi tiết phụ của phần tự thích nghi). Bạn vẫn cần đọc lại và viết theo giọng của mình.
- Luật Trí tuệ nhân tạo số 134/2025/QH15 có hiệu lực từ 01/3/2026. Bộ GD&ĐT có dự thảo yêu cầu công bố việc dùng AI trong học tập và nghiên cứu, và coi việc nhờ AI làm thay là vi phạm liêm chính. Mình **chưa tìm thấy** quy định chính thức riêng của Trường ĐH Công nghệ về AI trong khóa luận. **Hãy hỏi Khoa hoặc giảng viên hướng dẫn** về quy định và ngưỡng kiểm tra trùng lặp (nếu trường dùng phần mềm kiểm tra đạo văn).
- Nhãn lỗi do LLM đề xuất và bạn duyệt. Không được trình bày nhãn này như nhãn người gán độc lập (đã viết đúng như vậy trong Mục 3.6 và 5.3.6).
