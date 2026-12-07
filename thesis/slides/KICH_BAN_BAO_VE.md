# Kịch bản nói: bảo vệ khóa luận

Khớp `bao_ve.pdf`: 32 trang chính, gồm 6 trang mục lục, và 16 trang dự phòng. Quy định của trường là trình bày 12–15 phút; kịch bản này nhắm khoảng 14 phút, trung bình khoảng 32 giây mỗi trang.

Mỗi trang: một câu mở nói kết luận, một hoặc hai con số, một câu chuyển. Tự nói điểm yếu trước khi bị hỏi. Khi bị hỏi, mở trang dự phòng: trang 33 là mục lục bấm được; bấm chữ "dự phòng n" ở chân trang để quay lại mục lục.

## Dòng thời gian

| Đồng hồ | Phần | Trang |
|---|---|---|
| 0:00–0:30 | Tên đề tài, mục lục | 1–2 |
| 0:30–2:00 | 1. Đặt vấn đề | 3–5 |
| 2:00–3:30 | 2. Cơ sở lý thuyết | 6–9 |
| 3:30–7:00 | 3. Phương pháp đề xuất: khảo sát lỗi, pipeline, tác tử | 10–17 |
| 7:00–13:00 | 4. Thực nghiệm và kết quả: bộ chuẩn, tín hiệu, gửi kiểm, ngân sách, đáp án chuẩn sai, năm mô hình, tác tử hay quy tắc | 18–28 |
| 13:00–14:30 | 5. Kết luận, tài liệu, cảm ơn | 29–32 |

Trang 2 là mục lục; trang đầu mỗi phần (3, 6, 10, 18, 29) nhắc lại mục lục với phần sắp trình bày được tô sáng, chỉ cần một câu chuyển.

## Từng trang

1. Tên đề tài.
2. Mục lục: năm phần, theo đúng năm chương của khóa luận.
3. Chuyển phần: 1. Đặt vấn đề.
4. Mô hình mở giải được đề thi nhưng không báo câu nào sai: Qwen đúng 75,8% câu VMMU, Gemini 95,0%; xác suất của chính Qwen chỉ đạt AUROC 0,697.
5. Mục tiêu và ba câu hỏi.
6. Chuyển phần: 2. Cơ sở lý thuyết.
7. Trạng thái ẩn: mỗi khối cộng thông tin vào vectơ của từng vị trí; bộ dò là hồi quy logistic đọc vectơ này.
8. Bốn họ tín hiệu theo thời điểm và chi phí.
9. Dự đoán có chọn lọc và AUROC trên ví dụ 20 câu.
10. Chuyển phần: 3. Phương pháp đề xuất.
11. Khảo sát lỗi: thiếu kiến thức là chính, sửa ngay lúc giải không hơn chạy lại, nên chuyển sang nhận ra câu đáng ngờ.
12. Pipeline ba giai đoạn: chuẩn bị một lần, xử lý từng câu, đánh giá.
13. Tác tử ba tầng: Qwen giải bài, tầng giám sát tự đánh giá, tầng điều khiển ra quyết định. Giải thích vì sao gọi là "tự đánh giá".
14. Hai vị trí đọc: cuối đề và dấu ngoặc của đáp án, lớp 24.
15. Học chéo cho bộ gộp.
16. Quy trình một câu: cấp ngân sách trước khi nghĩ, chọn hành động sau khi trả lời.
17. Công thức chọn ngân sách của Tác tử Kế hoạch.
18. Chuyển phần: 4. Thực nghiệm và kết quả.
19. Bộ chuẩn và trình tự chấm.
20. Dò-sau là tín hiệu đơn tốt nhất. Tự nói: giả thuyết 1 không đạt.
21. Gửi kiểm đúng chỗ: kiểm một nửa số câu VMMU được 92,8%.
22. Cấp ngân sách: lần chạy thật thứ nhất bớt 46% token ở cùng độ chính xác; lần thứ hai bớt 25%, độ chính xác thấp hơn 2,6 điểm, trong biên đăng ký. Tự nói cả hai lần.
23. Đáp án chuẩn sai: 103 trên 113 câu nghi ngờ; giả thuyết 3 đạt giả.
24. Bộ chuẩn tổng hợp: tác tử 0,832.
25. Số câu phải gửi Gemini: 26–39% thay vì 74–75%.
26. Năm mô hình: 13 trên 15 kiểm định đạt.
27. Self-consistency trên 917 câu: tác tử hơn 0,134 và 0,074, chi phí 1,26 lần một lời giải.
28. Tác tử hay quy tắc ngưỡng: lý thuyết Chow; ngang khi chi phí cố định, hơn khi chi phí đổi; biến thể leo thang không đạt. Nói thẳng điểm này trước khi bị hỏi.
29. Chuyển phần: 5. Kết luận.
30. Kết luận.
31. Tài liệu tham khảo chính.
32. Cảm ơn.

## Câu hỏi khó và trang mở

| Câu hỏi | Mở |
|---|---|
| Vì sao phải là tác tử, một quy tắc cố định không được à? | Trang 28; dự phòng "Vì sao là tác tử", "So với quy tắc", "Biến thể leo thang". Nói thẳng: ở chi phí cố định quy tắc dò kỹ ngang tác tử, đúng như định lý Chow; tác tử hơn khi chi phí đổi (0,018–0,044) và khi cấp ngân sách trước khi có câu trả lời |
| Sao chia dữ liệu như vậy? Có cân theo môn không? | Dự phòng "Vì sao chia dữ liệu như vậy": bốn nguyên tắc; không cân theo môn, môn Lái xe chỉ có ở phần Chấm |
| Vì sao lớp 24? Học bộ dò tốn bao nhiêu? | Dự phòng "Chọn lớp và lượng dữ liệu học" |
| Chẩn đoán lỗi đâu rồi? | Trang 11: khảo sát ban đầu chỉ để quyết định hướng đi; chi tiết ở Mục 4.2 khóa luận |
| Kiểm đáp án có đáng tin? AI giải có sai không? | Dự phòng "Ví dụ đáp án chuẩn sai" và "Hạn chế chi tiết". Trước buổi bảo vệ, tác giả phải tự kiểm lại các câu được sửa nhãn |
| Vì sao giả thuyết 3 đạt? | Dự phòng "Ba giả thuyết với nhãn sạch hơn" |
| Sao không dùng công cụ chạy trên máy thay Gemini? | Dự phòng "Nguồn kiểm chứng chạy tại chỗ" |
| Từ chối có bảo đảm hoạt động thế nào? | Dự phòng "Từ chối có bảo đảm" |
| Có thử mô hình khác họ không? | Trang 26; dự phòng "Năm mô hình: từng kiểm định" |
| Định nghĩa thước đo | Dự phòng "Định nghĩa thước đo" |
| Mỗi con số lấy từ đâu? | Sổ đối chiếu `docs/doi_chieu_bang_chung_26_11.md`: mỗi số có tệp nguồn và cách tính lại |
