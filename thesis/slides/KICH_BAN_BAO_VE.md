# Kịch bản nói: bảo vệ khóa luận

Khớp `bao_ve.pdf`: 26 trang chính, 16 trang dự phòng. Quy định của trường là trình bày 12–15 phút; kịch bản này nhắm khoảng 14 phút, trung bình khoảng 32 giây mỗi trang.

Mỗi trang: một câu mở nói kết luận, một hoặc hai con số, một câu chuyển. Tự nói điểm yếu trước khi bị hỏi. Khi bị hỏi, mở trang dự phòng: trang 23 là mục lục bấm được; bấm chữ "dự phòng n" ở chân trang để quay lại mục lục.

## Dòng thời gian

| Đồng hồ | Phần | Trang |
|---|---|---|
| 0:00–1:30 | Vấn đề, mục tiêu | 1–3 |
| 1:30–3:00 | Cơ sở lý thuyết | 4–6 |
| 3:00–3:30 | Khảo sát lỗi ban đầu | 7 |
| 3:30–7:00 | Pipeline, tác tử, bộ chuẩn | 8–14 |
| 7:00–9:30 | Kết quả: tín hiệu, gửi kiểm, ngân sách, đáp án chuẩn sai | 15–18 |
| 9:30–13:00 | Bộ chuẩn tổng hợp, năm mô hình, self-consistency, tác tử hay quy tắc | 19–23 |
| 13:00–14:30 | Kết luận, tài liệu, cảm ơn | 24–26 |

## Từng trang

1. Tên đề tài.
2. Mô hình mở giải được đề thi nhưng không báo câu nào sai: Qwen đúng 75,8% câu VMMU, Gemini 95,0%; xác suất của chính Qwen chỉ đạt AUROC 0,697.
3. Mục tiêu và ba câu hỏi.
4. Trạng thái ẩn: mỗi khối cộng thông tin vào vectơ của từng vị trí; bộ dò là hồi quy logistic đọc vectơ này.
5. Bốn họ tín hiệu theo thời điểm và chi phí.
6. Dự đoán có chọn lọc và AUROC trên ví dụ 20 câu.
7. Khảo sát lỗi: thiếu kiến thức là chính, sửa ngay lúc giải không hơn chạy lại, nên chuyển sang nhận ra câu đáng ngờ.
8. Pipeline ba giai đoạn: chuẩn bị một lần, xử lý từng câu, đánh giá.
9. Tác tử ba tầng: Qwen giải bài, tầng giám sát tự đánh giá, tầng điều khiển ra quyết định. Giải thích vì sao gọi là "tự đánh giá".
10. Hai vị trí đọc: cuối đề và dấu ngoặc của đáp án, lớp 24.
11. Học chéo cho bộ gộp.
12. Quy trình một câu: cấp ngân sách trước khi nghĩ, chọn hành động sau khi trả lời.
13. Công thức chọn ngân sách của Tác tử Kế hoạch.
14. Bộ chuẩn và trình tự chấm.
15. Dò-sau là tín hiệu đơn tốt nhất. Tự nói: giả thuyết 1 không đạt.
16. Gửi kiểm đúng chỗ: kiểm một nửa số câu VMMU được 92,8%.
17. Cấp ngân sách: lần chạy thật thứ nhất bớt 46% token ở cùng độ chính xác; lần thứ hai bớt 25%, độ chính xác thấp hơn 2,6 điểm, trong biên đăng ký. Tự nói cả hai lần.
18. Đáp án chuẩn sai: 103 trên 113 câu nghi ngờ; giả thuyết 3 đạt giả.
19. Bộ chuẩn tổng hợp: tác tử 0,832.
20. Số câu phải gửi Gemini: 26–39% thay vì 74–75%.
21. Năm mô hình: 13 trên 15 kiểm định đạt.
22. Self-consistency trên 917 câu: tác tử hơn 0,134 và 0,074, chi phí 1,26 lần một lời giải.
23. Tác tử hay quy tắc ngưỡng: lý thuyết Chow; ngang khi chi phí cố định, hơn khi chi phí đổi; biến thể leo thang không đạt. Nói thẳng điểm này trước khi bị hỏi.
24. Kết luận.
25. Tài liệu tham khảo chính.
26. Cảm ơn.

## Câu hỏi khó và trang mở

| Câu hỏi | Mở |
|---|---|
| Vì sao phải là tác tử, một quy tắc cố định không được à? | Trang 23; dự phòng "Vì sao là tác tử", "So với quy tắc", "Biến thể leo thang". Nói thẳng: ở chi phí cố định quy tắc dò kỹ ngang tác tử, đúng như định lý Chow; tác tử hơn khi chi phí đổi (0,018–0,044) và khi cấp ngân sách trước khi có câu trả lời |
| Sao chia dữ liệu như vậy? Có cân theo môn không? | Dự phòng "Vì sao chia dữ liệu như vậy": bốn nguyên tắc; không cân theo môn, môn Lái xe chỉ có ở phần Chấm |
| Vì sao lớp 24? Học bộ dò tốn bao nhiêu? | Dự phòng "Chọn lớp và lượng dữ liệu học" |
| Chẩn đoán lỗi đâu rồi? | Trang 7: khảo sát ban đầu chỉ để quyết định hướng đi; chi tiết ở Mục 4.2 khóa luận |
| Kiểm đáp án có đáng tin? AI giải có sai không? | Dự phòng "Ví dụ đáp án chuẩn sai" và "Hạn chế chi tiết". Trước buổi bảo vệ, tác giả phải tự kiểm lại các câu được sửa nhãn |
| Vì sao giả thuyết 3 đạt? | Dự phòng "Ba giả thuyết với nhãn sạch hơn" |
| Sao không dùng công cụ chạy trên máy thay Gemini? | Dự phòng "Nguồn kiểm chứng chạy tại chỗ" |
| Từ chối có bảo đảm hoạt động thế nào? | Dự phòng "Từ chối có bảo đảm" |
| Có thử mô hình khác họ không? | Trang 19; dự phòng "Năm mô hình: từng kiểm định" |
| Định nghĩa thước đo | Dự phòng "Định nghĩa thước đo" |
| Mỗi con số lấy từ đâu? | Sổ đối chiếu `docs/doi_chieu_bang_chung_26_11.md`: mỗi số có tệp nguồn và cách tính lại |
