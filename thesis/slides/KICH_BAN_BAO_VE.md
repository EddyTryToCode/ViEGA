# Kịch bản nói: bảo vệ khóa luận (khớp `bao_ve.pdf`, 17 trang chính)

Quy định của trường: trình bày **12–15 phút**, nêu tính cần thiết, mục đích, đối tượng và phương pháp, kết quả; hỏi đáp 3–5 phút. Kịch bản này nhắm **khoảng 13–14 phút**.

Mạch nói, cùng thứ tự với đồ án:
1. Vì sao cần (mô hình mở sai mà không báo).
2. Mục tiêu, câu hỏi, phạm vi.
3. Chẩn đoán lỗi, rồi đổi hướng.
4. Tác tử và cách đo.
5. Kết quả tự đánh giá (RQ2) và hành động (RQ3).
6. Kiểm định lại và đáp án chuẩn sai.
7. Bảng cuối, nhiều mô hình, so với giải nhiều lần.
8. Kết luận.

Mỗi trang: **câu mở** → 1–2 con số → **câu chuyển**. Tự nói điểm yếu trước. Khi bị hỏi, mở trang Dự phòng: DP 1 là mục lục bấm được; bấm "DP n" ở chân trang để quay lại.

## Dòng thời gian

| Đồng hồ | Phần | Trang |
|---|---|---|
| 0:00–2:00 | Tính cấp thiết, mục tiêu, phạm vi | 1–3 |
| 2:00–3:00 | Dữ liệu | 4 |
| 3:00–5:00 | Chẩn đoán lỗi, từ chẩn đoán đến thiết kế | 5–6 |
| 5:00–7:30 | Tác tử, cách đo, kết quả RQ2 | 7–9 |
| 7:30–9:00 | RQ3: ba hành động | 10 |
| 9:00–10:30 | Kiểm định lại, đáp án chuẩn sai | 11 |
| 10:30–13:00 | Bảng cuối, ba mô hình, giải nhiều lần, độ tin cậy và lỗi | 12–15 |
| 13:00–14:00 | Kết luận, cảm ơn | 16–17 |

---

**1. Bìa.** Chào hội đồng, nêu tên đề tài, giảng viên hướng dẫn.

**2. Tính cấp thiết.**
- "Mô hình mở như Qwen3-VL-8B-Thinking giải được đề thi in trong ảnh và chạy được tại chỗ: không tốn phí theo lượt, đề và bài làm không rời máy."
- Bảng: đúng 75,8% đề VMMU, còn Gemini đúng 95%. "Vấn đề không chỉ là sai, mà là sai mà không báo; xác suất đáp án của chính mô hình chỉ đạt AUROC 0,697."
- Khoảng trống: các cách đo độ tin cậy chưa được so công bằng trên mô hình suy nghĩ dài với đề tiếng Việt, và đáp án chuẩn cũng có thể sai.

→ "Vì vậy cần biết câu nào đáng ngờ, để chỉ gửi những câu đó đi kiểm."

**3. Mục tiêu, câu hỏi, phạm vi.**
- Đọc mục tiêu một câu, rồi ba câu hỏi nghiên cứu.
- Bên phải: đối tượng là Qwen3-VL-8B-Thinking (kiểm lại trên 4B và Instruct); không huấn luyện lại mô hình; Gemini chỉ là nguồn kiểm.
- Phương pháp ba bước: chẩn đoán, xây dựng, đánh giá; mọi thứ trên một bộ chuẩn khóa trước khi chấm.

**4. Dữ liệu.**
- Ba bộ đề. VMMU chia **theo đề thi** bằng số ngẫu nhiên cố định: ngưỡng 40/24/36% số đề cho Chấm/Chọn/Học (468 đề → 200/114/154 đề).
- "Không chọn tay câu nào; chia theo đề để bộ dò không nhớ đề: chia theo câu thì trông như 0,824, theo đề chỉ còn 0,799."
- Nếu bị hỏi về độ khó và môn: DP 27.

**5. Chẩn đoán lỗi.** Hai câu hỏi, mỗi câu một biểu đồ.
- Trái, "mô hình sai vì đâu?": thiếu kiến thức nhiều nhất, đọc sai chữ hầu như không có.
- Phải, "sửa ngay lúc giải có được không?": cách sửa tốt nhất sửa được 31%, nhưng chỉ giải lại cũng được 15%; thử 7 cách cùng lúc thì mức chênh này có thể chỉ do may.
- Đọc khung xanh: "thiếu kiến thức thì trình bày đề khác đi cũng không bù được, nên em đổi hướng."

**6. Từ chẩn đoán đến thiết kế.** Đọc năm hàng theo mẫu "vì … nên tác tử …". Nhấn hai hàng:
- thiếu kiến thức, nên gửi cho mô hình biết nhiều hơn;
- đáp án do lời giải quyết định, nên đọc trạng thái lúc chốt đáp án.

**7. Tác tử tự đánh giá.**
- Hai thời điểm tự đánh giá: ngay khi vừa đọc đề, và lúc chốt đáp án. Bộ gộp cho P(sai), rồi chọn một trong ba hành động.
- Dòng cuối: bộ dò chỉ là hồi quy logistic trên 4.096 số; học dưới 1 giây; Qwen không bị huấn luyện lại.

**8. Đo thế nào.**
- "AUROC là xác suất câu sai bị chấm rủi ro cao hơn câu đúng; không phụ thuộc ngưỡng hay tỉ lệ sai."
- Đọc bảng theo hàng: gửi kiểm 30% câu thì không tự đánh giá bắt được 30% câu sai, entropy 64%, tác tử 73%.
- "Chênh vài phần trăm AUROC là chênh hàng chục câu sai trên mỗi nghìn câu."

**9. RQ2.** Biểu đồ: 417 câu VMMU chưa từng dùng, chấm một lần.
- Trong các tín hiệu đơn, Dò-sau cao nhất (0,78); số token và entropy thấp nhất.
- Tự nói: giả thuyết gộp nhiều công cụ hơn hẳn Dò-sau **không đạt**, vì các công cụ cùng đọc một mô hình nên trùng thông tin.

→ "Có độ tin cậy rồi, tác tử dùng nó để làm gì?"

**10. RQ3: ba hành động.** Đọc từng cột, mỗi cột một con số:
- kiểm một nửa số câu: 92,8%, so với 85,3% nếu chọn ngẫu nhiên;
- bớt 46% token mà độ chính xác giữ nguyên;
- từ chối ở mức sai 10%: sai thực tế 5,5%.

Tự nói về chi phí: Gemini rẻ hơn, nên lý do dùng tác tử là không gửi mọi đề ra ngoài.

**11. Kiểm định lại và đáp án chuẩn sai.**
- "Trên 695 câu mới, ba giả thuyết đều đạt. Nhưng giả thuyết 3 lạ, nên em chẩn đoán tiếp."
- Ví dụ CaCO₃: đáp án chuẩn ghi CaO + CO.
- Kiểm mù 113 câu: 103 câu đáp án chuẩn sai. Sửa nhãn thì giả thuyết 3 biến mất, vì bộ dò đã học dạng đề có đáp án sai.
- Cách xử lý: câu chắc chắn sai đáp án thì sửa nhãn rồi học lại; câu hỏng bỏ; câu chưa chắc giữ nhãn gốc.

Đọc khung bài học.

**12. Bảng cuối.** Biểu đồ trên 1.612 câu của hai ngôn ngữ, nhãn đã sửa. Đọc "ba con số cần nhớ":
- tác tử 0,832, hơn Dò-sau 0,808 và entropy 0,749;
- chỉ gửi 26–39% số câu cho Gemini, thay vì 74–75%;
- học tiếng Việt, chấm tiếng Anh vẫn đạt 0,816.

**13. Năm mô hình, ba họ.** "Để xem kết luận có phụ thuộc mô hình không, em chạy lại trên bốn mô hình nữa: hai cùng họ Qwen và hai khác họ, GLM-4.6V-Flash có suy nghĩ dài và Ministral 3 không suy nghĩ dài. So trên cùng 870 câu mà cả năm đều chạy xong."
- Dò-sau là công cụ đơn tốt nhất ở cả năm mô hình; 13/15 kiểm định viết trước đạt.
- Giải thích dòng đỏ: entropy đo độ phân vân trong lời giải, mà Instruct trả lời thẳng, gần như không viết lời giải, nên entropy không có gì để đo.
- Tự nói điểm yếu: trên họ khác, tự đánh giá yếu hơn (0,75–0,77), nhưng tác tử vẫn chỉ cần gửi 45–56% số câu cho Gemini thay vì 75%.

**14. So với giải nhiều lần.**
- Giải thích một câu: giải lại một câu nhiều lần, nếu các đáp án không khớp thì câu đó đáng ngờ.
- Đọc bảng (đủ 417 câu VMMU): tác tử 63 giây, AUROC 0,83; giải 2 lần 101 giây, chỉ 0,69; giải 3 lần 0,76.
- "Rẻ hơn mà tốt hơn; phải giải khoảng 5 lần mới ngang."

**15. Độ tin cậy khớp cách xử lý lỗi.** Nói nhanh, khoảng 40 giây.
- Câu cần gửi kiểm và câu cần từ chối bị chấm rủi ro cao; câu có đáp án chuẩn sai bị chấm rủi ro thấp như câu đúng.
- "Tự tin mà bị chấm sai thì nên nghi đáp án."

**16. Kết luận.** Trả lời ba câu hỏi trong ba câu, nêu ba giới hạn, đọc thông điệp trong khung.

**17. Cảm ơn.**

## Câu hỏi khó → trang mở

| Câu hỏi | Mở |
|---|---|
| Chia dữ liệu theo quy luật gì? Có cân theo môn, độ khó không? | Trang 4; DP 27 (không cân: ngẫu nhiên theo đề; môn Lái xe chỉ có ở phần Chấm); DP 26 |
| Bộ dò học bao nhiêu, bao lâu? | DP 5 |
| Vì sao lớp 24? | DP 4, DP 6 |
| Chi tiết chẩn đoán lỗi, các cách sửa đã thử? | DP 2, DP 3 |
| Tác tử không hơn Dò-sau thì làm tác tử để làm gì? | Trang 10: giá trị nằm ở hành động; trang 12: trên nhãn đã kiểm, tác tử hơn +0,025 |
| Chi tiết từng hành động | DP 9, 10, 11; DP 12–14 |
| Sao không dùng công cụ chạy trên máy thay Gemini? | DP 15, DP 16 |
| Kiểm đáp án có đáng tin? AI giải có sai không? | DP 22: kiểm mù 167 câu, có lý do từng câu. **Trước buổi bảo vệ, tác giả phải tự kiểm lại các câu được sửa nhãn** |
| Vì sao giả thuyết 3 "đạt"? | DP 20 |
| Tốn bao nhiêu tiền, thời gian? | DP 30; trang 14 |
| Có thử mô hình khác họ không? | Trang 13; DP 33: GLM-4.6V-Flash và Ministral 3, 13/15 kiểm định đạt; Gemma 4 bị thay vì viết trả lời quá dài, không chạy kịp 917 câu |
| Đóng góp nào là của đề tài, đóng góp nào kế thừa? | DP 31 |
| Bảng đủ cột của bảng cuối / ba mô hình / giải nhiều lần | DP 32 / DP 33 / DP 34 |
| Ngưỡng P(sai) chọn tay hay tự động? Có những thông số nào phải chọn? | Trang 10, dòng "Không có ngưỡng chỉnh tay"; DP 35 (ba nhóm: người dùng đặt mục tiêu; chọn bằng luật viết trước trên Học + Chọn; cố định theo thông lệ). Tự nói: chưa thử độ nhạy của C, số câu giống nhất, mốc 11.900 token |
| Câu có đáp án chuẩn sai được xử lý thế nào? | Trang 11: sửa nhãn câu chắc chắn sai rồi học lại; bỏ câu hỏng; giữ câu chưa chắc. Sửa nhãn hay bỏ câu cho kết quả gần như nhau (0,869 so với 0,867) |
| Sao phải là tác tử, một quy tắc cố định không được à? | Mục 5.6 khóa luận ("So với quy trình theo quy tắc"): quy tắc gửi kiểm theo Dò-sau đã lấy phần lớn lợi ích (44% so với 39% câu VMMU); cấp ngân sách thì tác tử hơn rõ trên VMMU (36,8% so với 49,9% token) nhưng ngang trên MMMU-Pro. Nói thẳng: phần lớn lợi ích đến từ tín hiệu tự đánh giá; tác tử bỏ được ngưỡng chỉnh tay và dùng một ước lượng chung cho ba hành động |
| Sao chia dữ liệu rối vậy? | Mục 4.4: bốn nguyên tắc — câu chấm chưa từng được nhìn thấy; không đề nào ở hai phần; dùng lại lời giải đã có để học; một nửa câu mới bị chặn bằng mã từ trước để dành chấm |
