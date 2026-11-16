# Kịch bản nói — báo cáo tiến độ 29/10/2026 (khớp `tien_do_29_10.pdf`: 20 trang chính + Dự phòng)

Bản ngắn, **khoảng 20 phút**. Mạch duy nhất: mô hình nhỏ cần tự biết trước khi nào không đáng tin → không sửa tại chỗ được (1 trang) → biết trước câu nào sẽ sai, sẽ không hội tụ → tác tử tự cấp ngân sách, chạy thật → tổng kết.
Mỗi trang: **câu mở** → số cần nói → **câu chuyển**. Thời gian ghi trong ngoặc là mức nên giữ.

Phần **Dự phòng** (sau trang cảm ơn) chứa mọi trang chi tiết của bản dài, đánh số DP 1, 2, …. DP 1–2 là mục lục: bấm vào tên trang
để mở; bấm vào số "DP n" ở chân trang để quay lại mục lục. Khi bị hỏi, mở đúng trang dự phòng thay vì giải thích suông.
Câu hỏi khó: `HOI_DAP_29_10.md`.

Nguyên tắc để ít bị hỏi vặn: **tự nói điểm yếu trước** (trang 4, 16, 18), luôn nói "so với cái gì", không nói quá mức
("không được ủng hộ", không nói "đã chứng minh là không thể").

---

## Mở đầu (trang 1–2, ~1 phút)
**2. Một vấn đề, ba câu hỏi.** Đọc khung trên, đây là câu quan trọng nhất cả buổi: "Mô hình nhỏ chạy tại chỗ thì miễn phí nhưng sai
một phần ba, và một phần tư lời giải nghĩ mãi không xong, đốt phần lớn token. Gemini đúng hơn nhưng tính phí. Mục tiêu của em là để
mô hình nhỏ tự biết trước, ngay khi vừa đọc đề, khi nào nó không đáng tin, rồi với từng câu quyết định tự giải và nghĩ bao lâu, hay
chuyển sang Gemini." Rồi đọc lướt ba câu hỏi, mỗi câu một dòng.
→ "Em bắt đầu từ bài toán."

## Bài toán và động lực (trang 3–5, ~4 phút)
**3. Bài toán.** VMMU 2.548 câu, 7 môn; cả đề, hình và phương án nằm trong **một ảnh**. Qwen3-VL-8B-Thinking chạy trên máy riêng
đúng **66,25%**, Gemini Flash **91,17%**. Hai gạch đầu dòng: Qwen miễn phí nhưng sai 1/3; khoảng **1/4 lời giải không hội tụ**,
chiếm phần lớn token mà chỉ đúng 26–32%. "Vậy cần biết trước khi nghĩ: câu nào tự giải, nghĩ bao lâu, câu nào chuyển."

**4. Vì sao không sửa lỗi ngay tại chỗ?** Nói **dưới một phút**, đây chỉ là lý do để đổi hướng. "Ban đầu em định chẩn đoán lỗi rồi
chọn cách sửa. Lỗi lớn nhất là thiếu kiến thức, thứ mà không cách sửa lúc suy luận nào thêm được. Em thử 7 cách sửa, không cách nào
hơn chạy lại một cách chắc chắn; kể cả khi đã biết loại lỗi mà chọn đúng cách sửa cũng không hơn; áp cho mọi câu thì hỏng nhiều hơn
sửa. Lỗi chỉ được sửa chắc khi có nguồn bên ngoài." Chi tiết ở DP 58–63, chỉ mở khi bị hỏi.
→ "Vậy việc cần làm là biết trước câu nào cần nguồn ngoài."

**5. Logic đổi hướng.** Không sửa được thì biết trước câu nào sẽ sai rồi chuyển cho Gemini. Qwen miễn phí, đúng 2/3; Gemini đúng 91%
nhưng tính tiền từng lượt. Chỉ gửi câu khó thì gần Gemini với một phần nhỏ chi phí.
Chỉ vào khung dưới: "Tác tử làm việc này đã qua ba thế hệ: bản đầu chuyển câu **sau khi** Qwen trả lời; bản 25/10 đoán
**trước khi** nghĩ rồi kết hợp Limit token, nhưng còn ngưỡng đặt tay; bản cuối **tự lập kế hoạch** ngân sách cho từng câu. Phần sau
em đi theo đúng thứ tự này, và từ đây 'tác tử' là bản cuối."

## Hướng mới: biết trước câu nào sẽ sai (trang 6–9, ~5 phút)
**6. Bộ đề thứ hai: MMMU-Pro.** "Để kiểm định bộ dò cho sạch, em dùng thêm MMMU-Pro, bộ đề tiếng Anh trình độ đại học, 30 môn. Em dùng bản
*vision*: cả đề nằm trong một ảnh, cùng dạng với VMMU." Trọn **1.730 câu**: 400 câu để học bộ dò, **1.330 câu giữ riêng** để chấm
giả thuyết chính một lần; "câu mới" ở các trang sau là câu trong phần giữ riêng này. Vì sao cần: mọi lựa chọn thiết kế đã nhìn vào
VMMU, tập kiểm tra tiếng Việt chỉ 200 câu; MMMU-Pro khác ngôn ngữ, môn và trình độ nên là phép thử chuyển giao khó. Nếu bị hỏi
"sao Qwen chỉ 55,8%": em giữ câu lệnh như VMMU nên không so được với bảng xếp hạng.

**7. Dò-trước và Dò-sau.** Cùng một bộ dò (hồi quy logistic trên một vector 4.096 số của trạng thái ẩn), đặt ở hai điểm:
- **Dò-trước**: ngay sau khi đọc đề (≈2,6 giây), chưa tốn token suy nghĩ;
- **Dò-sau**: sau khi nghĩ xong (≈58 giây), chính xác hơn.

Không huấn luyện lại Qwen. Phần học và phần chấm không bao giờ trùng câu (bảng dữ liệu ở DP 28).

**8. Kết quả đăng ký trước, 1.330 câu MMMU-Pro chưa ai nhìn.** "AUROC là xác suất một câu sai bị chấm rủi ro cao hơn một câu đúng."
- **Dò-sau 0,756** so với xác suất đáp án của chính mô hình 0,697, chênh +0,059 [+0,035; +0,082] → đạt.
- **Dò-trước 0,703**, báo rủi ro trước khi nghĩ → đạt.
- Lặp lại trên mô hình 4B: 0,792 và 0,771 → đạt.

**9. Kiểm định lại trên 1.455 câu VMMU chưa dùng (đăng ký trước).** AUROC **0,742** so với đối chứng môn + độ dài 0,658; chuyển 20% câu:
**86,9%** so với ngẫu nhiên 84,3%. "Ngẫu nhiên phải chuyển 39% câu mới bằng, tức gọi Gemini gấp đôi."
Tự nói giới hạn: phần đề này dễ hơn; bộ dò mới lấy lại khoảng 20% khoảng cách tới định tuyến lý tưởng.

## Lời giải không hội tụ và tác tử (trang 10–16, ~8 phút)
**10. Đoán không hội tụ trước khi nghĩ: 6/6 bối cảnh.** Không hội tụ là chạm 12.000 token: khoảng 1/4 số câu, đúng chỉ 26–32%.
Bộ dò học một lần trên đề tiếng Việt, áp nguyên cho mô hình 4B, lời dặn tiếng Anh, giải mã lấy mẫu, câu mới: lần nào cũng hơn hộp
đen, AUROC **0,84–0,92**. (Nếu bị hỏi "sao không dừng giữa chừng": đã thử, cả ba giả thuyết không đạt, DP 40.)

**11. Kiểm định cuối trên câu mới: đoán trước có thêm gì cho Limit token?** Câu mở: "Đây là câu trả lời cho 'sao không chỉ đặt Limit token'."
Ở **cùng số lượt gọi Gemini**: **57,9% so với 68,6% token**, độ chính xác 66,5% so với 66,6%; 115 so với 136 giây mỗi câu.

**12. Từ bộ dò đến tác tử.** Câu mở: "Trước khi vào tác tử, em nói rõ bộ dò làm gì và vì sao một mình nó chưa đủ."
- Cột trái, bộ dò: Qwen đọc đề một lượt, lấy một vector 4.096 số ở token cuối của đề, cho qua hồi quy logistic, ra rủi ro từ 0 đến 1.
  Nhãn học có sẵn từ đáp án và số token, không cần người gán. Không có tiêu chí viết tay; em đã kiểm nó không chỉ là "môn khó, đề dài"
  (0,742 so với 0,658), và thuật toán phức tạp hơn không giúp (MLP 0,700 so với 0,756).
- Khung đỏ, điều kiện dùng: đọc được trạng thái ẩn (mô hình mở, tự chạy); khoảng 200 câu có nhãn của chính mô hình đó; học riêng
  cho từng mô hình, vài giây trên CPU.
- Cột phải: "Bộ dò chỉ cho một con số. Muốn biến nó thành quyết định thì trước đây em phải đặt tay 10% và 6.000 token. Tác tử
  dùng hai rủi ro làm tọa độ để tìm các ca giống trong bộ nhớ, rồi tự chọn ngân sách cho từng câu theo giá, tự kiểm sau khi trả lời."
→ "Trang sau là toàn bộ pipeline."

**13. Bài toán mới và pipeline đầy đủ.** Câu mở: "Đây là toàn bộ bài toán mới trên một trang." Nói ô **Bài toán** trước:
"Với mỗi câu, không biết đáp án, tác tử chọn hỏi Gemini ngay hoặc nghĩ tối đa b token, để được nhiều câu đúng nhất mà tốn ít token
và ít lượt gọi nhất; V và R là giá quy ra token." Rồi đi theo sơ đồ từ trái sang phải:
1. **Cảm nhận**: Qwen đọc đề một lượt, khoảng 2,6 giây, chưa sinh token; hai bộ dò đọc trạng thái ẩn, ra rủi ro không hội tụ và rủi ro sai.
2. **Lập kế hoạch**: lấy 200 ca giống nhất trong bộ nhớ, tính lợi ích kỳ vọng cho từng ngân sách, chọn ngân sách tốt nhất; ngân sách 0 nghĩa là hỏi Gemini ngay.
3. **Suy nghĩ**: máy chủ dừng đúng ở ngân sách đó; chưa xong thì chuyển Gemini.
4. **Tự kiểm**: xong rồi thì ước lượng xác suất đúng; thấp hơn ngưỡng (suy ra từ chính hai giá, không đặt tay) thì chuyển Gemini.
5. **Trả lời** kèm nhật ký: mỗi bước có lý do và tự dự báo.

Ô giữa: "Mọi thứ học trên dữ liệu không chứa câu thi; giá chọn bằng luật viết trước; không có ngưỡng tay." Ô phải là kết quả hai lần
chạy thật, nói chi tiết ở hai trang sau. Dòng cuối: "Qwen và Gemini chỉ là ví dụ: thay bằng mô hình nhỏ bất kỳ đọc được trạng thái ẩn
và nguồn đắt bất kỳ, kể cả người duyệt." (Chi tiết cảm biến, bộ nhớ, giá: DP 46–49, DP 56.)

**14. Kinh nghiệm của tác tử, và đổi mô hình hay đổi đề thì sao.** Câu mở: "Đây là câu nhiều người hỏi: tác tử nhớ gì, và đem sang
mô hình khác hay đề khác thì phải làm lại gì."
- Cột trái: kinh nghiệm chỉ là một bảng số. Mỗi dòng là một câu đã chấm: hai rủi ro lúc đọc đề, số token khi nghĩ hết, Qwen đúng
  không, Gemini đúng không. Một tác tử gồm 4 tệp nhỏ. Bộ nhớ đóng băng khi chạy. Tự nói luôn: "nhật ký không đưa thẳng vào bộ nhớ
  được, vì câu bị cắt hoặc hỏi Gemini ngay thì không biết Qwen nghĩ hết sẽ ra sao; muốn tự học dần phải thỉnh thoảng cho nghĩ hết
  để thăm dò, đó là hướng phát triển."
- Bảng phải, đọc theo hàng:
  - mô hình mới thì học lại bộ dò, dựng lại bộ nhớ, chỉ giữ cột Gemini;
  - đề mới thì cần khoảng 200 câu có nhãn để học lại bộ dò và bổ sung bộ nhớ;
  - cùng mô hình nhưng đổi cách chạy (nén 4-bit) thì giữ nguyên, chỉ hiệu chỉnh thang điểm.
- Chốt bằng dòng "Một câu" cuối trang.

**15. Chạy thật lần 1 (Kaggle, 400 câu, đăng ký trước).** Cùng 30,2% lượt gọi: **1.452 so với 2.674 token mỗi câu** (bớt 46%), độ chính
xác bằng nhau 0,752; khớp phát lại. 3/3 đạt. Tự nói ba giới hạn: Gemini là câu trả lời đã lưu, trạng thái đọc bằng bản 4-bit riêng,
bộ nhớ có lời giải cũ của chính các câu thi.
→ "Lần 2 gỡ cả ba."

**16. Chạy thật lần 2 (1.126 câu, đăng ký trước).** Dòng trên cùng chỉ nói một câu: "Lần này một mô hình duy nhất, Gemini gọi
thật, và không câu nào do tác tử đã thấy nó trả lời."
Bảng, **chỉ vào cột "Lấy số từ đâu"**: "Chỉ dòng đầu là chạy thật: Qwen giải mới, seed 3411 trên L4, gọi Gemini thật. Các dòng còn
lại tính trên dữ liệu đã lưu của lần chạy cũ, seed 3408 trên T4, vì chạy thật lại Limit token mất khoảng 19 giờ GPU."
"Hai dòng có dấu † là so sánh chính, cùng gửi 27% câu cho Gemini: tác tử 1.948 token mỗi câu, Limit token 2.608, **ít hơn 25%**.
Qwen một mình 59%, Gemini một mình 84% chỉ là mốc." Cả 3 giả thuyết đạt.
**Tự nói trước điểm yếu** (khung đỏ): "Độ chính xác thấp hơn 2,6 điểm. Nhưng hai dòng chính là hai lần lấy mẫu khác nhau. Dòng
'tác tử phát lại' cho tác tử chạy trên đúng dữ liệu đã lưu của Limit token: 69,3 so với 69,4, ngang nhau. Vậy phần thấp hơn đến từ
lần lấy mẫu mới của Qwen, khoảng 2 điểm, và Gemini thật, 0,6 điểm, không phải do cách tác tử quyết định. Phân tích này làm sau khi
chấm nên chỉ để tham khảo."
→ "Em tổng kết."

## Tổng kết (trang 17–20, ~3 phút)
**17. Bảng từng khẳng định.** Không đọc hết. Chỉ nói: "Kế hoạch cũ: một dòng không đạt, đó là lý do đổi hướng. Hướng mới: mọi dòng đều có đối chứng và
đều đạt, kể cả trên dữ liệu chưa ai nhìn." Tổng sổ cái: **24/34** giả thuyết đăng ký trước đạt, các lần không đạt đều được liệt kê (DP 45).

**18. Hiệu quả và chưa hiệu quả.** Đọc cột phải trước. "Còn xa lý tưởng: chuyển 20% câu thì chọn ngẫu nhiên đúng 61%, bộ dò 63%,
còn nếu chuyển đúng hết các câu Qwen sai thì 70%; bộ dò mới đi được khoảng một phần năm quãng đường. Ở riêng mức 20%, độ tự tin và
độ dài suy nghĩ còn nhỉnh hơn bộ dò, nhưng hai cái đó phải chờ Qwen nghĩ xong; bộ dò hơn khi xét mọi mức và biết ngay lúc đọc đề."
Rồi: đề mới cần khoảng 200 câu có nhãn; lần chạy thật 2 kém 2,6 điểm; và bộ dò không sửa được câu sai, chỉ chọn câu nên chuyển. Rồi cột trái: xếp hạng câu rủi ro tốt hơn mọi tín hiệu có sẵn ở 2 ngôn ngữ, 2 mô hình; không làm
hỏng câu đúng; tiết kiệm token.

**19. Việc còn lại và xin góp ý.** Người gán nhãn thứ hai (κ); viết lại các chương; rút gọn slide bảo vệ. Xin thầy cô góp ý về
thời lượng, phép kiểm Tự đọc chữ, Dò-sau trên VMMU chưa dùng, khoảng chênh −2,6 điểm và quy định dùng AI.

**20. Cảm ơn.**

---

## Bị hỏi thì mở trang nào (Dự phòng)
| Câu hỏi | Trang |
|---|---|
| Dòng thời gian, khi nào commit kế hoạch | DP 3 |
| Đối chứng chạy lại, tách tập học/kiểm tra | DP 5–7 |
| Đáp án sai, thang biến thể, đọc chuỗi suy nghĩ, ví dụ lỗi | DP 8–14 |
| Nối lỗi với thuốc, quy mô lớn, Nghĩ gấp đôi | DP 15–18 |
| Đã bác bỏ hoàn toàn chưa? Vì sao chữa đúng câu sai mà không dương? | DP 19–20 |
| Tác tử thế hệ đầu, cạn ngân sách, ví dụ giữ/chuyển | DP 21–25 |
| Dữ liệu cho bộ dò, nâng cấp bộ dò, thước đo chuẩn, thua hộp đen ở 20% | DP 27–33 |
| Trọn benchmark, vì sao chia nhỏ, demo, giới hạn, đổi tên đề tài | DP 34–38 |
| Dừng sớm, có phải lặp thật, được/mất, 4-bit, định vị, sổ cái | DP 40–45 |
| 2 công cụ, giá thay ngưỡng, phát lại có kiểm soát, lệch cảm biến; bảng cảm biến/công cụ/mục tiêu của tác tử | DP 46–49, DP 56 |
| Ai cần, kết quả chính dạng tóm tắt | DP 50–51 |
| Sao không chạy cả bộ đề, sao Việt rồi Anh, sao không huấn luyện lại | DP 52–54 |
| Bộ dò học trên bao nhiêu câu, chấm trên câu nào | DP 57 |
| Chi tiết kế hoạch ban đầu: chẩn đoán, 7 can thiệp, thuốc đúng bệnh, can thiệp đại trà | DP 58–63 |
