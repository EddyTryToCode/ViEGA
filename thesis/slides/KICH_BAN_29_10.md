# Kịch bản nói — báo cáo tiến độ 29/10/2026 (khớp `tien_do_29_10.pdf`, 73 trang)

Bản 22/10 + hai phần mới: "Cập nhật 22–26/10" (slide 47–56) và "Tác tử ViEGA-Kế hoạch" (slide 57–63). Slide 4–46 giữ nguyên
lời nói như bản 22/10; slide 2–3 đã thêm các mốc mới.

Mỗi slide: **câu mở** (nói đầu tiên) → số cần nói → **câu chuyển** sang slide sau.
Chân trang giữa mỗi slide ghi mốc thời gian, nhìn vào đó để kể theo dòng thời gian.
Phần chính khoảng 39 slide; nếu bị giới hạn 15–20 phút, các slide có dấu (*) có thể lướt qua.

---

## Mở đầu (slide 2–3)
**2. Bốn câu hỏi và câu chuyện.** "Hôm nay em trả lời bốn câu: ban đầu định làm gì, kế hoạch đó đúng đến đâu, vì sao
đổi hướng, và phần mới từ buổi trước: tác tử đã thật sự là tác tử chưa." Đọc khung bên phải theo thứ tự: kế hoạch → chẩn đoán →
sửa không được → đổi hướng → đoán không hội tụ → tác tử tự cấp ngân sách, chạy thật.
→ "Trước hết là dòng thời gian."

**3. Dòng thời gian.** Đi từ trái sang phải. Chấm xanh là giả thuyết đạt, chấm đỏ là giả thuyết bị bác.
Mốc quan trọng nhất là 06–08/10: các can thiệp không hơn chạy lại, nên em đổi hướng. Sau buổi 22/10: dừng sớm giữa lời giải
không đạt (đỏ), đoán không hội tụ trước khi nghĩ và ViEGA-Kết hợp đạt, rồi tác tử ViEGA-Kế hoạch chạy thật hai lần.
Nói rõ dòng chú thích: các kế hoạch từ 20/10 được viết thành tệp trước khi chạy nhưng chỉ commit sau khi chạy.
→ "Em nhắc lại bài toán."

## Kế hoạch ban đầu (slide 4–6) — 23/09
**4. Bài toán.** VMMU có 2.548 câu, 7 môn; cả đề, hình và phương án nằm trong **một ảnh**.
Qwen3-VL-8B-Thinking đúng **66,25%**, Gemini Flash đúng **91,17%**. Câu hỏi: vì sao sai và làm gì với câu sai.

**5. Kế hoạch ban đầu.** Chẩn đoán loại lỗi ("bệnh"), rồi chọn can thiệp ("thuốc") cho đúng loại lỗi đó.

**6. Bốn giả định.** "Kế hoạch đứng trên bốn giả định, chỉ cần một cái sai là kế hoạch sụp. Em kiểm từng cái theo
cùng một khuôn: giả định → phép thử → kết quả → quyết định."

## Phương pháp và dữ liệu ban đầu (slide 7–9)
**7. Nguyên tắc 1: luôn so với một lần chạy lại.** Chỉ chạy lại cùng cấu hình, **15%** số câu đã đổi kết quả
(32/210, McNemar p = 0,050). Vì vậy can thiệp nào cũng phải hơn *chạy lại*, không phải hơn lần đầu.

**8. Nguyên tắc 2: tách phần xây dựng và phần kiểm tra.** "Phần bên trái em được nhìn: xem câu nào sai, rút luật, học bộ dò.
Phần bên phải em không được nhìn cho đến khi mọi thứ đã đóng băng, và chỉ chấm một lần." Kế hoạch và mã phân tích được viết thành
tệp trước khi chạy (từ 01/10); các tệp từ 20/10 chỉ được commit sau khi chạy.

**9. Dữ liệu của kế hoạch ban đầu (01/10).** Đọc bảng từ trên xuống:
- **VMMU trọn bộ:** Qwen chạy một lượt, đúng **66,25%**, ra **860 câu sai**.
- **Phát triển 210:** có mô tả hình do người viết → chẩn đoán; 65 câu sai của nó dùng thử 7 cách sửa.
- **Câu sai 200:** lấy mẫu từ 860 câu sai.
- **Cạn ngân sách 550:** câu nghĩ hết 12.000 token → thử cách sửa ở quy mô lớn.
- **Kiểm tra 200:** ngẫu nhiên, **để dành** đến khi chốt phương pháp.
- **Còn lại 1.497 câu:** chưa dùng.

Nhấn mạnh: "860, 200, 65 là ba con số khác nhau: tất cả câu sai, mẫu lấy từ đó, và câu sai của tập Phát triển."
→ "Giờ em kiểm từng giả định."

## Giả định 1 (slide 10) — 02/10
**10.** Rà 169 câu mà cả Qwen lẫn Gemini cùng sai → **94 câu đáng ngờ (≈3,9% bộ đề)** → **34 câu đáp án sai, đã xác nhận**.
Kết luận **đạt một phần**: loại 34 câu, và báo cáo song song hai cách chấm.

## Giả định 2 (slide 11–16) — 02–04/10
**11. Thang biến thể.** Mỗi lần chỉ thay **một** thành phần của đầu vào: tách chữ, thêm mô tả, thay hình bằng mô tả, bỏ hình.
Câu nào được "chữa" thì thành phần đó là nút thắt.

**12. Kết quả.** Chạy lại 63,3% → tách chữ 66,2% → tách chữ + mô tả 69,5% → **mô tả thay ảnh 71,0% (p = 0,023)**;
**bỏ hình chỉ còn 48,6%** (−15 điểm).
→ "Mô hình **cần** hình, nhưng **đọc hình kém**; còn đọc chữ không phải nút thắt."

**13. Ví dụ.** Câu sóng sin: mô hình đọc sai tỉ lệ trục ("30 cm" → 60 cm); khi được mô tả bằng lời thì làm đúng.

**14. Đọc chuỗi suy nghĩ (58 câu kiểm được đáp án).** Kiến thức 24, đọc hình 19, không hội tụ 8, suy luận 3, tích hợp 1.
**Kiến thức + đọc hình = 43/58 (74%)**. Giới hạn: nhãn do một người gán; đang chờ người thứ hai để tính κ.

**15. Ví dụ.** Câu luật giao thông (thiếu kiến thức), câu biển báo cầu thang (đọc ngược hình).

**16. Kết luận giả định 2: đạt một phần.** Lỗi phân loại được, nhưng nhóm lớn nhất là **thiếu kiến thức**, và kiến thức
thì không can thiệp lúc suy luận nào sửa được.
→ "Vậy có 'thuốc' nào không?"

## Giả định 3 (slide 17–21) — 06/10 và 19/10
**17. Nối loại lỗi với cách sửa.** "Trước khi xem kết quả, em nối 6 nhóm lỗi với 7 cách sửa":
- **Kiến thức (24 câu)**, nhóm lớn nhất, **không có thuốc** nào trong mô hình;
- Đọc hình (19) → Tự mô tả ảnh, Tự phóng to; Không hội tụ (8) → Nghĩ gấp đôi;
- Suy luận (3) → Khung lập luận; Tích hợp chữ–hình (1) → Tự đọc chữ.

"Kế hoạch lệch ngay từ thiết kế: hai cách sửa tốt nhất lại nhắm vào nhóm chỉ có 1 và 3 câu."

**18. Bảy can thiệp, cùng 65 câu sai.** Chạy lại tự sửa được **10/65 = 15,4%**.
- Tốt nhất là Tự đọc chữ 30,8% (+15/−5, p = 0,04), nhưng **sau Holm p = 0,21**.
- Khung lập luận 26,2% (p_Holm 0,29); Tự phóng to và Tự mô tả đều 29,2%.

Không can thiệp nào còn ý nghĩa sau hiệu chỉnh.

**19. Ở quy mô lớn.** Khung lập luận lần thử đầu đạt 30,0%, nhưng chưa có đối chứng.
- Tự mô tả ảnh trên **544 câu: 39,2% so với 41,4% của chạy lại** (thua).
- Áp cho mọi 641 câu cạn ngân sách của VMMU (544 câu kia nằm trong số này): độ chính xác cả bộ đề 67,1% → 67,3% (p = 0,79).
- Nghĩ gấp đôi 55 câu: 29,1% → 30,9%.

**20. (*) Nghĩ gấp đôi.** Cho 24.000 token thì "Wait" tăng từ 249 lên 401 lần mà vẫn sai; thay hình bằng mô tả thì đúng.

**21. Kết luận giả định 3: không đạt.** Khớp với Huang và cs. (ICLR 2024): mô hình khó tự sửa khi không có phản hồi từ bên ngoài.

## Giả định 4 và chốt kế hoạch cũ (slide 22–24) — 19/10
**22.** Đăng ký trước: can thiệp khớp loại lỗi có hồi phục nhiều hơn không.
Kết quả **11/30 = 36,7% so với 29/90 = 32,2%**, chênh +0,044, KTC [−0,10; +0,20] → **không đạt**.

**23. Nói đúng mức.** "Em không nói kế hoạch cũ đã bị chứng minh là sai hoàn toàn. Mức hơn nhỏ 10–15 điểm có thể có thật,
nhưng muốn khẳng định thì cần khoảng **190 câu sai** cho mỗi can thiệp, trong khi em chỉ có 65."
→ "Vì vậy em đổi hướng."

**24. Vì sao chữa đúng câu sai mà vẫn không "dương"?** Nói theo ba bước:
1. "Có dương, nhưng phải trừ phần may: chạy lại y nguyên đã tự sửa 15,4%. Tự đọc chữ được 30,8%, nên phần do can thiệp
   chỉ khoảng 15 điểm, chưa đủ chắc (p_Holm 0,21)."
2. "Em chọn được câu sai là nhờ đã có đáp án. Dùng thật thì không biết câu nào sai. Áp cho mọi câu thì làm hỏng câu đúng:
   Tự mô tả ảnh giữ đúng 77,2% câu đúng, còn chạy lại giữ 84,8%; trên toàn VMMU 67,1% → 67,3%."
3. "Kể cả chẩn đoán đúng nhất (có người đọc, có đáp án), thuốc khớp lỗi vẫn không hơn (36,7 vs 32,2%), vì lỗi lớn nhất là
   thiếu kiến thức, một câu có nhiều nguyên nhân, và thuốc do chính Qwen tự làm."

→ "Mảnh còn thiếu không phải thuốc mà là **biết câu nào đang bệnh khi không có đáp án**. Đó là lý do em đổi hướng."

## Đổi hướng → ViEGA (slide 25–30) — 06–08/10
**25. Logic.** Không sửa được thì **biết trước câu nào sẽ sai**, rồi chuyển câu đó cho mô hình mạnh hơn.
Phản hồi duy nhất sửa chắc chắn là một nguồn bên ngoài (Gemini).

**26. Kiến trúc.** Câu hỏi → Qwen → điểm rủi ro → giữ hoặc chuyển. Bốn phiên bản: Luật, Nhãn, Tự học, Dò.

**27. Đối chứng (cả cũ lẫn mới).** "Trước khi đi tiếp, em chốt mỗi kết quả phải hơn cái gì":
- can thiệp → so với **chạy lại** (đã tự sửa 15,4%);
- tác tử → so với **Qwen một mình** và **chuyển ngẫu nhiên**;
- bộ dò → so với **xác suất đáp án** và **môn + độ dài đề**.

→ "Giờ em kiểm từng giả định."

**28. Tín hiệu đầu tiên: cạn ngân sách.** 401/860 câu sai (46,6%) dùng hết đúng 12.000 token.
Độ chính xác là 38,1% ở câu cạn ngân sách so với 75,8% ở câu còn lại. Luật đơn giản "cạn thì chuyển": tập Kiểm tra lên **68,0% → 83,5%**.

**29. ViEGA-Nhãn trên 200 câu giữ riêng.** Luật được đóng băng trước khi xem tập. Chuyển 20% câu: **68,0% → 81,5%**,
sửa 27 câu, làm hỏng **0** câu (p = 1,5·10⁻⁸); hơn ngẫu nhiên 3,7–9,8 điểm ở mọi mức.

**30. Ví dụ.** Câu nghĩ 179 token thì giữ, làm đúng; câu dùng hết 12.005 token thì chuyển, Gemini làm đúng.
→ "Nhưng đây là tín hiệu hộp đen, phải đợi giải xong mới biết. Có tín hiệu nào tốt hơn không?"

## Bộ dò (slide 31–35) — đăng ký trước 08/10, chấm 09/10
**31. Câu hỏi.** Trạng thái bên trong mô hình có "biết" câu sắp sai rõ hơn đầu ra không? So hơn 10 tín hiệu trên 1.330 câu MMMU-Pro.

**32. Dò-trước và Dò-sau.** Cùng một bộ dò, đặt ở hai điểm khác nhau:
- **điểm 1** sau khi đọc đề (≈2,6 s);
- **điểm 2** sau khi suy nghĩ xong (≈58 s).

Dò-trước rẻ và tiết kiệm token; Dò-sau chính xác hơn.

**33. Làm sao biết trước.** "Mô hình **đã đọc** đề rồi, chỉ **chưa suy nghĩ**."
- Lấy một vector 4.096 số, cho qua hồi quy logistic đã học từ 1.160 câu có nhãn.
- Đánh giá trên các câu chưa từng dùng; Qwen và Gemini đã làm mọi câu, nên phép đánh giá là mô phỏng lại.

**34. Dữ liệu cho bộ dò (08/10).** "Đến đây em cần một bộ đề **chưa ai nhìn**, vì mọi lựa chọn đã nhìn vào VMMU và tập Kiểm tra
chỉ có 200 câu."
- **Học:** Phát triển 210 + Cạn ngân sách 550 (VMMU) và 400 câu MMMU-Pro.
- **Chấm:** 1.330 câu MMMU-Pro (giả thuyết chính, 09/10); tập Kiểm tra 200 (tiếng Việt); về sau thêm 1.455 câu VMMU chưa dùng (20/10).
- MMMU-Pro cùng dạng đề trong một ảnh, nhưng khác ngôn ngữ và môn học, nên là phép thử khó.

**35. Kết quả đăng ký trước.**
- **Dò-sau 0,756** so với xác suất đáp án của mô hình 0,697 (+0,059 [+0,035; +0,082]) → **đạt**.
- **Dò-trước 0,703** → **đạt**.
- Mô hình 4B (10–12/10): 0,792 và 0,771 → **lặp lại được**.

## Thăm dò ngày 20/10 (slide 36–40)
**36. (*) Nâng cấp bộ dò.** Mạng MLP tệ hơn (0,700); kết hợp 4 tín hiệu chỉ nhích thêm +0,017.
Khoảng cách tới định tuyến lý tưởng còn khoảng 11 điểm; nút thắt là **thông tin**, không phải thuật toán.

**37. Cổng quyết định.** Dò-trước chuyển 20% câu:
- VMMU **68,0% → 78,0%** (ngẫu nhiên 73,1%), bớt 35,6% token;
- MMMU-Pro 55,8% → 62,9% (ngẫu nhiên 61,0%), bớt 22,8% token.

**38. Thước đo chuẩn.** Trên tiếng Việt, Dò-sau: AUROC 0,824, **chỉ cần gọi Gemini 35% câu** để lấy lại 80% khoảng cách
(xác suất đáp án cần 59%). Định tuyến hai tầng với ngân sách 30% trên MMMU-Pro: giữ 67,7%, bớt 16,2% token.

**39. Ở mức chuyển 20%, bộ dò thua tín hiệu hộp đen.** Nói thẳng trước khi bị hỏi:
- "Ở một điểm cắt, tín hiệu đơn giản nhất là độ dài suy nghĩ, không cần học gì, mà đã ngang hoặc hơn bộ dò: 81,0% so với 81,0%
  trên VMMU, và 65,7% so với 63,8% trên MMMU-Pro."
- "Bộ dò chỉ còn giá trị ở chỗ hộp đen không làm được:
  (1) Dò-trước có ngay sau 2,6 giây đọc đề, nên bớt 24–36% token, còn hộp đen phải chờ khoảng 58 giây;
  (2) xác suất đáng tin (ECE 0,046 so với 0,352);
  (3) xếp hạng toàn dải tốt hơn, nhưng ở từng điểm cắt thì lợi thế nhỏ."
- "Nếu chấp nhận chờ Qwen nghĩ xong, độ dài suy nghĩ là lựa chọn rẻ và đủ tốt."

**40. Trọng số và ngưỡng: tự động, không chỉnh tay.** Đọc sơ đồ 4 bước:
1. gom khoảng 200 câu của đề mới, cho Qwen làm rồi so với đáp án có sẵn để có nhãn;
2. học trọng số bằng hồi quy logistic, vài giây trên CPU;
3. đặt ngưỡng theo ngân sách: chuyển 20% thì ngưỡng là mức rủi ro ở phân vị 80%, không cần nhãn (trên 1.455 câu ra 0,57);
4. chạy.

"Khác ViEGA-Luật là luật viết tay. Không có nhãn của đề mới thì AUROC chỉ 0,639; có khoảng 200 câu thì lên 0,74–0,76."

## Kiểm định mới và trọn benchmark (slide 41–44) — 20/10
**41. Kiểm định mới, đăng ký trước, 1.455 câu.**
- **V1:** AUROC 0,742 so với đối chứng môn + độ dài 0,658 → đạt.
- **V2:** chuyển 20% câu: **86,9% so với ngẫu nhiên 84,3%** → đạt.

Nói thêm: ngẫu nhiên phải chuyển **39%** câu mới bằng, tức gọi Gemini nhiều gấp đôi. Giới hạn: phần đề này dễ hơn,
và bộ dò chỉ lấy lại khoảng 20% khoảng cách tới lý tưởng.

**42. Trọn benchmark (kiểm định chéo 5 phần, thăm dò).**
- Dò-trước: **0,752** trên VMMU 2.548 câu, **0,721** trên MMMU-Pro 1.730 câu.
- Dò-sau: **0,777** trên MMMU-Pro.

Kết quả khớp với các tập con. Nói thẳng: ở điểm cắt 20%, độ dài suy nghĩ còn nhỉnh hơn Dò-sau.

**43. Vì sao chia nhỏ.** Bốn lý do: bộ dò phải học từ câu có nhãn, mỗi câu hỏi cần loại câu riêng, chi phí, và đăng ký trước.
Dù vậy vẫn có số trên trọn benchmark (slide 42).

**44. Demo.**
- Câu IQ có rủi ro 0,83 → chuyển; Gemini làm đúng, còn Qwen tự làm thì sai.
- Câu Toán có rủi ro 0,02 → giữ; Qwen làm đúng.
- Có cả bỏ sót: câu Địa lý rủi ro 0,08 vẫn sai.

Lưu ý: đây là **phát lại** kết quả đã chạy.

## Giới hạn và tên đề tài (slide 45–46)
**45.** Sang đề mới thì chế độ bảo đảm vỡ (mục tiêu 25%, sai số thực 36,1%). Bộ dò cần khoảng **200 câu có nhãn** của đề mới.
Phương pháp cần truy cập trạng thái ẩn, nên không dùng được với mô hình chỉ có API.

**46. Tên đề tài.** "Can thiệp thích ứng" → "tự đánh giá độ tin cậy", vì giả định 3 và 4 không đạt.
Thêm "tiếng Anh" vì giả thuyết chính được chấm trên MMMU-Pro.

## Cập nhật 22–26/10 (slide 47–56) — lời giải không hội tụ
**47. Hai câu hội đồng chắc chắn sẽ hỏi.** "Sau buổi 22/10 em tự đặt hai câu khó nhất cho hướng mới: câu mới thì làm sao biết
nên can thiệp, và sao không chỉ đặt hạn token." Nói rõ: 4 lần đăng ký trước, mỗi lần viết sau khi lần trước có kết quả;
kiểm định cuối trên câu hỏi mới.
→ "Câu thứ nhất trước."

**48. Can thiệp khi không biết câu sai.** "Nếu biết trước câu nào sai, can thiệp nào cũng có vẻ tốt: mức trần cao hơn 9–17 điểm.
Nhưng áp lên mọi câu thì 5/6 trường hợp hỏng nhiều hơn hoặc bằng số sửa." Lọc bằng bộ dò cũng không cứu: MMMU-Pro 20% sửa 12,
hỏng 12. Chạy lại y nguyên 200 câu sai đã có 20% tự đúng.
→ "Vậy hành động trên câu rủi ro phải là chuyển ra ngoài. Câu hỏi là chuyển lúc nào."

**49. Dừng sớm: không đạt.** Đọc dải 4 ô. "Em thử theo dõi mô hình khi đang nghĩ. Ở 1.024 token bộ dò chưa hơn hộp đen; ép trả lời
thì đúng khoảng 34% ở mọi mốc. Nhưng trong cùng bảng, đọc **trước khi nghĩ** lại đoán không hội tụ tốt hơn rõ: 0,816 vs 0,733."
→ "Nên em kiểm định đúng điều đó."

**50. 6/6 bối cảnh.** "Không hội tụ là chạm ngân sách 12.000 token: khoảng một phần tư số câu, đúng chỉ 26–32%. Bộ dò học một lần
trên đề tiếng Việt, áp nguyên sang mô hình 4B, lời dặn tiếng Anh, giải mã lấy mẫu, câu mới, đề tiếng Việt: lần nào cũng hơn hộp
đen, AUROC 0,84–0,92." Nhấn: giải mã theo khuyến cáo của Qwen giảm không hội tụ gần một nửa nhưng không loại bỏ.

**51. (*) Có phải lặp thật?** "Với giải mã tham lam: 98% dòng cuối lặp nguyên văn. Với lấy mẫu: không lặp nguyên văn mà kiểm tra
đi kiểm tra lại. Hai kiểu đều chỉ đúng khoảng 31%, nên em gọi chung là không hội tụ."

**52. Kiểm định cuối.** Câu mở: "Đây là câu trả lời cho 'sao không chỉ đặt hạn token'." Giải thích hình: mỗi điểm cam và điểm
xanh cùng độ cao có cùng số lượt gọi Gemini; cam luôn nằm bên trái, tức cùng độ chính xác mà ít thời gian nghĩ hơn.
Số cần nói: **57,9% vs 68,6% token**, độ chính xác 66,5% vs 66,6%, cùng 25,3% lượt gọi; **115 vs 136 giây** mỗi câu;
tiếng Việt bớt 11,2 điểm. So với nghĩ hết: bớt 42% token, 58,1% → 66,5%.
→ "Tác tử được và mất ở đâu?"

**53. Được, mất và demo.** "93 câu được chuyển trước khi nghĩ thì 55 câu thật sự không hội tụ; trong các câu được chuyển, chỉ 4 câu
Qwen đúng mà Gemini sai, còn 37 câu ngược lại. Câu bộ dò bỏ sót thì hạn token chặn ở 6.000." Đọc 3 ví dụ demo; nói rõ là phát lại
từ dữ liệu đã lưu.

**54. Chạy được trên 4-bit?** "Em nạp lại mô hình ở 4-bit, áp nguyên bộ dò: AUROC 0,895 so với 0,894, tác tử vẫn bớt 11 điểm token.
Nói luôn giới hạn: NF4 không giống hệt Q4 của llama.cpp."

**55. Định vị.** "Ý tưởng bộ dò đọc trước khi sinh không mới: Zhang 2025, Lugoloobi COLM 2026. Em khác ở bối cảnh (đề ảnh tiếng Việt),
ở đối chứng (hạn token, mạnh hơn nghĩ hết), và ở chỗ đoán không hội tụ trước token đầu, lặp lại 6 lần."

**56. Sổ cái.** "24/34 giả thuyết đạt. Em liệt kê cả các lần không đạt. Vì các họ cuối được viết nối tiếp, kết luận chính chỉ dựa
vào họ Mới, dữ liệu sinh sau khi đóng băng. Sổ cái gồm cả hai lần chạy thật ở phần tiếp theo."
→ "Phần cuối là bản cuối của tác tử, làm theo góp ý rằng tác tử phải ra chất tác tử và không được khóa cứng 6.000 token."

## Cập nhật 26–27/10: tác tử ViEGA-Kế hoạch (slide 57–63)
**57. Tác tử nhìn gì, quyết định gì, gọi công cụ gì.** "Với mỗi câu, tác tử làm bốn bước. Một, tự đánh giá: Qwen đọc đề, hai bộ dò
cho rủi ro không hội tụ và rủi ro sai. Hai, lập kế hoạch: lấy 200 ca giống nhất trong bộ nhớ 1.496 ca đã chấm, tính lợi ích kỳ vọng
của 'hỏi Gemini ngay' và 'nghĩ tối đa b token' rồi chọn cái lớn nhất. Ba, hành động: Qwen nghĩ, máy chủ dừng đúng ở ngân sách đó,
chưa xong thì gọi Gemini. Bốn, tự kiểm sau khi trả lời. Mọi bước được ghi nhật ký kèm lý do và tự dự báo." Theo Russell & Norvig
đây là tác tử dựa trên độ hữu ích, có học từ bộ nhớ.

**58. Vì sao chỉ 2 công cụ.** "Em đã thử 9 công cụ, có số đo cho từng cái. Ví dụ tự mô tả ảnh sửa 17 câu nhưng làm hỏng 26. Chỉ có
suy nghĩ cục bộ với ngân sách tự chọn và hỏi Gemini là có lợi ròng. Đây là chỗ phần chẩn đoán lỗi nối vào tác tử: lỗi chủ yếu do
thiếu kiến thức và đọc sai hình, mô hình không tự bù được."

**59. Giá thay cho ngưỡng.** "Không còn 6.000 hay 10% đặt tay. Hai tham số còn lại là giá: V là giá trị một câu đúng, R là giá một
lượt gọi ra ngoài, quy ra token. Giá được chọn chỉ trên bộ nhớ bằng một luật viết trước: V = 4.000, R = 8.000." Chỉ hình bên phải:
"ngân sách tự cấp giảm dần theo rủi ro; nhóm rủi ro cao nhất 71% câu hỏi Gemini ngay."

**60. Phát lại có kiểm soát.** "Bộ nhớ không chứa câu nào của tập thử, đối chứng còn được chọn ngưỡng trên chính tập thử. Trên VMMU,
dù bộ nhớ không có câu tiếng Việt nào, tác tử chỉ dùng 36,8% token so với 60,1% của hạn token; trên MMMU-Pro ngang Kết hợp.
Kết quả giữ ở khoảng 33 trên 41 cặp giá."

**61. Lỗi lệch cảm biến.** "Chạy thử bắt được một lỗi thật: điểm của bản 4-bit giữ thứ hạng nhưng lệch xuống, nên tác tử quá tự tin.
Em sửa bằng hiệu chỉnh cảm biến, chỉ dùng trạng thái, không dùng nhãn. Máy chủ giả cho quyết định trùng 30/30 câu với phát lại."

**62. Chạy thật trên Kaggle.** "Đăng ký trước, 400 câu, 2 GPU T4, chạy 175 phút, không lỗi. Ở cùng 30,2% lượt gọi Gemini, tác tử
dùng 1.452 token mỗi câu so với 2.674 của hạn token, bớt 46%, độ chính xác bằng nhau 75,2%. Chạy thật khớp phát lại: tỉ số token
0,93, độ chính xác chênh 0,2 điểm. Cả ba giả thuyết đạt. Mỗi câu trung bình 93 giây so với 236 giây khi nghĩ hết."
Nói luôn giới hạn của lần này: Gemini là câu trả lời đã lưu; trạng thái đọc bằng bản 4-bit riêng chứ chưa từ chính llama.cpp;
giá chọn trên bộ nhớ có lời giải cũ của chính các câu thi.
→ "Lần 2 gỡ cả ba giới hạn đó."

**63. Chạy thật lần 2.** "Em vá llama.cpp để chính máy chủ đang nghĩ trả về trạng thái ẩn khi đọc đề, nên chỉ cần một mô hình; bước
nghĩ dùng lại đề trong bộ đệm. Gemini được gọi thật từ laptop, 305 lượt, 2,64 USD. Và 1.126 câu được chia đôi: mỗi nửa do tác tử có
bộ nhớ và giá chưa từng thấy nửa đó trả lời. Hai GPU L4 thuê theo giờ, 6 tiếng, không lỗi. Kết quả: bớt 25% token so với hạn token
cùng lượt gọi, khớp phát lại gần tuyệt đối về token (0,998). Cả ba giả thuyết đạt."
Nói thẳng điểm yếu, đừng đợi bị hỏi: "Nhưng độ chính xác thấp hơn 2,6 điểm và khoảng tin cậy không chứa 0, tức là kém hơn có ý nghĩa,
dù vẫn trong biên 5 điểm em đặt trước. Em kiểm tra thì trên cùng dữ liệu, chính sách của tác tử đúng ngang hạn token (0,693 so với
0,694). Khoảng chênh đến từ lời giải mới của Qwen, khoảng 2 điểm, và Gemini thật, khoảng 0,6 điểm. Phần phân rã này làm sau khi chấm
nên chỉ là thăm dò."
→ "Em tổng kết."

## Tổng kết (slide 64–68)
**64. Chốt lại: bảng từng khẳng định.** Đọc từ trên xuống, mỗi dòng theo mẫu "so với … thì được …":
- Kế hoạch cũ: đọc hình là nút thắt (đạt một phần), can thiệp sửa lỗi và can thiệp khớp lỗi (không đạt).
- Hướng mới: bốn dòng đều đạt. ViEGA-Nhãn 81,5% so với Qwen 68,0% và ngẫu nhiên 73,2%; Dò-sau 0,756 so với 0,697;
  Dò-trước 0,703 so với 0,554 và 0,589; trên đề mới 0,742 so với 0,658, và 86,9% so với 84,3%.
- Cập nhật 22–26/10: dừng sớm giữa lời giải (không đạt); không hội tụ trước khi nghĩ 0,84–0,92 so với hộp đen 0,70–0,82 (đạt);
  ViEGA-Kết hợp 57,9% token so với 68,6% của hạn token cùng lượt gọi, cùng độ chính xác (đạt); ViEGA-Kế hoạch chạy thật lần 1 1.452 so
  với 2.674 token mỗi câu, cùng độ chính xác 75,2% (đạt); lần 2 1.948 so với 2.608, độ chính xác 0,669 so với 0,694 (đạt, trong biên).

**65. Hiệu quả ở đâu, chưa ở đâu.** "Bộ dò giỏi **xếp hạng** câu rủi ro và tiết kiệm lượt gọi Gemini: ngẫu nhiên phải chuyển 39% câu
mới bằng bộ dò ở 20%. Nhưng nó còn xa lý tưởng, cần khoảng 200 câu có nhãn khi sang đề mới, không **sửa** được câu sai, và ở lần chạy thật thứ hai kém 2,6 điểm vì lời giải mới
và Gemini thật."

**66. Bài toán tổng quát: ai cần, pipeline.** Đây là câu trả lời cho "kết quả chỉ hơn vài %, làm để làm gì":
- Bài toán: **biết sớm khi nào mô hình nhỏ chạy tại chỗ không đáng tin**, để chỉ gửi những câu đó cho nguồn đắt hơn
  (mô hình lớn hoặc người duyệt).
- Đọc sơ đồ từ trái sang phải: cổng 1 (Dò-trước) quyết định ngay sau khi đọc đề, chuyển thì khỏi phải nghĩ; cổng 2 (Dò-sau)
  quyết định sau khi nghĩ.
- "Vài %" là so với tín hiệu khác. Còn so với **không có cổng** thì VMMU 66,2% → 74,4% và tập Kiểm tra 68,0% → 81,5%;
  so với **ngẫu nhiên** thì gọi Gemini ít hơn khoảng một nửa; so với **hộp đen** thì biết trước khi nghĩ, bớt 24–36% token.
- Nói luôn giới hạn: đề mới cần khoảng 200 câu có nhãn; không sửa được câu sai.

**67. Kết quả chính.** Ba con số:
- **68,0% → 81,5%** (tiếng Việt, 200 câu);
- **81,5% → 86,9%** (1.455 câu chưa dùng; phần dễ hơn, nên Qwen một mình đã đúng 81,5%: trùng số với ô bên trái là tình cờ, khác tập);
- **AUROC 0,756** (tiếng Anh, lặp lại trên 4B).

Dùng khi cần chạy cục bộ hoặc giới hạn chi phí API; Gemini một mình đúng 93–95% nhưng phải gửi mọi câu.

**68. Việc còn lại và xin góp ý.** Người gán nhãn thứ hai (κ); tự viết lại các chương; rút gọn slide.
Xin góp ý ba điều: thời lượng, có nên chạy thêm phép kiểm Tự đọc chữ (và Dò-sau trên VMMU chưa dùng, khoảng 25 giờ GPU),
và quy định về dùng AI.

---
Câu hỏi khó và cách trả lời: xem `HOI_DAP_29_10.md`.
