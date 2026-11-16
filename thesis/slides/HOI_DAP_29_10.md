# Chuẩn bị hỏi đáp — báo cáo tiến độ 29/10/2026

Mỗi câu: trả lời ngắn trước (1–2 câu), số liệu để đỡ sau. Mọi con số dưới đây có trong slide hoặc `results/thesis/tables/viega/`. Số trang theo bản ngắn: trang chính 1–25, Dự phòng DP 1–55
(DP 1–2 là mục lục bấm được; bảng "bị hỏi thì mở trang nào" ở cuối `KICH_BAN_29_10.md`).

## Câu hỏi mới cho phần "Cập nhật 22–26/10" (trang chính 14–21; Dự phòng DP 39–49)

### N1. "Ý tưởng bộ dò đọc trạng thái trước khi sinh đã có người làm rồi. Đóng góp mới của em là gì?"
**Trả lời ngắn:** "Đúng, ý tưởng không mới (Zhang 2025, Lugoloobi 2026, arXiv; em đã trích trong chương 2). Em đóng góp ở ba chỗ:
bối cảnh đề thi dạng ảnh tiếng Việt, đoán *không hội tụ* trước token suy nghĩ đầu tiên, và so với **Limit token**, một đối chứng
mạnh hơn nhiều so với để mô hình nghĩ hết."
- Các bài kia so với nghĩ hết, nên báo tiết kiệm 62–94%. So với nghĩ hết, em cũng bớt 42% token; nhưng con số em nhấn là
  **−10,7 điểm so với Limit token cùng lượt gọi**, vì đó là cái người ta thật sự sẽ triển khai.
- Lặp lại 6 bối cảnh, đăng ký trước, kèm kết quả âm (dừng sớm không đạt).

### N2. "Sao không chỉ đặt Limit token? Không cần bộ dò."
**Trả lời ngắn:** "Limit token là đối chứng chính của em. Nó vẫn phải đốt đủ X token cho mỗi câu không hội tụ rồi mới chuyển.
Bộ dò nhận ra trước khoảng một nửa số câu đó và chuyển ngay, 0 token."
- Câu mới: 57,9% vs 68,6% token, độ chính xác 66,5% vs 66,6%, cùng 25,3% lượt gọi Gemini; 115 vs 136 giây/câu.
- Ngưỡng của Limit token còn được chọn ngay trên dữ liệu kiểm tra, tức có lợi cho đối chứng.
- Ở cả 3 mức Limit 4.000 / 6.000 / 8.000, đoán trước + Limit token đều nằm bên trái (Hình chi phí).

### N3. "Câu mới thì tác tử đâu biết câu nào sai mà can thiệp? Can thiệp có làm hỏng câu đúng không?"
**Trả lời ngắn:** "Đúng vậy, và em đã đo: áp can thiệp cho mọi câu thì 5/6 trường hợp hỏng nhiều hơn hoặc bằng số sửa. Lọc bằng bộ
dò cũng không cứu được. Vì thế tác tử không can thiệp lên Qwen mà chuyển câu rủi ro ra ngoài."
- Tự mô tả ảnh trên Kiểm tra: sửa 17, hỏng 26. MMMU-Pro: 77 / 89.
- Con số "chỉ câu sai" (+9–17 điểm) là mức trần khi biết đáp án. Chạy lại y nguyên câu sai đã 20% tự đúng.

### N4. "Nhãn 'lặp vòng' chỉ là chạm 12.000 token, sao biết là lặp thật?"
**Trả lời ngắn:** "Với giải mã tham lam: 98% dòng ở đoạn cuối lặp nguyên văn. Với lấy mẫu thì không lặp nguyên văn mà kiểm tra đi
kiểm tra lại. Em không gọi là 'lặp' mà gọi là *không hội tụ*: cả hai kiểu chỉ đúng khoảng 31%, tốn token mà không ra kết quả."

### N5. "Giải mã tham lam không phải cấu hình Qwen khuyến cáo. Có phải lỗi do cấu hình?"
**Trả lời ngắn:** "Em đã chạy lại với cấu hình khuyến cáo (nhiệt độ 0,6, top_p 0,95): không hội tụ giảm từ 23,3% xuống 12,0% chứ
không mất; bộ dò vẫn đoán tốt hơn (0,894 vs 0,819). Kiểm định cuối chạy hoàn toàn ở cấu hình khuyến cáo."

### N6. "Em đăng ký trước nhiều lần liên tiếp sau khi thất bại, có phải là thử đến khi đạt?"
**Trả lời ngắn:** "Em liệt kê đủ trong sổ cái: 24/34 giả thuyết đạt, có cả những lần không đạt. Các họ cuối viết nối tiếp, nên em
chỉ dựa kết luận chính vào họ Mới: dữ liệu sinh **sau** khi kế hoạch và mã chấm đóng băng, chưa từng dùng để nghĩ ra giả thuyết."
- Mức 10% và Limit 6.000 chọn từ thăm dò; em ghi rõ trong kế hoạch.

### N7. "Tác tử này chạy thật được không?"
**Trả lời ngắn:** "Bộ dò học trên fp16 vẫn giữ nguyên chất lượng khi đọc trạng thái từ bản lượng tử hóa 4-bit: AUROC 0,895 so với
0,894, và tác tử kết hợp vẫn bớt 11 điểm token (đăng ký trước, chấm 26/10). Phần chưa làm là đọc trạng thái trực tiếp trong llama.cpp;
demo hiện là phát lại từ dữ liệu đã lưu." *(Đã có chạy thật 26/10, xem N15: dùng N15 thay câu trả lời này.)*
- 4-bit NF4 không giống hệt Q4_K_M; em ghi rõ là phép thử độ bền với lượng tử hóa, chưa phải triển khai trong llama.cpp.
- Chi phí bộ dò gần như bằng 0: một tích vô hướng trên trạng thái của bước đọc đề, vốn phải làm.

### N8. "Tiết kiệm được bao nhiêu tiền thật?"
**Trả lời ngắn:** "Tiền Gemini như nhau vì so cùng lượt gọi: khoảng 1,16 USD cho 1.000 câu. Phần tiết kiệm là thời gian GPU của Qwen:
bớt 21 giây mỗi câu (136 → 115 giây trên T4), tức khoảng 15%."

### N9. "Bộ dò bỏ sót nhiều câu không hội tụ (57/112)?"
**Trả lời ngắn:** "Đúng, nên bộ dò không thay được Limit token mà bổ sung cho nó: bắt sớm những câu dễ nhận ra, Limit token chặn phần
còn lại. Trong số câu được chuyển, chỉ 4 câu Qwen đúng mà Gemini sai; 37 câu ngược lại."

## Câu hỏi mới cho phần "Cập nhật 26/10: tác tử"

### N10. "Đây là bộ định tuyến chứ có phải tác tử đâu?"
**Trả lời ngắn:** "Theo định nghĩa của Russell & Norvig, tác tử là thứ cảm nhận môi trường qua cảm biến và hành động qua cơ cấu
chấp hành để đạt mục tiêu. Tác tử cuối có đủ: cảm biến (tự đánh giá trước khi nghĩ, đếm token khi nghĩ, tự kiểm sau khi trả lời),
công cụ (suy nghĩ cục bộ với ngân sách tự chọn, hỏi Gemini), mục tiêu có giá rõ ràng, bộ nhớ 1.496 ca đã chấm, và nhật ký lý do.
Nó thuộc loại *dựa trên độ hữu ích, có học*."
- Khác bộ định tuyến hai lựa chọn: tác tử chọn **ngân sách suy nghĩ cho từng câu** (13 mức), quyết định ở nhiều thời điểm,
  và tự dự báo kết quả của mình (dự báo khớp thực tế trong khoảng 2 điểm trên MMMU-Pro).
- Em không nhận là tác tử đa công cụ kiểu ReAct, vì đã đo và thấy các công cụ tự sửa không có lợi khi chưa biết câu sai (N11).

### N11. "Tác tử chỉ có 2 công cụ, ít quá?"
**Trả lời ngắn:** "Em đã thử 9 công cụ (slide bảng công cụ) và chỉ giữ những công cụ có lợi ròng khi **chưa biết câu nào sai**.
Tự mô tả ảnh sửa 17 câu nhưng hỏng 26; tự đọc chữ, tự phóng to, khung lập luận, nhắc chốt không hơn chạy lại; trả lời ngay
không nghĩ chỉ đúng 46,5% so với 68%."
- Đây là chỗ phần chẩn đoán lỗi nối với tác tử: lỗi chủ yếu do thiếu kiến thức và đọc sai hình, mô hình không tự bù được, nên
  công cụ đáng giữ là nguồn bên ngoài. Công cụ tiếp theo nên thêm là tra cứu kiến thức (Luật giao thông, sách giáo khoa).

### N12. "Con số 6.000 token, 10% ở đâu ra?"
**Trả lời ngắn:** "Đó là của bản trước (Đoán trước + Limit token), chọn sau thăm dò, em đã ghi là hạn chế. Bản cuối bỏ cả hai: tác tử tự chọn
ngân sách cho từng câu bằng lợi ích kỳ vọng tính từ 200 ca giống nhất trong bộ nhớ. Hai tham số còn lại là **giá** (giá trị một câu
đúng V, giá một lượt gọi ngoài R), chọn chỉ trên bộ nhớ bằng luật viết trước: V = 4.000, R = 8.000."
- Không phụ thuộc một cặp giá: ở hơn 40 cặp, tác tử ít token hơn Limit token ở 32/41 (MMMU-Pro) và 34/42 (VMMU).
- Phát lại có kiểm soát (bộ nhớ không chứa câu nào của tập thử): VMMU 36,8% token so với 60,1% (Limit token) và 49,9% (Đoán trước + Limit token);
  MMMU-Pro 63,0% so với 75,3%, ngang Đoán trước + Limit token.

### N13. "Sao không gửi hết cho Gemini, Gemini vừa rẻ vừa đúng hơn?"
**Trả lời ngắn:** "Nếu chỉ tính tiền thì đúng: Gemini đúng 82–93%, mỗi lượt khoảng 0,005 USD. Lý do chạy mô hình mở là quyền riêng
tư của đề thi, chạy không cần mạng và hạn mức API. Giá R trong tác tử chính là cách quy những lý do này ra cùng đơn vị với token;
R = 8.000 nghĩa là một lượt gửi ra ngoài 'đắt' bằng 8.000 token suy nghĩ tại chỗ."
- Với R nhỏ (Gemini coi như miễn phí), chính tác tử sẽ chuyển gần hết câu ra ngoài: cách này nhất quán, không phải lỗ hổng.

### N14. "Bước tự kiểm sau khi trả lời có tác dụng không?"
**Trả lời ngắn:** "Ở giá đã chọn thì không: R > V nên ngưỡng giữ âm, tác tử luôn giữ đáp án đã xong (em ghi sẵn trong bản đăng ký).
Bước này có tác dụng khi người vận hành coi trọng độ chính xác hơn (V lớn so với R)."

### N15. "Chạy thật hay vẫn phát lại?" (thay N7)
**Trả lời ngắn:** "Chạy thật trên 2 GPU T4 của Kaggle, đăng ký trước: GPU 1 đọc đề và tự đánh giá bằng bản 4-bit, GPU 0 suy nghĩ
bằng llama.cpp và dừng đúng ở ngân sách tác tử chọn. 400 câu, 175 phút, không lỗi. Ở cùng 30,2% lượt gọi, tác tử dùng 1.452
token mỗi câu so với 2.674 của Limit token, cùng độ chính xác 75,2%; chạy thật khớp phát lại (token 0,93 lần, độ chính xác +0,2 điểm).
Cả ba giả thuyết đăng ký trước đều đạt."
- Thời gian thật: đọc đề + tự đánh giá trung vị 5 giây (song song trên GPU 1); một câu trung bình 93 giây so với 236 giây khi nghĩ hết.
- Tác tử thật sự phân hóa: hỏi Gemini ngay 109 câu, cho nghĩ 12.000 token 75 câu, còn lại ở giữa. Tự dự báo đúng 0,71, thực tế 0,75.
- Giới hạn: câu hỏi là câu của kiểm định cuối (lời giải mới, seed khác), vì phần VMMU chưa dùng bị lệch về câu dễ; Gemini là câu
  trả lời đã lưu để khóa API không lên máy thuê; trạng thái đọc bằng bản NF4 riêng chứ chưa từ chính llama.cpp.
- Lần 2 (26–27/10) gỡ hai giới hạn sau và chia đôi chéo bộ nhớ: xem N16.

### N16. "Lần chạy thật thứ hai kém hơn 2,6 điểm, vậy tác tử có tệ đi không?"
**Trả lời ngắn:** "Không phải do quyết định của tác tử. Trên cùng lời giải và cùng câu trả lời Gemini đã lưu, tác tử đúng 0,693, hạn
token cùng lượt gọi đúng 0,694. Còn so với lần phát lại, token khớp 0,998 lần, tức tác tử ra đúng các quyết định như dự kiến. Khoảng
chênh nằm ở dữ liệu của lần chạy: lời giải mới của Qwen đúng ít hơn khoảng 2 điểm, Gemini thật đúng ít hơn bản lưu khoảng 0,6 điểm
(chỉ trùng đáp án 85%). Em báo đúng như kết quả: đạt biên 5 điểm, nhưng kém có ý nghĩa."
- Phân rã (thăm dò, `tables/viega/agent_live2_gap.md`): 785 câu cả hai giữ Qwen: 0,638 so với 0,669 (−2,1 điểm vào tổng);
  277 câu cả hai gọi Gemini: 0,736 so với 0,762 (9 câu thật đúng/bản lưu sai, 16 ngược lại, p = 0,19; −0,6 điểm).
- Lời giải mới không dài hơn: trên 916 câu có nghĩ, xong trong ngân sách 0,910 so với 0,906; "xong và đúng" 0,576 so với 0,593 (không
  có ý nghĩa). Trên 284 câu chung với lần 1: lần 1 (T4) = E11 = 0,662; lần 2 (L4) 0,641 (không có ý nghĩa).
- Chưa tách được ngẫu nhiên với môi trường (L4, bộ đệm dùng chung): cần chạy lại cả 1.126 câu trên L4, khoảng 19 giờ trên 2 GPU
  (~30 USD). Em không chạy vì kết quả đó không đổi kết luận về chính sách: mọi chính sách dùng Qwen và Gemini đều chịu cùng tác động.

### N17. "Sao không chạy riêng chỉ Qwen hay chỉ Gemini trên đúng tập đó để so?"
**Trả lời ngắn:** "Đã có, trên đúng 1.126 câu đó: chỉ Qwen (nghĩ hết, lời giải E11) đúng 0,591 với 3.908 token mỗi câu; chỉ Gemini
(câu trả lời đã lưu, cùng cấu hình và đề) đúng 0,839. Tác tử chạy thật đúng 0,669 với 1.948 token và chỉ gọi Gemini 27% số câu.
Đối chứng chính em đăng ký trước là Limit token cùng lượt gọi, mạnh hơn hai cái đó vì cùng chi phí Gemini."
- Chạy lại chỉ Qwen trên L4 chỉ trả lời câu "lời giải L4 có kém hơn không" (xem N16), không đổi so sánh chính sách.
- Gọi lại Gemini cho mọi câu tốn khoảng 10 USD; trên 277 câu đã gọi lại, Gemini thật và bản lưu khác nhau không có ý nghĩa.
- Tác tử không thay được Gemini về độ chính xác: nó bán độ chính xác lấy chi phí. Ở cùng chi phí Gemini, nó tốn ít token Qwen hơn.
- Chạy thử đã bắt được lệch cảm biến 4-bit (điểm giữ thứ hạng nhưng lệch xuống), đã sửa bằng hiệu chỉnh trước khi chạy.

### N18. "Chỉ cần nói 'phải biết câu sai mới chọn được thuốc' là đủ bác kế hoạch cũ, sao phải làm cả loạt thí nghiệm?"
**Trả lời ngắn:** "Câu đó chỉ nói kế hoạch *khó dùng*, chưa nói thuốc *không có tác dụng*. Nếu chỉ có câu đó thì có thể phản bác ngay:
'vậy đoán trước câu sai', mà chính đề tài cho thấy đoán được. Nên em kiểm cả trường hợp đã biết câu sai, kể cả biết loại lỗi:
vẫn không hơn chạy lại (trang 4, chi tiết DP 60)."
- Câu đó còn dựa vào một điều phải đo mới biết: thuốc làm hỏng câu đang đúng (Tự mô tả ảnh giữ đúng 77,2% so với chạy lại 84,8%).
  Nếu thuốc vô hại thì cứ áp cho mọi câu, khỏi cần biết câu nào sai.
- Chẩn đoán còn quyết định công cụ của tác tử: thiếu kiến thức → hỏi Gemini; không hội tụ → giới hạn ngân sách suy nghĩ.


### N19. "Mô hình nào thì dùng được bộ dò của em?"
**Trả lời ngắn:** "Cần ba điều: đọc được trạng thái ẩn, tức mô hình mở và tự chạy; khoảng 200 câu có nhãn đúng/sai của chính mô hình đó
trên loại đề đó; và học riêng cho từng mô hình, chỉ mất vài giây trên CPU (trang 12)."
- Mô hình chỉ có API như Gemini thì không dùng được, vì không lấy được trạng thái ẩn.
- Chưa có nhãn của đề mới thì bộ dò học trên VMMU chỉ đạt 0,639 trên MMMU-Pro; có khoảng 200 câu thì lên 0,74–0,76.
- Bộ dò không chuyển được giữa hai mô hình: mô hình 4B phải học lại, và đạt 0,792.

### N20. "Bộ dò tốt là nhờ mô hình xịn hay nhờ dữ liệu?"
**Trả lời ngắn:** "Không phải nhờ mô hình xịn: mô hình 4B yếu hơn mà bộ dò của nó còn tốt hơn (0,792 so với 0,756). Cũng không phải
nhờ thuật toán: MLP kém hơn logistic (0,700), kết hợp nhiều tín hiệu chỉ thêm 0,017. Cái quyết định là **dữ liệu có nhãn cùng loại đề**
và **thông tin có sẵn trong trạng thái**."
- Dữ liệu cùng loại đề: thêm 400 câu VMMU vào tập học tăng 0,016; thiếu nhãn của đề mới thì tụt còn 0,639.
- Còn cách định tuyến lý tưởng khoảng 11 điểm ở mức chuyển 20% (64,5% so với 75,8%): nút thắt là thông tin, không phải thuật toán.
- Nói đúng mức: mới kiểm trên hai mô hình cùng họ Qwen3-VL, chưa khẳng định cho mọi mô hình.

### N21. "Đề tài mới ở đâu, và ai cần?"
**Trả lời ngắn:** "Ý tưởng bộ dò đọc trước khi sinh không mới (Zhang 2025, Lugoloobi 2026, arXiv). Cái mới nằm ở bốn chỗ:"
1. **Bối cảnh**: mô hình suy luận đa phương thức trên đề thi chỉ có ảnh, tiếng Việt, kiểm lại trên tiếng Anh.
2. **Đoán không hội tụ trước token đầu tiên**, lặp lại ở 6/6 bối cảnh, và kết hợp với Limit token, một đối chứng mạnh hơn "nghĩ hết".
3. **Tác tử chạy thật**: vá llama.cpp để chính máy chủ trả trạng thái ẩn; ngân sách chọn theo giá, không ngưỡng tay; đăng ký trước, chạy thật hai lần.
4. **Kết quả âm tính có đối chứng**: chẩn đoán lỗi rồi "chọn thuốc" không hơn chạy lại; kèm rà đáp án VMMU (khoảng 3,9% câu đáng ngờ).

Ai cần:
- giải đề hoặc gia sư chạy cục bộ: đề chưa công bố, dữ liệu học sinh không được gửi ra ngoài, chỉ câu rủi ro mới gửi;
- người vận hành: bỏ được phần suy nghĩ của những câu đằng nào cũng sai;
- người làm benchmark tiếng Việt: danh sách câu có đáp án đáng ngờ;
- người kiểm duyệt: xếp thứ tự câu cần người xem. Hướng này mới là tiềm năng, chưa thử.

### N22. "Tác tử lưu kinh nghiệm dưới dạng gì, ở đâu? Có tự học thêm khi chạy không?"
**Trả lời ngắn:** "Kinh nghiệm là một bảng số: mỗi dòng là một câu đã chấm, gồm hai rủi ro lúc đọc đề, số token khi nghĩ hết, Qwen
đúng không, Gemini đúng không (trang 14). Bộ nhớ đóng băng khi chạy, nên không tự học thêm."
- Tệp: `memory.npz`, `probe_loop.npz`, `probe_wrong.npz`, `agent.json` trong `results/thesis/viega/agent/` (lần 1, 1.496 ca) và
  `agent_native/fold0|fold1/` (lần 2, 933 ca mỗi nửa, khóa bằng `agent_native.sha256`).
- Vì sao chưa nạp nhật ký vào bộ nhớ: câu bị cắt ở b* thì không biết nghĩ hết sẽ tốn bao nhiêu token và có đúng không; câu hỏi
  Gemini ngay thì không có gì về Qwen. Nạp vào sẽ làm bộ nhớ lệch. Muốn tự học dần phải thỉnh thoảng cho nghĩ hết để thăm dò.

### N23. "Đổi sang mô hình khác, hoặc đề khác, thì phải làm lại gì?"
**Trả lời ngắn:** "Đổi mô hình thì học lại bộ dò và dựng lại bộ nhớ, chỉ giữ cách làm và cột Gemini. Đổi đề thì giữ mô hình, cần
khoảng 200 câu có nhãn của đề mới (trang 14)."
- Mô hình mới: phải giải khoảng 1.300–1.500 câu một lần, vài chục giờ GPU; học bộ dò và chọn giá chỉ mất vài giây. Ví dụ mô hình 4B học lại đạt 0,792.
- Đề mới: không có nhãn thì bộ dò còn 0,639, có khoảng 200 câu thì 0,74–0,76. Bộ nhớ cũ vẫn dùng được một phần: không có câu tiếng
  Việt nào mà trên VMMU tác tử vẫn chỉ dùng 36,8% token, so với 60,1% của Limit token.
- Cùng mô hình, đổi cách chạy (nén 4-bit): giữ nguyên, chỉ hiệu chỉnh thang điểm, không cần nhãn (0,895 so với 0,894).

### N24. "ViEGA là gì? Trong mã nguồn thấy tên ViEGA mà slide không dùng."
**Trả lời ngắn:** "ViEGA (*Vietnamese Evidence-Grounded Agent*) là tên dự án em đặt từ tháng 9, khi ý tưởng là tác tử thu thập
bằng chứng thị giác cho đề tiếng Việt. Hướng đã đổi nên tên không còn đúng nghĩa; em giữ nó làm tên kho mã, còn trong báo cáo chỉ
gọi là tác tử."
- Ba thế hệ (trang 5): chuyển sau khi trả lời (4 bản, DP 21) → Đoán trước + Limit token (ngưỡng tay) → **tác tử tự lập kế hoạch (bản cuối)**.

### N25. "65 câu ở DP 61 có nhãn lỗi chưa? Chạy lại chỉ đúng 10 mà mỗi can thiệp sửa 11–20 câu, vậy một câu dùng nhiều can thiệp à?"
**Trả lời ngắn:** "Có nhãn: cả 65 câu nằm trong 100 câu em đọc chuỗi suy nghĩ. Mỗi can thiệp được chạy riêng trên **cả 65 câu**,
giống thử từng thuốc trên cùng nhóm bệnh nhân, nên số câu sửa được của các can thiệp chồng lên nhau, không cộng lại thành 65."
- Nhãn: máy đề xuất, một người duyệt (đồng ý 97/100, phân vân 3); chưa có người thứ hai gán độc lập.
  Trong 65 câu: đọc hình 17, kiến thức 16, không hội tụ 10, suy luận 2, ghép chữ–hình 1, khác 2; loại 17 (7 đề/đáp án đáng ngờ, 10 không xác định được lỗi).
- Chồng lấn (tính lại sau, chỉ tham khảo): 24 câu không can thiệp nào sửa được; 16 câu chỉ một can thiệp sửa được; 25 câu được từ 2 can thiệp trở lên sửa.
  41/65 câu được ít nhất một can thiệp sửa.
- Vì sao chạy hết lên mọi câu: so ghép cặp với chạy lại trên cùng câu, và sau đó mới so "thuốc đúng bệnh" với "thuốc khác" bằng nhãn (DP 62).
- Một câu được nhiều thuốc khác nhau sửa **không chứng minh nhãn sai**, vì thuốc không được chọn theo nhãn. Nhưng nó cho thấy cách sửa
  không đặc hiệu theo loại lỗi; DP 62 kiểm điều này (36,7% so với 32,2%, KTC chứa 0). Có hai cách giải thích chưa tách được:
  nhãn nhiễu (một người duyệt), hoặc can thiệp chỉ "lắc" mô hình như một lần chạy lại.
- 8/10 câu chạy lại sửa được nằm trong nhóm bị loại (đề đáng ngờ hoặc không rõ lỗi).
---

## 0g. "Kết quả chỉ hơn vài %, vậy làm ra để làm gì, ai cần?"  ← câu trăn trở nhất, DP 50
**Trả lời ngắn:** "Nếu mục tiêu là tăng độ chính xác thật nhiều thì đây không phải giải pháp đó; em cũng đã cho thấy
tự sửa lỗi không có lợi. Bài toán em giải là **biết sớm khi nào mô hình nhỏ chạy tại chỗ không đáng tin**, để chỉ gửi những
câu đó cho nguồn đắt hơn."

"Vài %" là so với tín hiệu khác. Ba phép so cho ba câu chuyện khác nhau:

| So với | Kết quả khi chuyển 20% |
|---|---|
| không có cổng | trọn VMMU 66,2% → 74,4%; Kiểm tra 68,0% → 81,5% |
| chọn ngẫu nhiên | cùng độ chính xác, gọi Gemini ít hơn khoảng một nửa |
| tín hiệu hộp đen | ngang độ chính xác, nhưng quyết định **trước khi nghĩ**, bớt 24–36% token |

**Ai cần:**
1. Hệ thống giải đề hoặc gia sư phải chạy cục bộ (đề chưa công bố, dữ liệu học sinh, không có mạng).
2. Người kiểm duyệt: xếp thứ tự câu cần người xem. Đây là tiềm năng; nói rõ là chưa thử.
3. Người vận hành: bỏ phần suy nghĩ của những câu đằng nào cũng sai.

**Đóng góp khoa học**, tách khỏi phần sản phẩm: trạng thái bên trong của mô hình *ngay lúc đọc đề* đã mang tín hiệu "sắp sai",
lặp lại trên 2 mô hình và 2 ngôn ngữ. Còn kết quả âm (tự sửa không hiệu quả) giúp người làm sau khỏi tốn công.

**Đừng nói** "hệ thống tăng độ chính xác vượt trội". Hãy nói: "**cùng độ chính xác với chi phí thấp hơn, và quyết định sớm hơn**".

## 0h. "Đã chẩn đoán rồi dùng đúng tool cho câu sai, sao kết quả không dương?"  ← trang 4, DP 60, DP 20
**Trả lời ngắn:** "Có dương, nhưng (1) phải trừ phần may, (2) chọn được câu sai là nhờ đã có đáp án, và (3) kể cả chẩn
đoán đúng nhất thì thuốc khớp lỗi vẫn không hơn."

1. **Phần may:** chạy lại y nguyên đã tự sửa 15,4% câu sai, do mô hình có tính ngẫu nhiên. Tự đọc chữ được 30,8%, nên
   phần thật sự do can thiệp chỉ khoảng 15 điểm. Với 65 câu thì chưa đủ chắc (p_Holm 0,21); cần khoảng 190 câu.
2. **Thí nghiệm trên câu sai là tình huống lý tưởng hóa:** biết câu nào sai là nhờ có đáp án. Dùng thật thì không biết, nên
   phải áp cho mọi câu. Khi đó câu đúng bị làm hỏng: Tự mô tả ảnh giữ đúng 77,2% câu đúng, còn chạy lại giữ 84,8%;
   trên toàn VMMU 67,1% → 67,3% (p = 0,79).
3. **Chẩn đoán tốt nhất vẫn không giúp:** có người đọc chuỗi suy nghĩ và có đáp án, nhưng thuốc khớp lỗi hồi phục 36,7%
   so với không khớp 32,2%. Lý do:
   - lỗi lớn nhất là thiếu kiến thức (24/58 câu), không thuốc nào bù được;
   - một câu sai thường có nhiều nguyên nhân;
   - thuốc do chính Qwen tự làm. Chỉ nguồn bên ngoài mới sửa chắc: mô tả do người viết 63,3% → 71,0%.

**Câu chốt:** "Mảnh còn thiếu không phải thuốc, mà là *biết câu nào đang bệnh khi không có đáp án*. Hướng mới giải đúng mảnh đó."

## 0i. "Sao chỉ chạy 65 câu? Đủ để bác bỏ không? Câu nào được chọn?"  ← DP 62, DP 19
**Trả lời ngắn:** "65 câu **không đủ để bác bỏ**, và em không nói là đã bác bỏ. Em chỉ nói là **không được ủng hộ**."
- **65 câu là gì:** toàn bộ câu Qwen sai (lần gốc) trong tập Phát triển, không chọn lọc. Tập Phát triển là tập con ngẫu nhiên
  do tác giả VMMU công bố, và là tập duy nhất có mô tả hình do người viết cùng nhãn loại lỗi do người gán.
- **Vì sao không chạy 190 câu:** chỉ khoảng 100 câu sai có nhãn loại lỗi; muốn lên 190 câu phải gán nhãn tay thêm khoảng 100 câu,
  và tốn hơn 20 giờ GPU (gần hết quota một tuần).
- **Bằng chứng không chỉ từ 65 câu:** Tự mô tả ảnh trên 544 câu thua chạy lại (39,2% so với 41,4%); áp cho mọi 641 câu cạn ngân sách
  67,1% → 67,3% (p = 0,79).
- **65 câu cho biết gì:** không có hiệu quả lớn (đã loại mức hơn khoảng 28 điểm trở lên); mức 10–15 điểm thì chưa kết luận được.
- **Nếu thầy cô thấy cần:** chạy kiểm khẳng định Tự đọc chữ trên 200 câu Câu sai (khoảng 5 giờ GPU, đăng ký trước). Mục này
  đã có trong slide "Xin thầy cô góp ý".

## 0. "Làm sao em biết câu nào nên chuyển khi mô hình chưa đọc / chưa giải?"  ← câu dễ bị hỏi nhất
**Trả lời ngắn:** mô hình *đã đọc* đề rồi, chỉ *chưa suy nghĩ*. Em đọc trạng thái bên trong mô hình ngay sau khi
nó đọc xong đề, và một bộ phân loại đơn giản đã học từ hơn một nghìn câu cũ cho biết trạng thái đó giống
"câu sắp sai" hay "câu sắp đúng".

Nếu được hỏi tiếp, giải thích từng bước:
1. **Đọc đề = một lượt tính** (prefill) trên ảnh + câu hỏi, khoảng 2,6 s. Suy nghĩ mới là phần đắt: khoảng 58 s,
   hàng nghìn token. Bộ dò đứng ở *giữa* hai bước này.
2. **Lấy gì:** vector trạng thái ẩn 4.096 số ở token cuối của đề, lớp 28 của Qwen.
3. **Học thế nào:** hồi quy logistic, nhãn là "Qwen trả lời sai" trên **1.160 câu đã biết kết quả**
   (399 MMMU-Pro, 210 tập Phát triển, 550 tập Cạn ngân sách). Không huấn luyện lại Qwen.
4. **Quyết định:** chấm rủi ro cho mỗi câu (dưới 6 µs), chuyển k% câu rủi ro cao nhất sang Gemini.
   Ngưỡng chọn theo ngân sách, ví dụ 20% thì ngưỡng là 0,57.

**"Vì sao lại biết trước được?"** Giống học sinh đọc đề xong đã thấy "câu này mình không chắc". Bằng chứng nó
không chỉ đoán theo "môn khó, đề dài": một đối chứng chỉ dùng môn học và độ dài đề đạt AUROC 0,658, còn bộ dò đạt 0,742.

**"Đánh giá thế nào, có ăn gian không?"**
- Câu kiểm tra **chưa từng dùng** để học hay chọn bộ dò: 1.455 câu VMMU và 1.330 câu MMMU-Pro.
- **Biết đúng sai bằng cách nào:** từ trước, em đã cho cả Qwen và Gemini làm *mọi* câu. Vì vậy với mỗi câu biết
  "nếu giữ thì Qwen đúng hay sai, nếu chuyển thì Gemini đúng hay sai". Đây là **mô phỏng lại**; khi chạy thật,
  câu bị chuyển thì Qwen không phải làm, nên mới tiết kiệm được token.
- **So với:** chuyển ngẫu nhiên cùng tỉ lệ, đối chứng môn + độ dài, và định tuyến lý tưởng (biết trước câu sai).
- **Thước đo:** AUROC = xác suất một câu sai bất kỳ bị chấm rủi ro cao hơn một câu đúng bất kỳ
  (0,5 là đoán bừa, 1 là hoàn hảo). Ngoài ra là độ chính xác khi chuyển 10/20/30% câu.
- Kế hoạch và mã phân tích **viết trước** khi có dữ liệu, chấm **một lần**.

**Nói thẳng nếu bị hỏi giới hạn:** bộ dò không "biết" câu sẽ sai, nó chỉ xếp hạng. Nó vẫn bỏ sót
(demo có câu Địa lý rủi ro 0,08 mà Qwen vẫn sai), và chỉ lấy lại khoảng 20% khoảng cách tới định tuyến lý tưởng.

## 0b. "Tốt đến đâu, đo bằng thang nào?" (cả Dò-trước và Dò-sau)
**Trả lời ngắn:** em đo bằng ba nhóm thước đo chuẩn, trên trọn cả hai benchmark. Dò-trước đạt AUROC 0,75 trên
VMMU và 0,72 trên MMMU-Pro; Dò-sau đạt 0,78 trên MMMU-Pro. Đoán bừa là 0,5, còn đối chứng theo môn và độ dài đề
chỉ khoảng 0,62–0,64.

| Bộ dò | Dữ liệu (kiểm định chéo 5 phần) | AUROC [KTC 95%] | đối chứng | APGR | CPT80 | chuyển 20%: bộ dò / ngẫu nhiên / lý tưởng |
|---|---|---|---|---|---|---|
| Dò-trước | VMMU, trọn 2.548 câu | 0,752 [0,733; 0,771] | 0,638 | 0,71 | 53% | 74,4 / 71,2 / 86,3% |
| Dò-trước | MMMU-Pro, trọn 1.730 câu | 0,721 [0,698; 0,743] | 0,622 | 0,65 | 65% | 63,1 / 61,1 / 75,7% |
| Dò-sau | MMMU-Pro, trọn 1.730 câu | 0,777 [0,756; 0,799] | 0,622 | 0,71 | 55% | 65,2 / 61,1 / 75,7% |
| Dò-sau | VMMU, 1.051 câu có lời giải | 0,721 [0,691; 0,753] | 0,571 | 0,66 | 63% | 59,5 / 56,0 / 68,0% |

Ba nhóm thước đo, nói bằng lời:
1. **Phát hiện câu sai: AUROC.** Lấy ngẫu nhiên một câu sai và một câu đúng, AUROC là xác suất bộ dò chấm câu
   sai rủi ro cao hơn. 0,5 là đoán bừa, 1 là hoàn hảo.
2. **Giữ lại câu chắc ăn: AURC** (Geifman & El-Yaniv 2017). Giữ dần các câu ít rủi ro nhất trước rồi tính tỉ lệ sai
   trung bình; càng nhỏ càng tốt.
3. **Định tuyến sang mô hình mạnh: APGR và CPT80** (RouteLLM, ICLR 2025).
   - APGR là trung bình phần khoảng cách Qwen→Gemini lấy lại được; ngẫu nhiên ≈ 0,55.
   - CPT80 là phải chuyển bao nhiêu % câu để lấy lại 80% khoảng cách; ngẫu nhiên = 80%.
   - Ngoài ra **ECE** đo xem xác suất có khớp tần suất sai thật không. Trên trọn benchmark ECE là 0,03–0,06, tức tốt.

Dò-trước và Dò-sau khác nhau ở đâu: **Dò-trước** rẻ, dùng ngay khi đọc đề, có tiết kiệm token (36% trên VMMU khi
chuyển 20%). **Dò-sau** chính xác hơn, nhưng phải chờ Qwen giải xong. Kết hợp hai tầng (mỗi tầng 15%) trên
MMMU-Pro giữ nguyên độ chính xác và bớt 16% token.

**Nói thẳng:** đây là phân tích thăm dò, không đăng ký trước. Ở điểm cắt 20% trên MMMU-Pro, độ dài suy nghĩ
(66,0%) còn nhỉnh hơn Dò-sau (65,2%), dù AUROC của nó thấp hơn nhiều (0,649). Lợi thế của bộ dò nằm ở thứ hạng
trên toàn dải, không phải ở mọi điểm cắt.

## 0c. "Sao chia benchmark ra nhiều phần, không giữ nguyên một khối để có giá trị trên một benchmark?"
**Trả lời ngắn:** em vẫn có số trên trọn benchmark (bảng ở câu 0b). Các phần con không thay benchmark; chúng là
cách dùng benchmark cho từng câu hỏi nghiên cứu mà không "học tủ" đề kiểm tra.

Bốn lý do chia:
1. **Bộ dò phải học từ câu có nhãn.** Chấm trên chính câu đã học là tự lừa. Vì vậy hoặc phải tách phần học và phần
   kiểm tra, hoặc dùng kiểm định chéo 5 phần như bảng trên.
2. **Mỗi câu hỏi cần loại câu khác nhau.** Thử "thuốc" chỉ có nghĩa trên câu *sai* (tập Câu sai, Cạn ngân sách).
   Thang biến thể cần mô tả do *người* viết, rất tốn công nên chỉ làm được 210 câu (tập Phát triển).
3. **Chi phí.** Suy nghĩ mất khoảng 1 phút/câu; chạy thang 5 biến thể trên cả VMMU tốn hơn 200 giờ GPU.
4. **Đăng ký trước cần một phần chưa ai chạm.** Đó là tập Kiểm tra (200 câu), MMMU-Pro giữ riêng (1.330 câu) và
   VMMU chưa dùng (1.497 câu). Mỗi phần chấm đúng một lần.

**Những gì đã chạy trên trọn benchmark:** Qwen và Gemini làm trọn 2.548 câu VMMU (66,2% / 91,2%) và 1.730 câu
MMMU-Pro (55,7% / 82,5%). Dò-trước có trọn cả hai, Dò-sau có trọn MMMU-Pro. Kết luận không đổi theo cách chia:
Dò-trước đạt 0,742 trên 1.455 câu chưa dùng và 0,752 trên trọn VMMU.

## 0d. "400 câu pilot là học rồi, khác gì huấn luyện? Sang đề mới có cần dữ liệu khởi động không?"
**Trả lời ngắn:** đúng, bộ dò là học có giám sát. "Không huấn luyện" nghĩa là không huấn luyện lại Qwen (8 tỉ tham số).
Bộ dò chỉ có 4.097 tham số, học trên CPU vài giây. Sang đề mới thì **cần khoảng 200 câu có nhãn** để khởi động.

Bằng chứng (Dò-sau, chấm trên MMMU-Pro):
- chỉ học trên VMMU: 0,639 (kém);
- 200 câu pilot: 0,733; 200 pilot + VMMU: 0,746; bản chính 400 pilot + VMMU: 0,756;
- tác tử tự thích nghi: 0,691 → 0,740 ở 200 câu, hội tụ khoảng 0,74–0,76.

Nhãn rẻ: cho Qwen làm 200 câu rồi so với đáp án có sẵn của đề (khoảng 3 giờ GPU, không cần người gán nhãn).
Không có đáp án thì Bản tự học dùng Gemini thay người chấm (79,9% so với ngẫu nhiên 74,4% ở ngân sách 30% trên
VMMU), nhưng đó là tác tử dùng tín hiệu hộp đen, không phải bộ dò trạng thái ẩn.

**Đừng nói** "bộ dò không cần học" hay "dùng ngay trên đề mới". Hãy nói: "không huấn luyện lại mô hình; bộ dò nhỏ
cần khoảng 200 câu có nhãn của đề mới".

## 0e. "Ở 20%, độ dài suy nghĩ cũng được 81%, vậy bộ dò để làm gì?"  ← DP 32–33
**Trả lời ngắn:** "Đúng, ở *một* điểm cắt bộ dò ngang hoặc thua tín hiệu hộp đen. Nếu chấp nhận chờ Qwen nghĩ xong thì độ dài suy nghĩ là lựa chọn rẻ và đủ tốt. Bộ dò chỉ đáng dùng ở chỗ hộp đen không làm được."

| Chuyển 20% | Kiểm tra (200 câu VMMU) | MMMU-Pro (1.330 câu) |
|---|---|---|
| ngẫu nhiên | 73,1% | 61,0% |
| độ dài suy nghĩ | 81,0% | 65,7% |
| xác suất đáp án (p_sau) | 81,5% | 65,0% |
| Dò-trước | 78,0% (bớt 35,6% token) | 62,9% (bớt 22,8% token) |
| Dò-sau | 81,0% | 63,8% |

1. **Biết sớm:** Dò-trước quyết định trước khi Qwen nghĩ, nên tiết kiệm token. Hộp đen phải chờ Qwen nghĩ xong.
2. **Xếp hạng toàn dải:** AUROC 0,756 so với 0,697. Trên tiếng Việt, Dò-sau chỉ cần chuyển 35% câu để lấy lại 80% khoảng
   cách, còn xác suất đáp án cần 59%.
3. **Xác suất đáng tin:** ECE 0,046 so với 0,352. Có thể đặt ngưỡng theo xác suất thay vì chỉ theo tỉ lệ.

**Trọng số và ngưỡng không chỉnh tay** (DP 33): trọng số học từ khoảng 200 câu có nhãn của đề mới, vài giây trên CPU; ngưỡng
lấy theo ngân sách từ phân bố điểm rủi ro, không cần nhãn (chuyển 20% trên 1.455 câu thì ngưỡng là 0,57).

## 0f. "Sao chỗ thì Qwen 66,25%, chỗ 68%, chỗ 81,5%?"
**Trả lời ngắn:** khác tập nên khác mẫu số (DP 7 và DP 28). Trọn VMMU là 66,25% (68,9% khi loại câu đáp án đáng ngờ);
tập Kiểm tra 68,0%; phần 1.455 câu chưa dùng 81,5%, vì câu khó đã được lấy vào tập Câu sai và Cạn ngân sách.
Mọi so sánh tác tử với Qwen đều làm **trên cùng một tập**.

## 1. "Hơn ngẫu nhiên có 2,6 điểm, ít quá?"
- Trên phần đề này Qwen đã đúng 81,5%, nên trần cải thiện thấp; ngẫu nhiên cũng chủ yếu chuyển câu Qwen đã làm đúng.
- Cách đọc đúng là **chi phí**: muốn đạt 86,9% bằng chọn ngẫu nhiên phải chuyển 39% câu; bộ dò chỉ cần 20%.
  Trong các câu bộ dò chuyển, Qwen sai 39% (mặt bằng 18%). *(Hai con số này là phân tích thêm sau kiểm định.)*
- Thừa nhận: Dò-trước chỉ lấy lại khoảng 20% khoảng cách tới định tuyến lý tưởng. Đó là trần của tín hiệu đo
  *trước khi* mô hình suy nghĩ; Dò-sau (sau khi trả lời) mạnh hơn: 0,824 trên tiếng Việt.

## 2. "Gemini đúng 95%, sao không dùng Gemini luôn?"
- Đúng — nếu được gửi mọi câu ra ngoài và không lo chi phí thì nên dùng Gemini.
- Tác tử dành cho khi phải chạy cục bộ (đề thi chưa công bố, dữ liệu học sinh), hoặc giới hạn chi phí/lượt gọi API.
  Ở 20% ngân sách: 81,5% → 86,9%, chi phí API khoảng 1/5 so với gửi hết.

## 3. "Vì sao không huấn luyện lại (fine-tune) mô hình?"
- Ngân sách tính toán (2×T4 miễn phí, ~1 phút/câu); một lượt VMMU ≈ 44 giờ GPU.
- Câu hỏi của đề tài là chẩn đoán và tự đánh giá *không huấn luyện lại mô hình*. Bộ dò vẫn phải **học**, nhưng chỉ là
  hồi quy logistic trên một vector (4.097 tham số, học trên CPU vài giây), so với 8 tỉ tham số của Qwen.
- Hạn chế này được ghi trong chương 6, là hướng phát triển.

## 4. "Kết quả này ứng dụng vào đâu?"
1. Hệ thống giải đề / gia sư lai cục bộ + đám mây: cùng độ chính xác, gọi API ít hơn khoảng một nửa so với chọn câu ngẫu nhiên.
2. Rà soát bộ đề: 34 câu VMMU có đáp án chuẩn sai đã xác nhận, ~3,9% câu đáng ngờ — gửi được cho tác giả VMMU.
3. Kết quả âm: bảo mô hình tự sửa/nghĩ lâu hơn không hơn chạy lại — tiết kiệm công cho người làm sau.

## 5. "Kế hoạch ban đầu thất bại, vậy đồ án còn gì?"
- Chẩn đoán vẫn là đóng góp: mô hình cần hình nhưng đọc hình kém (63,3% → 71,0% khi thay hình bằng mô tả, p = 0,023).
- Phần sửa lỗi bị bác bỏ có đối chứng, đăng ký trước — kết quả âm được báo cáo đầy đủ chứ không giấu.
- Hướng mới đạt cả ba lần kiểm: MMMU-Pro (đăng ký trước), mô hình 4B, và 1.455 câu VMMU chưa dùng.

## 6. "Cổng kiểm tra bị lỗi hai lần là sao?"
- Lỗi do mã chế độ chỉ đọc đề: token tại vị trí đo khác với lúc học bộ dò. Cổng 30 câu chặn lại trước khi chạy hết,
  không có dữ liệu kiểm tra nào bị nhìn trước. Cả hai lần sửa đổi được ghi vào kế hoạch đăng ký trước, kể cả chẩn đoán sai lần đầu.

## 7. "ECE 0,206 nghĩa là xác suất không dùng được?"
- Bộ dò xếp hạng tốt (AUROC 0,742) nhưng đánh giá rủi ro cao hơn thực tế trên phần đề dễ này.
  Vì vậy tác tử chọn ngưỡng theo tỉ lệ ngân sách, không theo xác suất tuyệt đối. Hiệu chỉnh lại cần nhãn tiếng Việt.

## 8. "Chọn mô hình 8B có phải sai lầm?"
- Mô hình lớn hơn sẽ nâng mức nền, nhưng các nghiên cứu cho thấy tự sửa lỗi không cứu được kể cả GPT-4
  (Huang và cs., ICLR 2024). Bộ dò lặp lại trên 4B (0,792), nên kết luận không phụ thuộc kích thước.

## 9. Câu em cần tự trả lời trung thực (không có đáp án mẫu)
- Em đã dùng công cụ AI vào những phần nào (viết mã, viết văn, phân tích)? Phần nào em tự làm và tự giải thích được?
- Em giải thích được AUROC, bootstrap, hiệu chỉnh Holm, đăng ký trước bằng lời của mình chưa?

## Demo (không cần GPU, không cần mạng)
Demo **phát lại** kết quả đã chạy: đáp án của Qwen và Gemini có sẵn từ trước, rủi ro tính từ trạng thái đã lưu.
Nói rõ điều này khi trình bày.
```bash
conda activate vmmu-thesis
cd ~/vmmu-thesis/ViEGA                         # bắt buộc: script nằm trong ViEGA/scripts

python scripts/demo_viega.py                   # tóm tắt ở 20% + 3 ví dụ (chuyển đúng, giữ đúng, bỏ sót)
python scripts/demo_viega.py --budget 0.1      # đổi ngân sách
python scripts/demo_viega.py --budget 0.3

# từng bước cho một câu, lưu ảnh đề để mở ra xem
python scripts/demo_viega.py IQTest_0151_test_003_question_7_page_7_key_B_vqa.png --save-image /tmp/cau_chuyen.png
python scripts/demo_viega.py IQTest_0184_test_004_question_4_page_4_key_A_vqa.png --save-image /tmp/cau_giu.png
python scripts/demo_viega.py Geography_0097_test_029_question_41_page_24_key_A_vqa.png
```
