# Chuẩn bị hỏi đáp — báo cáo tiến độ 22/10/2026

Mỗi câu: trả lời ngắn trước (1–2 câu), số liệu để đỡ sau. Mọi con số dưới đây có trong slide hoặc `results/thesis/tables/viega/`.

## 0g. "Kết quả chỉ hơn vài %, vậy làm ra để làm gì, ai cần?"  ← câu trăn trở nhất, slide 49
**Trả lời ngắn:** "Nếu mục tiêu là tăng độ chính xác thật nhiều thì đây không phải giải pháp đó; em cũng đã chứng minh
tự sửa lỗi không hiệu quả. Bài toán em giải là **biết sớm khi nào mô hình nhỏ chạy tại chỗ không đáng tin**, để chỉ gửi những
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

## 0h. "Đã chẩn đoán rồi dùng đúng tool cho câu sai, sao kết quả không dương?"  ← slide 24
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

## 0i. "Sao chỉ chạy 65 câu? Đủ để bác bỏ không? Câu nào được chọn?"  ← slide 23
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
Không có đáp án thì ViEGA-Tự học dùng Gemini thay người chấm (79,9% so với ngẫu nhiên 74,4% ở ngân sách 30% trên
VMMU), nhưng đó là tác tử dùng tín hiệu hộp đen, không phải bộ dò trạng thái ẩn.

**Đừng nói** "bộ dò không cần học" hay "dùng ngay trên đề mới". Hãy nói: "không huấn luyện lại mô hình; bộ dò nhỏ
cần khoảng 200 câu có nhãn của đề mới".

## 0e. "Ở 20%, độ dài suy nghĩ cũng được 81%, vậy bộ dò để làm gì?"  ← slide 39–40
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

**Trọng số và ngưỡng không chỉnh tay** (slide 40): trọng số học từ khoảng 200 câu có nhãn của đề mới, vài giây trên CPU; ngưỡng
lấy theo ngân sách từ phân bố điểm rủi ro, không cần nhãn (chuyển 20% trên 1.455 câu thì ngưỡng là 0,57).

## 0f. "Sao chỗ thì Qwen 66,25%, chỗ 68%, chỗ 81,5%?"
**Trả lời ngắn:** khác tập nên khác mẫu số (slide 9 và 34). Trọn VMMU là 66,25% (68,9% khi loại câu đáp án đáng ngờ);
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
- ViEGA dành cho khi phải chạy cục bộ (đề thi chưa công bố, dữ liệu học sinh), hoặc giới hạn chi phí/lượt gọi API.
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
