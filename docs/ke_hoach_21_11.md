# Kế hoạch hoàn thiện khóa luận sau buổi bảo vệ thử

Viết ngày 21/11/2026. Nguyên tắc chung: chờ mọi thí nghiệm chạy xong rồi mới viết lại khóa luận và làm lại slide. Không con số nào vào khóa luận nếu không có trong tệp kết quả. Phân tích nào chưa đăng ký trước thì ghi là khám phá.

## 1. Hiện trạng

- Khóa luận bản 19/11: 5 chương, 61 trang, 20 hình TikZ dùng chung với slide; slide 22 trang chính và 15 trang dự phòng. Bản này chỉ là bản nháp trung gian, sẽ được viết lại ở bước 5.
- Self-consistency theo `docs/plan_sc_19_11.md` (đã băm trước khi sinh lời giải):

| Mục tiêu | Cần | Đã có | Còn thiếu |
|---|---|---|---|
| SC2 trên 917 câu | 917 | 535 (417 VMMU + 118 EXAMS-V) | 382 |
| SC3 trên 917 câu | 917 | 0 | 917 |
| SC4, SC5 trên 200 câu đầu thứ tự | 400 | 0 | 400 |
| Tổng | | | 1.699 lời giải |

- Hai kernel đang chạy song song từ 21/11, mỗi kernel tối đa 11,3 giờ: `vmmu-mm-sc19a` (382 SC2 rồi SC3 phần đuôi thứ tự), `vmmu-mm-sc19b` (SC3 600 câu đầu, rồi SC4, SC5 trên 200 câu). Kịch bản `scripts/kaggle_wait_sc19_21_11.sh` chạy nền, tự tải và gộp vào `results/thesis/runs/E22/thinking/SC<k>/predictions_sc19_<tag>.jsonl`, ghi nhật ký ở `results/thesis/viega/chain_sc19_21_11.log`.
- Tốc độ đo ở đợt 19/11: khoảng 95 giây mỗi lời giải trên 2 GPU T4, nên đợt này dự kiến được khoảng 850 lời giải.

## 2. Thí nghiệm còn lại

### 2.1 Hoàn tất self-consistency

| Đợt | Thời điểm | Việc | Hạn mức |
|---|---|---|---|
| 1 | 21/11, đang chạy | hai kernel ở trên | khoảng 22,6 giờ |
| 2 | sau khi đợt 1 xong, nếu bạn xác nhận trên web Kaggle còn ít nhất 7 giờ | một kernel, giới hạn 6,5 giờ, phần còn thiếu theo cùng thứ tự | khoảng 7 giờ |
| 3 | sau khi hạn mức tuần mới hồi | hai kernel song song cho phần còn lại | khoảng 12–16 giờ |

- Mỗi đợt dùng lại `python scripts/make_kaggle_mm_14_11.py sc19a sc19b`; trình tạo tự bỏ những câu đã có lời giải. Câu lệnh, mô hình, hạt ngẫu nhiên và cấu hình máy chủ giữ nguyên.
- Cổng chất lượng: 30 câu đầu của mỗi k phải đọc được đáp án ở ít nhất 80% số câu, nếu không kernel tự dừng.
- Kiểm tra sau mỗi đợt: số lời giải mỗi k, không trùng câu, tỉ lệ đọc được đáp án, phân bố số token, tỉ lệ chạm trần 12.000 token so với lời giải được chấm.
- Nếu tới hạn chót của khóa luận mà vẫn thiếu, báo cáo đúng số câu thực có cho từng k và ghi lại ở `docs/plan_sc_19_11_lech.md`.
- Dự kiến xong toàn bộ: khoảng 28–30/11.

### 2.2 Chấm self-consistency trên 917 câu

Viết `scripts/score_sc_19_11.py` đúng theo kế hoạch đã băm, chạy một lần khi đủ dữ liệu:
- AUROC theo k: k = 2 và 3 trên 917 câu; k = 2 đến 5 trên 200 câu; tách VMMU và EXAMS-V; khoảng tin cậy 95% lấy mẫu lại theo đề với VMMU và theo câu với EXAMS-V, 4.000 lần.
- Điểm so sánh: tác tử 1.0 đã lưu trong `results/thesis/viega/final_bench_v1_0_scores.npz`, giới hạn đúng các câu Chấm; nhãn bản 1.0.
- Chi phí theo số lời giải và theo thời gian đo được.
- Bảng ra: `results/thesis/tables/viega/sc_19_11.md`.

### 2.3 Câu hỏi "tác tử hay chỉ là định tuyến theo ngưỡng"

Cần bạn chọn trước khi dữ liệu SC mới được chấm, vì nếu chọn hướng 2 thì kế hoạch phân tích phải được băm trước.

Hướng 1, nên làm trong mọi trường hợp, không tốn GPU:
- Lý thuyết: quy tắc tối ưu khi có xác suất đã hiệu chỉnh và chi phí là một ngưỡng, theo định lý của Chow (1970). Vì vậy việc có ngưỡng không phân biệt được tác tử với bộ định tuyến; điều phân biệt là ngưỡng được suy ra từ đâu.
- Thí nghiệm A, cùng chi phí: tác tử suy ngưỡng từ chi phí, không dùng nhãn để dò, so với bộ định tuyến có ngưỡng dò trên nhãn.
- Thí nghiệm B, đổi chi phí: bộ định tuyến dò ở chi phí cũ, đem dùng ở chi phí mới; so với tác tử và với bộ định tuyến được dò lại.
- Kết quả sơ bộ ngày 21/11 trên 1.612 câu của bộ chuẩn 1.0, chỉ là khám phá: A cho chênh lệch trong ±0,005 lợi ích; B cho tác tử hơn bộ định tuyến cũ từ 0,018 đến 0,044, ngang bộ định tuyến được dò lại. Sẽ viết thành `scripts/agent_vs_rules_21_11.py` với hạt cố định, lưu bảng vào `results/thesis/tables/viega/agent_vs_rules_21_11.md`.
- Đã thấy một kết quả âm cần nói rõ: cho tác tử tự quyết có đọc lại hay không thì chính sách tốt nhất gần như không bao giờ đọc lại.

Hướng 2, mở rộng: thang leo thang ưu tiên chạy tại chỗ. Bản nháp đăng ký trước ở Phụ lục A. Dùng lời giải SC đang được sinh, không cần thêm GPU.

Hướng 3: bỏ chữ "tác tử", đổi tên đề tài.

Khuyến nghị: hướng 1, kèm hướng 2 nếu bạn muốn có quyết định nhiều bước để trả lời hội đồng. Dù chọn gì, kết quả được báo cáo đúng như đo được, kể cả khi tác tử không hơn quy tắc.

## 3. Những việc cần bạn quyết định hoặc cung cấp

1. Chọn hướng ở mục 2.3, trước khi đợt 1 chấm xong.
2. Ngày bảo vệ chính thức, để chốt lịch ở mục 7.
3. Một đoạn văn bạn tự viết, khoảng 1–2 trang, chẳng hạn báo cáo môn học hoặc báo cáo tiến độ, để skill `academic-humanizer` khớp giọng văn khóa luận với giọng của bạn.
4. Xác nhận hạn mức Kaggle còn lại trên web sau đợt 1, trước khi chạy đợt 2.
5. Hỏi khoa về việc đổi tên đề tài; nếu khoa không cho đổi, giữ tên cũ và phần chẩn đoán chỉ là một mục nhỏ.
6. Tự kiểm lại các câu đã được sửa nhãn và điền hai mục `\todo` ở phụ lục khai báo AI.

## 4. Bộ skill dùng cho bước viết và thiết kế

Đã tải về, đọc nội dung, rà tệp chạy được (không gọi mạng, không cần khóa API) rồi cài vào `/home/host/vmmu-thesis/.claude/skills/`. Nguồn và phiên bản ghi ở `NGUON_SKILL_NGOAI.md`.

| Skill | Nguồn, số sao GitHub ngày 21/11 | Dùng ở bước |
|---|---|---|
| research-paper-writing | Master-cai, 8,5 nghìn sao, ghi chú viết bài ML của Peng Sida | dựng câu chuyện, dàn ý ngược từng chương, bản đồ luận điểm–bằng chứng, tự phản biện năm chiều |
| scientific-writing | K-Dense-AI, 57,9 nghìn sao | sổ luận điểm và nguồn số liệu, kiểm tra nhất quán; tham khảo chuẩn báo cáo mô hình dự đoán TRIPOD+AI |
| academic-humanizer | AIScientists-Dev, 5,7 nghìn sao | soát và sửa lối viết máy trong văn học thuật, giữ nguyên số và trích dẫn, khớp giọng tác giả; không dùng để né khai báo AI |
| humanizer | blader, 71,7 nghìn sao | lượt soát cuối các dấu hiệu văn máy chung |
| peer-review | K-Dense-AI | phản biện có căn cứ: luận điểm–bằng chứng, phương pháp, thống kê, hình và bảng |
| tikz-figure-code | 0xE1337 | viết TikZ theo cấu trúc thay vì tọa độ tay; công cụ kiểm tra chồng lấn trên PDF |
| thesis-figure-skill | 0xE1337 | triết lý thiết kế hình, khung mẫu, danh sách soát bằng mắt |
| scientific-visualization | K-Dense-AI | mã hóa số liệu trung thực, khoảng tin cậy, tiếp cận cho người mù màu |
| beamer | Noi1r, 381 sao | quy trình làm slide beamer: lập kế hoạch, review, audit, pedagogy, devils-advocate, visual-check, kiểm tra thời lượng |

Ba skill tự tạo trước đó giữ vai trò quy tắc riêng của dự án và đã được nối với các skill trên. Những chỗ ghi đè có chủ đích:
- Biên dịch bằng pdflatex với gói vietnam. Skill `beamer` đòi XeLaTeX; sẽ thử XeLaTeX với fontspec cho slide, chỉ dùng nếu dấu tiếng Việt hiển thị đúng.
- Không in đậm hay in nghiêng để nhấn mạnh, không ngoặc đơn trong văn, không mốc thời gian, theo góp ý của hội đồng.
- Tên trường là Trường Đại học Công nghệ, ĐHQGHN.
- Bỏ các quy tắc chỉ dành cho chữ Trung trong hai skill về TikZ.

Không cài: skill `scientific-slides` và `scientific-schematics` của K-Dense, vì sinh hình bằng mô hình ảnh qua API ngoài; các bộ viết khóa luận ít sao hoặc không rõ giấy phép.

## 5. Viết lại khóa luận, sau khi đủ dữ liệu

### 5.1 Trình tự cho mỗi chương

1. Dàn ý ngược của bản hiện tại: câu chủ đề mỗi đoạn, nối với luận điểm chính của chương; bỏ đoạn nào không nối được.
2. Bản đồ luận điểm–bằng chứng: mỗi con số trỏ tới một tệp trong `results/`. Mở rộng công cụ đối chiếu số hiện có thành `scripts/kiem_so_lieu.py`: đọc mọi số trong `.tex`, so với một tệp nguồn `results/thesis/so_lieu_khoa_luan.json` được sinh từ các bảng kết quả.
3. Viết lại theo hướng dẫn từng phần của `research-paper-writing`.
4. `academic-humanizer`: soát, sửa, ghi nhật ký thay đổi; khớp giọng với đoạn văn bạn cung cấp.
5. `humanizer` rồi công cụ `kiem_van_phong.py`.
6. `peer-review` và bảng tự phản biện năm chiều; sửa mọi rủi ro lớn.

### 5.2 Thay đổi nội dung theo chương

- Chương 1: luận điểm chính một câu; ba câu hỏi nghiên cứu; đóng góp ghi bằng kết quả cụ thể; định nghĩa ngắn "tác tử tự đánh giá".
- Chương 2: thêm quy tắc quyết định tối ưu với tùy chọn từ chối (Chow, 1970); khung siêu nhận thức gồm giám sát và điều khiển (Nelson và Narens, 1990) để định nghĩa "tự đánh giá"; nếu chọn hướng 2, thêm giá trị thông tin và quyết định tuần tự. Giữ khoảng 9 trang.
- Chương 3: vẽ lại kiến trúc với đường bao tác tử, Qwen nằm trong tác tử ở tầng giải bài, tầng giám sát là các công cụ tự đánh giá, tầng điều khiển là chính sách; Gemini và người nằm ngoài. Mục "vì sao là tác tử" viết lại theo định lý Chow và thiết kế thí nghiệm A, B. Nếu chọn hướng 2, thêm mục thang leo thang.
- Chương 4: thay mục self-consistency bằng kết quả 917 câu; thêm thí nghiệm A, B; nếu chọn hướng 2, thêm kết quả thang leo thang; cập nhật mục so với quy tắc; bổ sung các mục báo cáo theo tinh thần TRIPOD+AI ở phần thiết lập: nguồn dữ liệu, dữ liệu thiếu, cách đánh giá độ khớp.
- Chương 5: cập nhật kết luận, hạn chế, hướng phát triển.
- Tài liệu mới: Chow 1970 (IEEE Transactions on Information Theory), Nelson và Narens 1990 (Psychology of Learning and Motivation). Kiểm tra DOI và trang trước khi thêm.

### 5.3 Hình

- Viết lại toàn bộ 8 sơ đồ theo `tikz-figure-code`: định vị tương đối, nối theo anchor, khung bằng `fit`, nhịp khoảng cách khai báo một chỗ, mũi tên chuẩn. Chạy công cụ kiểm tra chồng lấn trên PDF và soát bằng mắt theo `visual-review-checklist.md`.
- Soát 12 biểu đồ theo `scientific-visualization`: cột bắt đầu từ 0, ghi rõ khoảng tin cậy và số câu, cùng thang khi so sánh giữa các ô.
- Hình mới: kiến trúc có đường bao tác tử; AUROC theo k của self-consistency cạnh tác tử; thí nghiệm đổi chi phí; nếu chọn hướng 2, sơ đồ thang leo thang và đường lợi ích theo chi phí.

### 5.4 Kiểm tra cuối

- Khoảng 60–62 trang, không dòng mồ côi đầu trang, hình cách lần nhắc đầu không quá một trang.
- Không lỗi biên dịch, không tham chiếu treo; đối chiếu số tự động không còn sai lệch.
- Công cụ văn phong: 0 lỗi nặng.
- Đóng gói zip Overleaf mới, thử giải nén và biên dịch lại từ đầu.

## 6. Làm lại slide, sau khi khóa luận chốt

1. Skill `beamer`, hành động lập kế hoạch: mục tiêu từng slide, thời lượng 12–15 phút, khoảng 20 slide chính; duyệt dàn ý với bạn trước khi viết.
2. Thiết kế: 16:9, thử cỡ 10pt; chữ không nhỏ hơn \scriptsize; tối đa hai khối màu mỗi slide; mỗi slide một hình hoặc một công thức; trang tài liệu tham khảo; slide dự phòng sau `\appendix`.
3. Hình dùng chung với khóa luận, có bản riêng cho slide khi cần cỡ chữ lớn hơn.
4. Lần lượt chạy các hành động `review`, `audit`, `pedagogy`, `devils-advocate` (đóng vai hội đồng), `visual-check`, `validate` với thời lượng.
5. Viết lại `KICH_BAN_BAO_VE.md`, gồm bảng câu hỏi khó do bước `devils-advocate` sinh ra, kèm câu hỏi về tác tử và định tuyến.

## 7. Lịch dự kiến

Chốt lại khi biết ngày bảo vệ.

| Ngày | Việc |
|---|---|
| 21–22/11 | đợt 1 Kaggle; viết `score_sc_19_11.py` và `agent_vs_rules_21_11.py`; nếu chọn hướng 2, băm kế hoạch ở Phụ lục A |
| 22/11 | đợt 2 Kaggle, nếu còn hạn mức |
| đầu tuần hạn mức mới | đợt 3 Kaggle |
| khoảng 29/11 | đủ dữ liệu; chấm một lần; các phân tích ở mục 2 |
| 30/11–3/12 | viết lại khóa luận theo mục 5 |
| 4–5/12 | slide và kịch bản theo mục 6 |
| 6/12 | soát cuối, đóng gói |

## 8. Rủi ro

- Kernel lỗi hoặc treo: cổng chất lượng dừng sớm; kịch bản chờ ghi trạng thái; chạy lại từ câu còn thiếu.
- Thiếu hạn mức: báo cáo đúng số câu thực có cho từng k.
- Tác tử không hơn quy tắc: báo cáo đúng như vậy, và đặt giá trị của tác tử ở việc tự suy ngưỡng từ chi phí; nếu cả thí nghiệm B cũng không ủng hộ thì chuyển sang hướng 3.
- Skill ngoài viết cho tiếng Anh hoặc tiếng Trung: chỉ lấy nguyên tắc, quy tắc của khóa luận được ưu tiên.
- Quá số trang: rút gọn phần khảo sát lỗi và các mục khám phá trước, không cắt phần lý thuyết.

## Phụ lục A. Bản nháp đăng ký trước cho thang leo thang ưu tiên chạy tại chỗ

Chỉ băm nếu bạn chọn hướng 2, và phải băm trước khi lời giải SC mới được chấm.

- Câu hỏi: một tác tử chọn hành động theo giá trị thông tin có lợi ích cao hơn chuỗi quy tắc có ngưỡng được dò kỹ không, khi việc gửi đề ra ngoài có thêm một chi phí riêng tư?
- Dữ liệu: 917 câu Chấm, nhãn bản 1.0; học chéo 5 phần theo đề như ở phần kiểm tra năm mô hình.
- Hành động sau khi Qwen trả lời: giữ; giải lại một lần tại chỗ, với chi phí một lời giải, quan sát được việc hai đáp án có khớp không; gọi Gemini, với chi phí lượt gọi cộng chi phí riêng tư; từ chối, với chi phí cố định.
- Tác tử: niềm tin là xác suất sai của tác tử 1.0; giá trị của việc giải lại ước lượng từ 200 câu gần nhất trong phần học của mỗi lượt; chọn hành động có lợi ích kỳ vọng lớn nhất; không dò ngưỡng trên nhãn.
- Đối chứng: chuỗi quy tắc hai ngưỡng gồm giữ, giải lại và gọi Gemini, với ngưỡng dò trên phần học để tối đa lợi ích; quy tắc một ngưỡng không giải lại; tác tử 1.0 không giải lại.
- Lưới chi phí: lượt gọi 0,05, 0,1, 0,2; chi phí riêng tư 0, 0,1, 0,3; giải lại 0,02, 0,05; từ chối 0,5. Đơn vị là giá trị của một câu đúng.
- Giả thuyết: tác tử không kém chuỗi quy tắc tốt nhất quá 0,005 lợi ích ở mọi ô của lưới; khi chi phí riêng tư dương, tác tử gọi Gemini ít hơn tác tử 1.0 không giải lại, ở cùng độ chính xác trong biên 0,5 điểm.
- Kiểm định: khoảng tin cậy 95% bootstrap theo đề, 2.000 lần; hiệu chỉnh Holm trên các ô của lưới.
- Báo cáo kèm theo: đường độ chính xác theo số lượt gọi Gemini; số lần giải lại; mọi kết quả, kể cả khi không đạt.

## Cập nhật 22/11
- Dữ liệu đủ: SC2 và SC3 có đủ 917 câu, không trùng, đọc được đáp án 99,9–100%. Hạn mức GPU tuần này đã hết; các bước còn lại không cần GPU.
- Chọn hướng 1 kèm hướng 2. Kế hoạch đăng ký trước của hướng 2: `docs/plan_thang_22_11.md`, SHA-256 c2fe9dbb…, băm trước khi ghép lời giải mới với nhãn.
- Kết quả 22/11, chấm một lần:
  - Self-consistency trên 917 câu (`results/thesis/tables/viega/sc_19_11.md`): tác tử 0,813 so với 0,678 khi k = 2 và 0,739 khi k = 3; hiệu +0,134 [+0,097; +0,172] và +0,074 [+0,031; +0,112].
  - Tác tử leo thang (`ladder_22_11.md`), đăng ký trước: GT1 không đạt, hiệu −0,0029 với cận dưới −0,0056 và p = 0,094; GT2 không đạt sau Holm, giảm 1,0 điểm lượt gọi với độ chính xác +0,4 điểm và p = 0,041. Thiếu sót thiết kế cần ghi rõ: c_g và c_p chỉ vào lợi ích dưới dạng tổng, nên 18 ô trùng nhau một phần.
  - Đổi chi phí (`agent_vs_rules_21_11.md`), khám phá: ở cùng chi phí hiệu nằm trong ±0,004; khi đổi chi phí, tác tử hơn bộ định tuyến cũ 0,018–0,044, khoảng tin cậy trên 0.
