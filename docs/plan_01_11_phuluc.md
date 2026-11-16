# Phụ lục kế hoạch 01/11 (31/10/2026, sau khi chấm thí nghiệm 1)

`docs/plan_01_11.md` đã khóa lúc 17:30 và không sửa. Phụ lục này ghi các thay đổi cho những phần **chưa chấm**, theo yêu cầu của người làm khóa luận: nghiêm ngặt về rò rỉ, đối chứng có ý nghĩa, bám tên đề tài.

Tên đề tài: *Nghiên cứu chẩn đoán lỗi và xây dựng tác tử tự đánh giá độ tin cậy cho mô hình suy luận đa phương thức trên đề thi tiếng Việt và tiếng Anh.*

## 1. Soát rò rỉ
Không trùng mã câu giữa phần học và phần chấm; không có ảnh trùng hệt nhau trong 2.690 câu. Bộ nhớ tác tử không chứa câu của tập phát lại. Thí nghiệm 1 trên MMMU-Pro không bị ảnh hưởng bởi các vấn đề dưới đây.

| Vấn đề tìm thấy | Mức ảnh hưởng | Xử lý |
|---|---|---|
| VMMU Kiểm tra cùng đề với phần học: 145/200 câu cùng đề với Cạn ngân sách, 75/200 với Phát triển, 33 câu cùng trang | Học lại sau khi bỏ 335 câu cùng đề: Dò-sau 0,824 → 0,799; Dò-trước + entropy 0,787 → 0,784. Hiệu từ −0,037 còn −0,015 | Số 0,824 phải kèm chú thích và số 0,799. Từ nay mọi phép trên VMMU học loại trừ câu cùng đề |
| Bộ dò của tác tử học trên Câu sai, trùng 18 câu với VMMU trong E11 | Chỉ ảnh hưởng phát lại | Bỏ 18 câu này khỏi phần chấm phát lại |
| Kiểm định chéo dữ liệu phát triển chia ngẫu nhiên, không theo đề | Chia theo đề: Dò-sau 0,777 giữ nguyên; Dò-trước + entropy 0,761 → 0,752 | Ghi nhận, các số phát triển trước đây hơi lạc quan |
| MMMU val trùng MMMU-Pro 577/847 câu | Đã biết | Bỏ câu trùng phần học khi áp nguyên |
| MMMU-Pro không có mã đề hay mã sách | Không kiểm được cùng nguồn | Giới hạn, ghi vào khóa luận |

**Đính chính mục 10:** E11 sinh bằng Q4_K_M trên Kaggle (nhiệt độ 0,6), không phải F16.

## 2. Đối chứng thêm vào mã chấm chưa chạy

| Thí nghiệm | Đối chứng | Trả lời câu hỏi |
|---|---|---|
| Lặp lại trên E11 | Tín hiệu của lời giải cũ cùng câu đoán lời giải mới sai | Tín hiệu đọc lời giải này, hay chỉ đọc độ khó của câu? |
| Mọi thí nghiệm | Xáo nhãn phần học | Quy trình có sinh tín hiệu giả không? Phải gần 0,5 |
| Mọi thí nghiệm | Chỉ số token | Entropy có thêm gì ngoài độ dài? |
| Phát lại tác tử | Hạn token cùng số lượt gọi | Điểm kiểm có hơn một luật đơn giản không? |
| Câu mới | Dò-sau, Dò-trước và chuyển 25% (Gemini đã lưu) | So cùng câu, cùng cách học |

## 3. Đổi thí nghiệm theo tên đề tài
A-OKVQA là câu hỏi về ảnh đời thường, **không phải đề thi**, nên **không chạy đêm nay**. Thay vào đó là thí nghiệm 4 của kế hoạch, đã mở vì giả thuyết không kém đạt: đề thi tiếng Việt mới.

- **Dữ liệu:** 749 câu VMMU chưa dùng, sha256(mã) lẻ, 288 đề. Sinh mới bằng `vmmu-e12`, cùng thiết lập E11, dừng ở 11 giờ. Thứ tự xáo trộn nên phần có được là mẫu ngẫu nhiên. Sau đó đọc lại bằng `extract_states.py`, khoảng 1,5 giờ.
- **Chấm một lần:** `scripts/score_fresh_01_11.py --run`. Chia 5 phần theo đề; mỗi phần được chấm bằng mô hình học trên phần thử + Phát triển + Cạn ngân sách, trừ mọi câu cùng đề. Không dùng nhãn câu mới để học.
- **Giả thuyết:** AUROC(Dò-trước + entropy) − AUROC(Dò-sau) > −0,03, một phía, α = 0,05.
- **Công suất (ước tính thô):** đủ 749 câu, nếu tỉ lệ sai khoảng 18,5%: 53% nếu hiệu thật 0; 17% nếu −0,015. Với khoảng 550 câu sau 11 giờ: 41% và 14%. **Công suất thấp**, nên kỳ vọng chính là thu hẹp ước lượng cho tiếng Việt chứ chưa chắc có kết luận đạt.
- **Giới hạn:** phần câu chưa dùng dễ hơn toàn bộ VMMU (81,5% đúng so với 66,25%), nên kết quả không đại diện cho câu khó.

MMMU val vẫn đúng đề tài (đề thi đại học tiếng Anh), giữ làm bước sau, cần Modal ≈ 16 đô.

## 4. Liên hệ với tên đề tài

| Phần tên đề tài | Thí nghiệm |
|---|---|
| Chẩn đoán lỗi | `explore_diagnosis_link_31_10.py`: tín hiệu bắt được loại lỗi nào |
| Tác tử | Phát lại trên E11 với điểm kiểm |
| Tự đánh giá độ tin cậy | Thí nghiệm 1, lặp lại trên E11 |
| Đề thi tiếng Việt | Câu mới VMMU |
| Đề thi tiếng Anh | MMMU-Pro giữ riêng, MMMU val về sau |

## 5. Kết quả thí nghiệm 2 (01/11, chấm một lần, `results/thesis/tables/viega/prereg_01_11_e11.md`)
- Cổng Kaggle: Pearson 0,9996, lệch 0,006; 1.126/1.126 lời giải, 0 lỗi, khoảng 4,4 giờ (ước trước đó 2,5–3,5 giờ).
- Đối chứng xáo nhãn một lần cho 0,572 trên MMMU-Pro, cao hơn mong đợi. Lặp 30 lần: trung bình 0,499, độ lệch chuẩn 0,083, phân vị 2,5–97,5 là 0,379–0,646. Vậy 0,572 nằm trong dao động ngẫu nhiên; độ dao động lớn do chỉ một vài đặc trưng chi phối.
- Theo mục 8 của kế hoạch, tác tử giữ nguyên vì lợi ích không tăng với KTC trên 0 ở cả hai bộ.

## 6. Kết quả kiểm tra tiếng Việt trên câu mới (01/11, chấm một lần, `results/thesis/tables/viega/prereg_01_11_fresh.md`)
- Dữ liệu: 720/749 câu, 282 đề, chạy hết hạn 11 giờ; Qwen đúng 75,8%. Cổng Kaggle: Pearson 0,9996, lệch 0,006; đọc lại 720/720, khoảng 2 giờ.
- **Giả thuyết không đạt:** Dò-trước + entropy 0,758, Dò-sau 0,763, hiệu −0,005 [−0,037; +0,027], p = 0,0615 so với α 0,05. Ước lượng điểm nằm trong biên 0,03 nhưng khoảng tin cậy vượt biên, nên chưa kết luận được là không kém và cũng không có bằng chứng là kém hơn.
- Kiểm tra sau, không đổi kết luận (`prereg_01_11_fresh_controls.md`): lấy mẫu lại theo đề cho [−0,032; +0,031], tỉ lệ hiệu ≤ −0,03 là 0,036. Khoảng này không nới rộng và chênh với 0,0615 chủ yếu thuộc dao động lấy mẫu lại quanh ngưỡng. Không dùng 0,036 để đổi kết quả thành đạt, vì cách tính này chọn sau khi đã biết kết quả.
- Đối chứng xáo nhãn một lần 0,582, cao hơn mong đợi. Lặp 30 lần: trung bình 0,493, độ lệch chuẩn 0,049, phân vị 2,5–97,5 là 0,409–0,590. Vậy 0,582 nằm trong dao động ngẫu nhiên.
- Chuyển 25% ở 1.024 so với trước khi nghĩ: +0,000 [−0,014; +0,014], tốn 63,3% so với 58,7% token. Điểm kiểm 1.024 lại không có lợi.

## 7. Thăm dò mô hình nhẹ có học (01/11, không đăng ký trước, `results/thesis/tables/viega/light_model_01_11.md`)
Tiêu chí ghi trước khi chạy: hơn Dò-sau ít nhất +0,02 AUROC trên cả MMMU-Pro và VMMU, khoảng tin cậy theo đề trên 0 ở cả hai. Các tập giữ riêng đã chấm nên ở đây chỉ là dữ liệu phát triển. 748 câu VMMU chưa dùng (sha256 chẵn) không bị nạp.
- **Không đạt, bỏ hướng này.** Tốt nhất: 40 trạng thái +0,011 [−0,003; +0,025] trên MMMU-Pro, −0,010 [−0,026; +0,005] trên VMMU; một trạng thái −0,002 và +0,004. Chỉ thử một cấu hình, không tinh chỉnh, và không có attention trên mọi token như Gnosis nên chưa loại trừ được cách đó.
- **Cùng câu, hai lời giải, một đúng một sai (171 cặp):** Dò-sau chỉ đúng lời giải sai 0,632 [0,556; 0,702]; đối chứng Dò-trước 0,485 [0,409; 0,561]. Tín hiệu đọc được lời giải cụ thể ở mức yếu, không chỉ đọc độ khó câu hỏi.
- **Đường học:** Dò-sau từ khoảng 1.160 đến 3.628 dòng tăng +0,014 trên MMMU-Pro, +0,051 trên VMMU, đạt tiêu chí thiếu dữ liệu. Nhưng khi đo riêng các câu không có câu gần giống (cosin < 0,90, ngưỡng chọn sau) phần tăng trên câu mới còn +0,018 và trên Kiểm tra còn +0,003. Độ chính xác chuyển 25% của Dò-sau trên câu mới không đổi (0,860).
- Học đủ dữ liệu, trên câu mới: Dò-trước + entropy − Dò-sau = −0,034 [−0,062; −0,005]. Số thăm dò, không thay kết quả đã chấm ở mục 6.

## 8. Bằng chứng, lớp và kinh nghiệm (01/11, thăm dò, `results/thesis/tables/viega/evidence_layers_01_11.md`)
- **Trang trắng:** khoảng cách trạng thái thật–trắng bằng 2,2–3,4 lần khoảng cách giữa hai câu ngay từ lớp 6. AUROC trang trắng 0,48–0,52 trên MMMU-Pro và 0,48–0,59 trên VMMU. Trang trắng xóa cả chữ lẫn hình vì đề in trong ảnh, nên chưa tách được hai phần này.
- **Lớp:** trước khi nghĩ tăng từ 0,635 / 0,689 (lớp 6) lên 0,725 / 0,738 (lớp 28); sau khi nghĩ gần phẳng, 0,756–0,786 / 0,799–0,810. Tương quan điểm giữa các lớp trung vị 0,90. Trung bình 8 lớp +0,015 [+0,008; +0,024] / +0,008 [−0,001; +0,016]; mỗi câu chọn lớp tự tin nhất +0,010 [+0,000; +0,019] / +0,004 [−0,006; +0,014]; độ lệch giữa các lớp 0,526 / 0,532.
- **Kinh nghiệm (30 câu giống nhất, khác đề):** 0,698 / 0,722, tỉ lệ sai theo môn 0,623 / 0,595, xáo nhãn 0,510 / 0,512. Cộng vào Dò-trước chỉ +0,001 / +0,003, vào Dò-sau +0,003 / +0,001.
- **Đính chính về 748 câu:** `plan_d_relope_eval.md` đã chấm Dò-trước trên 1.455 câu VMMU chưa dùng, gồm phần lớn nhóm sha256 chẵn. Nhóm này chưa từng dùng để học và chưa từng có lời giải lấy mẫu, Dò-sau, entropy hay mô hình nhẹ, nhưng không hoàn toàn chưa từng được chấm. Câu mới của mục 6 cũng thuộc diện này với Dò-trước.
