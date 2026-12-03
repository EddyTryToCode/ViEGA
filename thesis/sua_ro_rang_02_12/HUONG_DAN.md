# Sửa cho rõ ràng 02/12, cập nhật 03/12

Cập nhật 03/12: thêm kết quả phiếu kiểm của chuyên gia hóa học vào tóm tắt, Mục 1.3, 4.1.5, 4.2.3 và 5.2. Chi tiết ở `kiem_dap_an_chuyen_gia/ket_qua_cham.md`.

Gói này thay cho gói `rut_gon_02_12`. Mục tiêu là văn bản dễ đọc, không máy móc, và đáp ứng đủ các tiêu chí trong review, chứ không chỉ rút ngắn.

## Cách dán lên Overleaf
1. Làm trước các bước của gói `sua_theo_review_01_12`: tải `hinh_pdf`, dán các khối, bật phụ lục. Nếu đã làm rồi thì bỏ qua.
2. Dán 7 khối trong `DAN_SUA_RO_RANG.tex`. Mỗi khối thay toàn bộ một tệp: `tom_tat`, `thuat_ngu`, `chuong1`, `chuong2`, `chuong3`, `chuong4`, `chuong5`. Các tệp này cũng có riêng trong `tep_rieng/content/`.
3. Recompile. Không có hình mới. Các hình được khôi phục đã có sẵn trong `hinh_pdf` của gói 01/12 hoặc trong dự án Overleaf từ trước.

Đã thử trên một bản sao dự án Overleaf, biên dịch với jobname output: 78 trang, không lỗi, không tham chiếu thiếu, chữ khớp từng trang với `Khóa_luận_tốt_nghiệp_sua_ro_rang.pdf`.

Đầu `chuong1.tex` có thêm 7 dòng chỉnh tham số đặt hình và bảng. Các dòng này giúp hình nằm cùng chữ, tránh các trang chỉ có một hình và trống nửa trang.

## Số trang
| Phần | Bản 01/12 | Bản rút gọn | Bản này |
|---|---|---|---|
| Trang đầu, từ bìa tới thuật ngữ | 14 | 13 | 13 |
| Chương 1 | 5 | 4 | 4 |
| Chương 2 | 11 | 10 | 10 |
| Chương 3 | 15 | 12 | 14 |
| Chương 4 | 31 | 23 | 28 |
| Chương 5, tài liệu tham khảo, phụ lục | 9 | 9 | 9 |
| Tổng | 85 | 71 | 78 |

Quy định của khoa là 35 đến 75 trang, không tính bảng, hình, tài liệu tham khảo và phụ lục. Thân bài từ Chương 1 đến hết Chương 5 là 58 trang kể cả hình và bảng.

## Những gì đã đổi so với bản rút gọn

Văn phong
- Mỗi mục trả lời câu hỏi nghiên cứu mở bằng câu trả lời, rồi mới tới bằng chứng. Đã bỏ các câu lặp "Mục này trả lời câu hỏi nghiên cứu thứ ..." và "Tóm lại, với câu hỏi thứ ...".
- Tách câu dài. Ở Chương 4, số câu trên 35 từ giảm từ 72 xuống 27, phần lớn câu còn lại là câu hỏi nghiên cứu hoặc dòng thuật toán. Câu có từ 5 con số trở lên giảm từ 30 xuống 11.
- Năm quyết định thiết kế ở 3.2.3 viết thành danh sách, mỗi ý vài câu ngắn.
- Ba chế độ quyết định ở 3.6.2 tách thành ba đoạn, kèm Thuật toán 3.2.
- Tóm tắt viết lại bằng câu ngắn, vẫn vừa một trang.

Khôi phục các bảng và hình mà bản rút gọn đã chuyển thành chữ
- Chương 3: Hình 3.3 hai vị trí đọc, Hình 3.4 học chéo, Thuật toán 3.2.
- Chương 4: Hình 4.4 chọn lớp đọc, Hình 4.5 độ chính xác khi gọi kiểm, Hình 4.9 đáp án sai trên EXAMS-V, Hình 4.10 năm mô hình.
- Chương 4: Bảng 4.7 lượng dữ liệu học, Bảng 4.8 nguồn kiểm tại chỗ, Bảng 4.10 mô phỏng cấp ngân sách, Bảng 4.11 giải lại tại chỗ.
- Bảng 4.9 từ chối có bảo đảm có lại đủ 10 dòng.
- Bảng mới 4.5 nhóm lỗi theo hành động, thay cho một câu có 7 con số.

Sửa nội dung phát hiện khi viết lại
- Phạm vi AUROC: bản cũ ghi "0,74 đến 0,85". Nay ghi tín hiệu tốt nhất đạt khoảng 0,75 đến 0,78 theo đáp án gốc. Mức 0,85 trên tập Dự trữ phần lớn đến từ nhãn. Sửa ở 4.3 và 5.1.
- Bảng 4.6, cột MMMU-Pro: xác suất đáp án đo trên 496 câu sau kiểm mù, trong khi các dòng khác đo trên 500 câu. Chú thích bảng nay ghi rõ điều này, kèm giá trị Dò-sau 0,767 trên đúng 496 câu đó.
- Tín hiệu đối chứng trong thí nghiệm dừng sớm nay được nêu rõ. Đó là một hồi quy logistic trên môn, độ dài đề, entropy và số từ do dự, theo kế hoạch đăng ký trước.
- Mục 3.4.3 bỏ đối chứng "bộ dò học trên nhãn xáo trộn", vì không có kết quả nào báo cáo đối chứng này. Đối chứng theo môn và độ dài vẫn còn, có trong sổ giả thuyết ở phụ lục.
- Thuật ngữ thống nhất là "nhãn đã kiểm". Bảng thuật ngữ thêm bốn mục: Bộ chuẩn tổng hợp, Câu nghi sai, Nhãn đã kiểm, Quy tắc thay thế.

## Đối chiếu tiêu chí của review
| Tiêu chí | Vị trí trong bản này |
|---|---|
| Chuyên gia kiểm 103 câu, thêm một mẫu ngẫu nhiên không phụ thuộc mô hình | Đã làm. 4.2.3, ba đoạn cuối: một chuyên gia hóa học xác nhận 30/30 câu, KTC [88,4%; 100%]; mẫu ngẫu nhiên cho 9/30 = 30% câu Hóa có đáp án chuẩn sai, KTC [14,7%; 49,4%], bộ lọc bắt 6/9. Cũng cập nhật ở tóm tắt, 1.3, 4.1.5, 5.2 |
| Tóm tắt và đóng góp nêu 0,808 và 0,832 là nhãn đã kiểm, mô tả, giả thuyết không đạt | Tóm tắt, đoạn 4. Mục 1.3, đóng góp 2: theo đáp án gốc cả hai là 0,747 |
| Chẩn đoán rõ ràng, nói vừa phải; giải thích các tập 210, 100, 58, 65 câu | Bảng 4.3. Mục 4.2.2 tách 42 câu bị loại thành 12, 20, 8 và 2, và nêu rằng cỡ mẫu chưa loại trừ được một tác dụng vừa phải |
| Xác suất đáp án trong bảng chính và hình | Bảng 4.6, Hình 4.3, đoạn thứ hai của 4.3.1 |
| Bảng giả thuyết; Chương 4 theo câu hỏi nghiên cứu | Bảng 4.14; các mục 4.2 đến 4.5 theo bốn câu hỏi |
| Chương 2 khoảng 10 trang, Chương 5 từ 1 đến 1,5 trang | Chương 2: 10 trang. Chương 5: khoảng 1,5 trang |
| Mô tả tác tử khiêm tốn; quy trình chưa chạy trọn; sửa "không cần ngưỡng chỉnh tay" | Cuối 3.6.4; 5.2. Mục 3.6.2: chỉ chế độ chi phí suy ra ngưỡng hoàn toàn từ chi phí, còn k% và α do người dùng đặt |
| Đoạn dày số chuyển thành bảng hoặc hình | Bảng 4.5, 4.7, 4.8, 4.10, 4.11; Hình 4.4, 4.5, 4.9, 4.10 |
| Kết quả bảo đảm gom vào một bảng | Bảng 4.9, đủ 10 dòng |
| Self-consistency không cần nhãn, bộ gộp học trên nhãn | 4.5.3, đoạn đầu |
| Lý do biên không kém 5 điểm | 4.4.3: sai số chuẩn khoảng 1,9 điểm giữa hai lần lấy mẫu ở 400 câu |
| 1,26 lần chưa tính bộ nhớ bản đầy đủ; ba con số 50, 71, 123 giây | 4.5.3, đoạn chi phí |
| Kiểm thứ tự phương án; EXAMS-V không có trường văn bản phương án | 4.2.3: độ lệch từ −3 đến +3, lệch lên một vị trí 31 câu, không cặp nào quá 24 câu |
| Độ lệch do chỉ kiểm câu hai mô hình đồng ý; dùng lại phần Chấm | 4.3.1; cuối 4.1.4; 5.2 |
| Bộ dò cần nhãn cùng nguồn, 0,661 và 0,752 | 4.3.2, đoạn cuối; Mục 1.3, đóng góp 2; tóm tắt |
| Gửi 26–39% câu ra ngoài là đánh đổi riêng tư | 4.4.1, đoạn cuối; Mục 1.3, đoạn cuối |
| Lần chạy thứ hai thấp hơn 2,6 điểm | Tóm tắt; 4.4.3 với khoảng [−4,5; −0,3]; 5.1 |
| Tóm tắt nêu khoảng trống, ý nghĩa, ít số, giải thích thuật ngữ | Tóm tắt, đoạn 1 và đoạn 5. Bỏ "niêm phong" và "đạt giả" khỏi tóm tắt, thay bằng lời thường |
| Chú thích ngắn trong danh sách bảng; không trùng tiêu đề; không mục chỉ có một mục con | Đã kiểm bằng script trên mục lục |
| "Khám phá" dưới 10 lần; dấu phẩy thập phân | 7 lần trong thân bài |

Mọi con số trong 7 tệp đã được đối chiếu tự động với bản 01/12, bản rút gọn, dữ liệu trong các tệp hình và các tệp kết quả trong kho mã. Không có con số nào thiếu nguồn.
