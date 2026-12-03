# Rút gọn 02/12: từ 85 xuống 71 trang

## Cách dán lên Overleaf
1. Làm trước các bước của gói `sua_theo_review_01_12`: tải `hinh_pdf`, dán 20 khối, bật phụ lục.
2. Dán 6 khối trong `DAN_RUT_GON.tex`. Mỗi khối thay toàn bộ một tệp: `tom_tat`, `thuat_ngu`, `chuong1`, `chuong2`, `chuong3`, `chuong4`.
3. Recompile. Không có hình mới, nên không cần tải thêm PDF hình.

Đã thử trên một bản sao dự án Overleaf, biên dịch với jobname output: 71 trang, không lỗi, không tham chiếu thiếu, chữ khớp từng trang với `Khóa_luận_tốt_nghiệp_rut_gon.pdf`.

## Số trang
| Phần | Trước | Sau |
|---|---|---|
| Trang đầu, từ bìa tới thuật ngữ | 14 | 13 |
| Chương 1 | 5 | 4 |
| Chương 2 | 11 | 10 |
| Chương 3 | 15 | 12 |
| Chương 4 | 31 | 23 |
| Chương 5, tài liệu tham khảo, phụ lục | 9 | 9 |
| Tổng | 85 | 71 |

Quy định của khoa yêu cầu khoảng 35 đến 75 trang, không tính bảng biểu, hình, tài liệu tham khảo và phụ lục. Thân bài hiện khoảng 50 trang, kể cả hình.

## Những gì đã bỏ hoặc gộp
Không kết luận hay kết quả kiểm định nào bị bỏ. Các con số chính của bảng và hình bị bỏ đã được chuyển vào câu văn. Một số con số phụ không còn trong bản chính nhưng vẫn có trong tệp kết quả của kho mã:
- AUROC từng tín hiệu của từng mô hình ở hình năm mô hình;
- các điểm giữa của đường học: 238, 921 và 1.594 lời giải;
- khả năng chuyển của entropy;
- NLL ở ngân sách gọi kiểm 30% trên bộ chuẩn tổng hợp;
- cận dưới của bộ lọc Qwen 2B và 4B;
- AUROC từng bộ đề của self-consistency.

**Chương 4**
- Bỏ 3 bảng: bảng mô hình và môi trường chuyển thành một câu; bảng lượng dữ liệu học; bảng nguồn kiểm tại chỗ chuyển thành một đoạn.
- Bỏ thêm 3 bảng, nội dung chuyển vào chữ: mô phỏng cấp ngân sách, giải lại tại chỗ, tổng hợp kết quả. Chương 5 đã tổng hợp kết quả.
- Bỏ 6 hình, số liệu vẫn có trong chữ:
  - AUROC theo bộ đề: số của Dò-sau, xác suất đáp án, số token và entropy trên từng bộ;
  - chọn lớp đọc;
  - độ chính xác khi gọi kiểm;
  - đáp án sai trên EXAMS-V;
  - năm mô hình: độ chính xác và số câu phải gọi kiểm;
  - self-consistency.
- Bảng từ chối có bảo đảm bỏ dòng "quy tắc thay thế". Con số 3,8% của dòng này vẫn có trong Bảng 4.7.
- Bảng siêu tham số bỏ hai dòng đã có trong chữ.
- Gộp "Lớp đọc", "Lượng dữ liệu học" thành một mục 4.3.2.
- Rút các đoạn lặp lại chương 3.

**Chương 3**
- Bỏ hình học chéo, hình hai vị trí đọc và Thuật toán 3.2. Phần chữ vẫn mô tả đủ.
- Bỏ cách đặt ngưỡng bằng suy luận nhờ dự đoán, vì không thực nghiệm nào dùng. Công thức tương ứng ở chương 2 và mục PPI trong thuật ngữ cũng bị bỏ.
- Gộp năm quyết định thiết kế thành một đoạn, rút phần yêu cầu và phần giải lại tại chỗ.

**Chương 1, 2 và tóm tắt**
- Rút các câu lặp. Tóm tắt nay vừa một trang.

## Muốn rút thêm
Nếu cần ngắn hơn nữa, có ba chỗ:
- bỏ Bảng A.2 (sổ 26 giả thuyết) ở phụ lục: bớt khoảng 1,5 trang; Bảng 4.9 vẫn còn;
- chuyển mục self-consistency 4.5.3 thành một đoạn ngắn: bớt khoảng 0,5 trang;
- bỏ Thuật toán 3.1, chỉ giữ công thức: bớt khoảng 0,7 trang.
