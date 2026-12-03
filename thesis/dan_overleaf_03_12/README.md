# Thư mục dán lên Overleaf, 03/12

Mỗi tệp ở đây thay toàn bộ tệp cùng tên, cùng đường dẫn trong dự án Overleaf.

## Bỏ phụ lục, cập nhật sau cùng
Trong `main.tex` trên Overleaf, xóa đúng hai dòng gần cuối:
```
\appendix
\input{content/phu_luc}
```
Tệp `content/phu_luc.tex` để nguyên hay xóa đều được. Chương 1 bỏ câu nói về phụ lục. Chương 4 thay ba chỗ trỏ tới phụ lục bằng đường dẫn kho mã ở Mục 4.1.4. Khóa luận còn 73 trang.

## Nếu đã dán gói `sua_ro_rang_02_12` bản cập nhật chuyên gia 03/12
Thay 5 tệp và xóa hai dòng trong `main.tex` như trên:
- `content/chuong1.tex`
- `content/chuong2.tex`
- `content/chuong3.tex`
- `content/chuong4.tex`
- `content/chuong5.tex`

## Nếu dự án Overleaf vẫn là bản 27/11
Tải lên cả thư mục, ghi đè đúng đường dẫn:
- `content/`: 9 tệp. Gồm 7 tệp chính `tom_tat`, `thuat_ngu`, `chuong1` đến `chuong5`, cùng `loi_cam_doan` và `tai_lieu_tham_khao` của gói 01/12.
- Xóa hai dòng phụ lục trong `main.tex` như trên.
- `hinh/`: 11 tệp TikZ.
- `hinh_pdf/`: 11 hình đã vẽ sẵn. Overleaf dùng các tệp này thay vì vẽ lại, nên phải có đủ.

Đã thử trên một bản sao dự án 27/11 với đúng các tệp trong thư mục này, biên dịch với jobname output. Kết quả là 73 trang, không lỗi, không tham chiếu thiếu, chữ khớp từng trang với `Khóa_luận_tốt_nghiệp_03_12.pdf`.

## Những gì đã cắt, 78 xuống 77 trang trước khi bỏ phụ lục
Chỉ bỏ chỗ lặp ý hoặc giải thích lại điều đã có ở chương trước. Không bỏ kết quả, bảng, hình hay tiêu chí nào của review.

Chương 2
- 2.1.1: bỏ công thức khối Transformer. Định nghĩa trạng thái ẩn vẫn giữ bằng lời và có Hình 2.1.
- 2.1.2: bỏ đoạn về bản nén và lượt đọc lại. Đoạn này lặp với 3.4.2, nay chỉ còn ở 3.4.2.
- 2.4.1: rút đoạn về Chow. Câu tác tử khác quy tắc ngưỡng ở đâu chỉ còn ở 3.3.2.

Chương 3
- 3.3.1: bỏ phần giải thích lại khung của Nelson và Narens, thay bằng tham chiếu tới 2.4.1.
- 3.4.2: thêm lý do bản nén làm lệch trạng thái ẩn, chuyển từ Chương 2 sang.
- 3.6.3: gộp câu "bảo đảm chỉ đúng khi cùng phân bố", vốn đã có ở 2.4.2.
- 3.6.4: rút phần mô tả giải lại tại chỗ. Công thức quy hoạch động vẫn giữ.

Chương 4
- 4.1.3: rút mô tả công cụ entropy và thành phần hai bộ gộp.
- 4.1.4: thước đo trỏ về 2.5 thay vì định nghĩa lại bootstrap, McNemar, Holm. Định nghĩa câu nghi sai chỉ còn một chỗ.
- 4.2.3: bỏ định nghĩa câu nghi sai lặp lại.
- 4.2.4: bốn nhóm hành động trỏ về 3.2.3 thay vì liệt kê lại.

Chương 5
- 5.1 viết lại để tổng kết theo bốn câu hỏi, không chép lại nguyên câu mở đầu của các mục 4.2 đến 4.5. Giữ đủ: 0,75 đến 0,78 theo đáp án gốc, mức 0,85 phần lớn đến từ nhãn, giả thuyết gộp không đạt, 2,6 điểm ở lần chạy thứ hai, chuyên gia xác nhận trên mẫu 30 câu Hóa.

Tóm tắt và thuật ngữ không đổi so với bản 03/12 trước.

## Số trang
| Phần | Bản 02/12 | Bản này |
|---|---|---|
| Trang đầu, từ bìa tới thuật ngữ | 13 | 13 |
| Chương 1 | 4 | 4 |
| Chương 2 | 10 | 10, trang cuối trống hơn |
| Chương 3 | 14 | 13 |
| Chương 4 | 28 | 28 |
| Chương 5, tài liệu tham khảo | 9 kể cả phụ lục | 5, đã bỏ phụ lục |
| Tổng | 78 | 73 |

## Kiểm tra đã chạy
- Biên dịch 3 lần: không lỗi, không tham chiếu thiếu, tóm tắt vẫn vừa một trang.
- Công cụ văn phong: không lỗi nặng ở cả 4 chương đã sửa. Số câu dài không tăng.
- Đối chiếu số: không có con số mới. Chương 5 bỏ hai số 25% và 46%, vẫn còn ở tóm tắt, 1.3 và 4.4. Hai cụm "khoảng một phần ba đến gần một nửa" và "chưa tới một phần mười" lấy từ 32%, 46% và 8,9% ở 4.5.1.
