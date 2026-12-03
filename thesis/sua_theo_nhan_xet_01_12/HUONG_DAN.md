# Sửa khóa luận theo nhận xét (01/12/2026)

Gốc để sửa là bản đã nộp `Khóa_luận_tốt_nghiệp.pdf`. Trước khi sửa, mã nguồn trong máy đã được đồng bộ với bản này, gồm cả những chỗ bạn tự sửa trên Overleaf: tóm tắt, lời cam đoan, các tiêu đề đã đổi, câu về người giải mù và việc bỏ phụ lục. Mọi thay đổi chỉ nhằm đáp ứng các nhận xét, không thêm phần mới ngoài phạm vi đó.

## 1. Cách dán lên Overleaf

Tệp `SUA_THEO_NHAN_XET.tex` chứa 11 khối. Mỗi khối là toàn bộ nội dung mới của một tệp trên Overleaf:

| Tệp trên Overleaf | Lý do thay |
|---|---|
| `content/chuong1.tex` | sửa câu, cập nhật bố cục khóa luận |
| `content/chuong2.tex` | bỏ phần chi tiết bộ đề, viết lại mục 2.6, sửa câu |
| `content/chuong3.tex` | đổi tên chương, viết lại ở dạng tổng quát |
| `content/chuong4.tex` | nhận phần dữ liệu, tham số, công cụ, giao thức chuyển sang; sửa câu |
| `content/chuong5.tex` | sửa câu |
| `content/thuat_ngu.tex` | đổi "Tác tử leo thang" thành "Tác tử có tự giải lại" cho khớp các chương |
| `content/tai_lieu_tham_khao.tex` | tài liệu tham khảo đã sửa |
| `hinh/pipeline_tong_the.tex`, `hinh/kien_truc.tex`, `hinh/vi_tri_doc.tex`, `hinh/workflow.tex` | bỏ thông số cụ thể khỏi hình của chương 3 |

Với từng khối: mở đúng tệp trên Overleaf, chọn hết rồi xóa nội dung cũ, dán phần nằm giữa dòng `BẮT ĐẦU` và dòng `KẾT THÚC`. Không sửa `main.tex` và không xóa thư mục `hinh_pdf`. Thay đủ 11 tệp rồi bấm Recompile. Thư mục `tep_rieng` chứa đúng 11 tệp này dưới dạng tệp rời, nếu bạn muốn mở từng tệp để sao chép.

Mỗi hình trong các chương giờ có một dòng `\tikzsetnextfilename{...}` đứng trước. Dòng này gắn hình với đúng tệp vẽ sẵn trong `hinh_pdf`, nên Overleaf không ghép nhầm hình khi hình đổi chương. Bốn hình của chương 3 đã sửa được đặt tên mới, nên Overleaf vẽ lại bốn hình này; các hình còn lại dùng bản vẽ sẵn như cũ.

Đã thử dán đủ 11 khối vào một bản sao của dự án Overleaf rồi biên dịch đúng cách Overleaf làm: 77 trang, không lỗi, không tham chiếu thiếu, và trùng khớp từng trang với `Khóa_luận_tốt_nghiệp_sua_theo_nhan_xet.pdf`.

## 2. Đối chiếu từng nhận xét

| Nhận xét | Đã sửa |
|---|---|
| Nhiều câu viết với trợ giúp của AI, cần kiểm tra từng câu cho chính xác, đủ nghĩa | Sửa các câu được đánh dấu: "Mỗi câu hỏi trong khóa luận là một ảnh trang đề" thành câu mô tả đúng việc câu hỏi được đưa vào mô hình dưới dạng ảnh chụp trang đề; "Họ thứ nhất đọc từ đầu ra" thành "chỉ dựa vào văn bản mà mô hình sinh ra, gồm đoạn suy nghĩ và đáp án"; "Nó có AURC" thành "Bộ dò này có AURC"; "Có bốn hướng tiếp theo" thành "Từ các hạn chế trên, khóa luận đề xuất bốn hướng phát triển". Rà toàn bộ các chương theo cùng tiêu chí: bỏ mọi chữ "nó" chỉ mơ hồ, viết lại câu cụt hoặc quá cô đọng như "Mục này trả lời câu hỏi nghiên cứu thứ nhất" thành câu nêu rõ câu hỏi, tách câu quá dài. Không đổi con số, công thức hay trích dẫn nào. |
| Nội dung chi tiết các bộ đề nên đưa ra chương thực nghiệm | Mục 2.2 chỉ còn phát biểu bài toán và vấn đề nhãn sai. Phần mô tả VMMU, MMMU-Pro, EXAMS-V cùng số câu chuyển sang Mục 4.1.1 "Dữ liệu và bộ chuẩn đánh giá". |
| Mục 2.6 nên sửa thành "Các nghiên cứu liên quan" và phân tích kỹ hơn | Đổi tên mục và viết lại thành năm tiểu mục: ước lượng độ tin cậy từ đầu ra; đọc trạng thái ẩn; chuyển câu và cấp tính toán; ra quyết định có bảo đảm và chất lượng nhãn; tổng hợp và khoảng trống nghiên cứu. Mỗi tiểu mục nêu công trình đã làm gì, còn để ngỏ điều gì, và khóa luận tiếp nhận hay mở rộng ra sao. Chỉ dùng các tài liệu đã có trong danh mục; mỗi nhận định được đối chiếu với tóm tắt gốc của bài. |
| Sửa tiêu đề chương 3, bỏ "Phương pháp đề xuất" | Chương 3 có tên "Tác tử tự đánh giá độ tin cậy". |
| Mục 3.3 không nên trình bày trong phương pháp; chương 3 nên đi vào phương pháp chung, không đi vào thông số cụ thể | Chương 3 được viết cho một mô hình giải và một mô hình kiểm tra bất kỳ, dùng ký hiệu thay cho số cụ thể như lớp ℓ, ngân sách tối đa B_max, số câu gần nhất k. Bảng các công cụ, bảng tham số, phần bộ chuẩn và giao thức chấm, phần kiểm tra đáp án chuẩn chuyển sang các Mục 4.1.2 đến 4.1.5. Bốn hình của chương 3 bỏ các số như "lớp 24", "200 câu gần nhất", "2.293 lời giải". |
| Rà soát tính logic của chương 3 | Chương 3 đi theo một mạch: bài toán và tổng quan, kiến trúc ba tầng, tầng giám sát, bộ gộp, tầng điều khiển. Tầng giám sát xếp công cụ theo thời điểm có được trong một lần giải: trước khi nghĩ, sau khi nghĩ, sau một lượt đọc lại. Mỗi phần chỉ dùng khái niệm đã được định nghĩa ở phần trước. |
| Kiểm tra kỹ tài liệu tham khảo | Đối chiếu từng bài qua arXiv, ACL Anthology, PMLR, OpenReview và Crossref; xem mục 3. |

## 3. Kết quả kiểm tra tài liệu tham khảo

- EXAMS-V: thêm số trang 7768--7791 và ghi đúng tên kỷ yếu theo ACL Anthology.
- VMMU: nơi đăng đúng là Findings of the ACL: IJCNLP-AACL 2026, trang 825--870; đổi đường dẫn sang ACL Anthology.
- MMMU-Pro: ghi đúng tên kỷ yếu ACL 2025 (Volume 1: Long Papers).
- Mô tả ReLope trong chương 2 trước đây chưa đúng. ReLope đọc trạng thái ẩn của mô hình nhỏ để quyết định có chuyển câu lên mô hình lớn hay không, không phải "đọc trước khi sinh". Bảng 2.1 và chương 2 đã sửa; trong bảng công cụ, Dò-trước giờ chỉ dẫn Lugoloobi và cộng sự.
- Bảng 2.1 trước đây ghi Lugoloobi và cộng sự "không dùng để quyết định". Bài này thực ra có dùng dự đoán để chuyển câu giữa các mô hình, nên bảng đã sửa.
- Các bài còn lại khớp nguồn gốc về tên, tác giả, năm và nơi đăng: DeepConf, ICLR 2026, năm tác giả; Snell và cộng sự, ICLR 2025; FrugalGPT, TMLR 2024; Chen và cộng sự, ICML 2025; DeepSeek-R1, Nature 645; các bài có DOI.

## 4. Về việc kiểm tra văn bản do AI viết

- Tại ĐHQGHN, khóa luận được kiểm tra trùng lặp bằng hệ thống DoIT. Hệ thống này do Khoa Công nghệ thông tin, Trường Đại học Công nghệ phát triển, với chức năng kiểm tra chính tả và phát hiện trùng lặp. Một số đơn vị yêu cầu tỉ lệ trùng lặp không quá 25%.
- Không tìm thấy tài liệu công khai nào cho biết DoIT có chức năng phát hiện văn bản do AI viết. Các công cụ phát hiện AI được nhiều trường nước ngoài dùng, như Turnitin, cần tài khoản của trường và không chạy được từ đây.
- Vì vậy việc sửa câu chữ bám theo đúng yêu cầu của thầy cô: mỗi câu phải chính xác và đủ nghĩa. Các bước đã làm:
  - Rà theo hướng dẫn của skill academic-humanizer: bỏ câu mơ hồ, đại từ chỉ không rõ, câu cụt và câu quá dài; giữ giọng văn học thuật trung tính; không đổi số liệu và trích dẫn.
  - Kiểm lại bằng công cụ văn phong của khóa luận, `kiem_van_phong.py`.
- Bản đã nộp không còn phụ lục khai báo sử dụng AI. Nếu khoa yêu cầu khai báo, nên giữ lại phụ lục này.

Nguồn tham khảo:
- [Bản tin ĐHQGHN số 321 về DoIT](https://tintuc.vnu.edu.vn/upload/2021/09/29262/file/321%20IN-pages-38-41.pdf)
- [Hướng dẫn của Trường Khoa học liên ngành và Nghệ thuật, ĐHQGHN](https://daotao.sis.vnu.edu.vn/wp-content/uploads/2024/11/837_SIS_Huong-dan-giao-danh-gia-KHLN-dai-hoc-chinh-quy.-Final.pdf)
- [Quy định kiểm soát đạo văn của Trường Đại học Ngoại ngữ, ĐHQGHN](https://student.ulis.vnu.edu.vn/files/uploads/2026/09/3559_Quy-dinh-kiem-soat-va-xu-ly-dao-van-doi-voi-sinh-vien-lam-KLTN.pdf)
