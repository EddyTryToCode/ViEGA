# Việc cần làm trước khi nộp (cập nhật 13/11/2026, theo "Quy định thực hiện KLTN")

Tệp này đi kèm gói Overleaf. Bản PDF hiện tại biên dịch sạch (74 trang; thân bài chương 1–6 khoảng 46 trang, trong khoảng 35–75 trang của quy định). Slide bảo vệ 49 trang: 17 trang chính cho 12–15 phút trình bày (theo quy định) và 32 trang dự phòng. Slide bìa đang ghi ngày 13/11/2026 (buổi báo cáo); đổi lại ngày khi bảo vệ (`\date` trong `slides/bao_ve.tex`).

## Cách biên dịch trên Overleaf

- **Đồ án**
  - Tệp chính là `main.tex`, trình biên dịch **pdfLaTeX** (dùng gói `vietnam`).
  - Đặt trong Menu → Settings → Compiler.
- **Slide**
  - Đổi Main document thành `slides/bao_ve.tex`, vẫn dùng **pdfLaTeX**.
  - Không dùng XeLaTeX, vì XeLaTeX làm mất dấu tiếng Việt với gói `vietnam`.
- **Chỗ cần bổ sung**: các ô `[CẦN BỔ SUNG: ...]` màu đỏ trong PDF; trong mã nguồn chúng là lệnh `\todo{...}`.

## A. Bắt buộc

| # | Việc | Tệp | Ghi chú |
|---|---|---|---|
| 1 | Sửa lời cảm ơn bằng lời của bạn | `content/loi_cam_on.tex` | Đã có bản chung chung (thầy Hà, cô Linh, Viện Trí tuệ nhân tạo, gia đình, bạn bè); thêm người bạn muốn cảm ơn. |
| 2 | Khai báo mức độ dùng AI | `content/phu_luc.tex` (ô đỏ thứ hai) | Ghi trung thực chương nào tự viết lại, chương nào chỉ sửa, đã kiểm tra những gì. |
| 3 | Tự kiểm lại các câu đã sửa nhãn | `content/phu_luc.tex` (ô đỏ thứ nhất) | Danh sách ở `results/thesis/viega/label_audit_v1_0.json` trong kho mã. Đây là các câu kết luận "ĐÁP ÁN CHUẨN SAI": 15 câu VMMU, 103 câu EXAMS-V. Ưu tiên 15 câu VMMU (tiếng Việt). |
| 4 | Viết lại bằng giọng văn của bạn | `content/chuong1.tex`, `chuong2.tex`, `chuong6.tex`, `tom_tat.tex` | Giữ nguyên số liệu và `\cite`. Đây cũng là cách tốt nhất để giảm rủi ro khi bị kiểm tra văn bản do AI viết. |
| 5 | Kiểm tra trùng lặp trước khi nộp | Cả bản PDF | Xem mục C. |
| 6 | Đổi ngày trên slide bìa nếu ngày bảo vệ khác 13/11 | `slides/bao_ve.tex` (dòng `\date`) | |
| 7 | Kiểm tra bìa (ngành, mã sinh viên) | `content/cover.tex`, `content/cover2.tex` | |
| 8 | Kiểm tra mình có thuộc chương trình chất lượng cao / chuẩn quốc tế không | `main.tex` | Theo quy định, chỉ các chương trình này phải có phụ bìa và tóm tắt tiếng Anh (ABSTRACT, khoảng 360 từ). Hiện chỉ có `TÓM TẮT` tiếng Việt. |
| 8b | Ký tên ở lời cam đoan khi in | `content/loi_cam_doan.tex` | Quy định yêu cầu sinh viên ký. |

## B. Nên làm

| # | Việc | Tệp |
|---|---|---|
| 9 | Có người gán thứ hai độc lập cho 30 câu để tính hệ số κ; nếu không có, xóa ô đỏ và giữ phần nói về điểm này trong mục Hạn chế | `content/phu_luc_chan_doan.tex` (Mục A.1) |
| 10 | Điền đường dẫn GitHub nếu công khai mã; trước đó nhờ quét khóa bí mật | `content/phu_luc.tex` (ô đỏ cuối) |
| 11 | Đọc lại toàn bộ PDF, đánh dấu chỗ khó hiểu | `main.pdf` |

## C. Kiểm tra trùng lặp và AI

- **DoIT**
  - Đây là hệ thống kiểm tra trùng lặp và chính tả do Khoa CNTT, Trường ĐH Công nghệ phát triển, dùng cho khóa luận và luận văn ở ĐHQGHN.
  - **Quy định thực hiện KLTN của trường: phần trùng hợp không quá 20%**, và phần trùng phải có trích dẫn nguồn; kiểm lại bằng phần mềm sau khi sửa.
- **Turnitin / iThenticate**
  - Nhiều trường dùng; bộ phát hiện văn bản AI của Turnitin hiện không hỗ trợ tiếng Việt.
  - Không nên dựa vào việc đó: quy định chung của Bộ GD&ĐT về dùng AI trong học tập và nghiên cứu đang được siết, nên phải khai báo trung thực (việc 2) và viết lại bằng giọng của mình (việc 4).
- **Đã tự kiểm trong máy**
  - Lặp nội bộ giữa các chương rất thấp: đoạn trùng dài nhất 24 từ, giữa tóm tắt và chương 1.
  - Chương 2 diễn giải lại các bài gốc tiếng Anh, có trích dẫn ở mọi đoạn.
  - Phần có thể bị tính trùng nhiều nhất là các mẫu cố định: lời cam đoan, bìa, danh mục tài liệu tham khảo. Thường các phần này được loại khi chấm.
- **Không tự tải bản khóa luận lên các trang kiểm tra miễn phí trôi nổi**: có trang lưu văn bản lại, và lần kiểm chính thức sau đó sẽ báo trùng với chính bản của bạn.

## D0. Đã căn theo quy định và khóa luận tham khảo (13/11)

- Mở đầu viết lại đủ các mục quy định yêu cầu: tính cấp thiết; mục tiêu và câu hỏi; đối tượng và phạm vi; phương pháp; ý nghĩa khoa học và thực tiễn; đóng góp; bố cục.
- Kết luận có thêm đoạn "Đánh giá kết quả đạt được".
- Tóm tắt khoảng 370 từ, cỡ chữ 12pt, 4 cụm từ khóa (quy định: khoảng 360 từ, tối đa 4 từ khóa).
- Lời cam đoan rút còn 5–10 dòng. Bảng thuật ngữ xếp theo ABC tiếng Việt. Tài liệu tham khảo chuyển sang xếp ABC theo họ tác giả (kiểu `plain`).
- Danh xưng sửa thành PGS.TS. Nguyễn Việt Hà, như các khóa luận tham khảo cùng hướng dẫn.
- Rút gọn độ dài từ 91 xuống 80 trang:
  - Phụ lục A (hướng sửa tại chỗ ban đầu) từ 14 xuống 4 trang.
  - Bỏ bảng liệt kê thư mục các đợt chạy và 10 dòng bảng nguồn không còn dùng.
  - Chương 5 bỏ 3 bảng trùng hoặc phụ, giữ các con số trong lời văn.
- Slide sắp lại theo cùng mạch với đồ án, 17 trang chính cho 12–15 phút:
  - Thêm "Tính cấp thiết" và "Mục tiêu, câu hỏi, phạm vi".
  - Gộp chẩn đoán thành một trang, ba hành động thành một trang, kiểm định lại và nhãn sai thành một trang.
  - Các trang chi tiết chuyển sang dự phòng (DP 2–32); kịch bản viết lại.
- Định dạng đã đạt sẵn: chữ 13pt, giãn dòng 1,3, lề 2,5/3/3/2 cm, đoạn cách 6pt, thụt đầu dòng 1 cm, số trang ở giữa chân trang, bảng có tiêu đề ở trên, hình có tiêu đề ở dưới.

## D. Đã xong đêm 12–13/11

- Kiểm mù 24 câu nghi sai của MMMU-Pro: 7 sai, 3 đúng, 5 hỏng, 9 chưa chắc. AUROC chỉ đổi khoảng +0,01; bảo đảm ở mức 20% hết vượt, mức 30% vẫn vượt. Tệp: `results/thesis/viega/label_audit_mmmu_12_11.json` trong kho mã. Đã ghi vào chương 3, 5, 6, phụ lục; slide 11, DP 9.
- Từ chối có bảo đảm trên ba mô hình (khám phá): không vượt mức ở cả 3 mức; ECE 0,042–0,049. Đã ghi vào chương 5 (Mục 5.12) và slide 14.
- Chi phí thời gian đo thật trên Kaggle 2×T4: một lời giải 50 giây, một lượt đọc 13 giây, nên tác tử gấp 1,26 lần so với self-consistency gấp 2, 3, 5 lần. Đã ghi vào chương 5 (Mục 5.14), slide 22, DP 15.
- Slide (sửa lần hai, 13/11):
  - Chẩn đoán lỗi tách thành 3 slide (4–6): khâu nào sai, sửa tại chỗ không được, từ phát hiện đến thiết kế; mỗi slide có biểu đồ và một kết luận.
  - Slide 3 ghi rõ quy tắc chia tập.
  - Slide 13 (công cụ chạy trên máy) viết lại bằng lời thường.
  - Đặt lại tên mọi slide, mỗi tên một dòng.
  - Slide "Bộ dò thấy gì" chuyển sang DP 18; slide "Vì sao giả thuyết 3 đạt" ở DP 17.
  - Thêm slide 20 so với giải nhiều lần.
  - Thêm slide 9 (bộ dò học thế nào, bao nhiêu, bao lâu) và slide 10 (vì sao AUROC, chênh AUROC đổi gì), DP 19 (phân bố môn, độ khó giữa các phần). Kịch bản viết lại cho 25 trang.
- Chưa làm (không còn GPU: Kaggle hết hạn mức tuần, Modal còn rất ít, máy chỉ có GPU 4 GB): mô hình khác họ (GLM-4.1V), 288 câu còn lại của 4B, self-consistency nhiều lời giải hơn.

## E. Đã xong (10–12/11)

- Chương 3 viết lại theo hướng "lỗi nằm ở đâu và cần xử lý bằng gì":
  - Hướng sửa tại chỗ ban đầu và việc đổi hướng chỉ còn 2 đoạn; chi tiết chuyển sang Phụ lục A.
  - Thêm chẩn đoán theo hành động.
- Chương 5: bảng "từ chẩn đoán đến thiết kế tác tử", mục chẩn đoán theo hành động, mục so với self-consistency (152 câu VMMU chạy trên Modal), mục ba mô hình.
- Chương 1, chương 6 và tóm tắt cập nhật theo các kết quả mới.
- Bảng thuật ngữ và ba bảng phụ lục chuyển sang `longtable`, hết tràn trang.
- Slide: slide 4 "sửa tại chỗ không được, nên đổi hướng"; slide 19 "chẩn đoán theo hành động"; slide thử cải tiến chuyển sang dự phòng (DP 16). Kịch bản: `slides/KICH_BAN_BAO_VE.md`.
