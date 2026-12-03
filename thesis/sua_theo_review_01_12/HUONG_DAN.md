# Sửa khóa luận theo bản nhận xét chi tiết

Gốc để sửa là bản đã dán lên Overleaf trong đợt trước, tức các tệp trong `sua_theo_nhan_xet_01_12/tep_rieng`. Bản PDF mới là `Khóa_luận_tốt_nghiệp_sua_theo_review.pdf`, 85 trang.

## 1. Cách cập nhật Overleaf

Có bốn việc, làm theo thứ tự.

1. **Tải 11 hình vẽ sẵn.** Mở thư mục `hinh_pdf` trên Overleaf và tải lên 11 tệp trong thư mục `hinh_pdf` của gói này. Không xóa các tệp cũ trong thư mục đó.
   - Các tệp là `kl-hinh3-v3`, `4-v3`, `5-v2`, `7-v3`, `10-v2`, `12-v2`, `14-v2`, `15-v2`, `16-v2`, `18-v2`, `19-v2`.
   - Nếu bỏ qua bước này, Overleaf phải vẽ lại 11 hình và dễ bị báo hết thời gian biên dịch.
2. **Thay 20 tệp.** Tệp `SUA_THEO_REVIEW.tex` có 20 khối, mỗi khối là toàn bộ nội dung mới của một tệp.
   - Với từng khối: mở đúng tệp, chọn hết, xóa, rồi dán phần nằm giữa dòng `BẮT ĐẦU` và dòng `KẾT THÚC`.
   - Thư mục `tep_rieng` có đúng 20 tệp này dưới dạng tệp rời.
   - Các tệp được thay:
     - `content/`: chương 1–5, `tom_tat`, `loi_cam_doan`, `thuat_ngu`, `phu_luc`, `tai_lieu_tham_khao`.
     - `hinh/`: `kien_truc`, `workflow`, `pipeline_tong_the`, `tin_hieu_cham`, `bo_chuan`, `goi_gemini`, `gui_kiem`, `nam_mo_hinh`, `nhan_sai`, `sc`.
3. **Bật phụ lục.** Trong `main.tex`, xóa dấu `%` ở đầu hai dòng `%\appendix` và `%\input{content/phu_luc}`.
   - Phụ lục mới chỉ có chương "Tái lập kết quả": câu lệnh, danh sách tệp kế hoạch đã niêm phong kèm mã băm, và sổ ghi giả thuyết.
   - Phụ lục khai báo dùng AI mà bạn đã bỏ vẫn không có trong tệp này. Nếu khoa yêu cầu khai báo, nên đưa lại.
4. **Bấm Recompile.**

**Đã thử trước.** Mình dán đủ 20 khối vào một bản sao của dự án Overleaf, tải 11 hình, bật phụ lục, rồi biên dịch đúng như Overleaf làm.
- Kết quả: 85 trang, không lỗi, không tham chiếu thiếu, không dòng tràn lề.
- Cả 19 hình lấy từ tệp vẽ sẵn.
- Chữ trùng từng trang với tệp PDF gửi kèm.

**Hai việc bạn phải tự làm:**
- **Ngày ký.** Lời cam đoan đã ghi tháng 12; bạn điền ngày ký.
- **Kho mã.** Phụ lục dẫn tới https://github.com/EddyTryToCode/ViEGA, hiện đang để riêng tư.
  - Hãy mở quyền xem cho hội đồng, hoặc đổi đường dẫn.
  - Đẩy bản mới nhất lên trước, để các tệp kế hoạch và tệp mã băm có trong kho.

## 2. Đối chiếu từng nhận xét

### Sáu việc ưu tiên

| Nhận xét | Đã làm |
|---|---|
| 1. Kiểm chứng 103 đáp án chuẩn sai bằng người, kèm mẫu ngẫu nhiên | **Phiếu kiểm đã có sẵn** trong `phieu_kiem_dap_an_chuyen_gia.pdf`; bản đầy đủ ở `thesis/kiem_dap_an_chuyen_gia/`. Phiếu gồm 58 câu Hóa đã trộn và đánh số lại:<br>• 30 câu rút ngẫu nhiên trong 84 câu Hóa bị kết luận sai;<br>• 30 câu rút ngẫu nhiên trong toàn bộ câu Hóa của EXAMS-V, không phụ thuộc việc hai mô hình đồng ý;<br>• 2 câu thuộc cả hai nhóm.<br>Phiếu chỉ có ảnh, không có đáp án chuẩn hay đáp án mô hình.<br>**Chưa có kết quả.** Khi giáo viên điền xong `ket_qua_giao_vien.csv`, chạy `python scripts/kiem_chuyen_gia_01_12.py --cham` để có tỉ lệ đồng ý.<br>**Trong khóa luận:**<br>• Mục 3.2.2 nêu độ lệch do cách chọn câu kiểm và sự cần thiết của mẫu ngẫu nhiên.<br>• Mục 4.2.3 nêu rõ người giải mù chủ yếu là trợ lý AI và kết luận cần chuyên gia xác nhận.<br>• Mục 4.2.3 có thêm kết quả kiểm lệch thứ tự phương án: độ lệch vị trí phân bố hai phía, không có xu hướng hệ thống.<br>• Tóm tắt, đóng góp và kết luận cũng ghi điều này. |
| 2. Sửa tóm tắt và đóng góp cho đúng trạng thái bằng chứng | **Tóm tắt viết lại**: có khoảng trống nghiên cứu, ý nghĩa, và ít số hơn.<br>• Ghi rõ: theo đáp án gốc, gộp không hơn bộ dò và giả thuyết không đạt; gộp chỉ hơn trên nhãn đã kiểm, là kết quả mô tả.<br>• Câu "tự suy đoán ngưỡng từ bộ nhãn đã được học" được thay bằng "suy lại ngưỡng từ chi phí mới mà không cần nhãn mới".<br>• Thêm mức giảm 2,6 điểm ở lần chạy thứ hai.<br>• Thêm việc bộ dò cần nhãn cùng nguồn.<br>**Mục đóng góp** giữ năm ý, bỏ gần hết số liệu. "Không cần ngưỡng chỉnh tay" được viết lại thành "ngưỡng suy ra từ chi phí hoặc từ mức sai cho phép mà người dùng đặt". |
| 3. Làm rõ và hạ giọng phần chẩn đoán | Thêm câu hỏi nghiên cứu thứ nhất về chẩn đoán. Chương 3 có phát biểu bài toán chẩn đoán (3.1.1) và quy trình chẩn đoán (3.2). Mục 4.2 là phần trả lời.<br>**Bảng 4.4 nêu nguồn từng tập:**<br>• 210 câu ngẫu nhiên của VMMU: đúng 145, sai 65; chạy lại đúng 63,3%;<br>• 35 câu từ 200 câu sai chọn phân tầng;<br>• 100 câu gán nhãn, 58 câu vào phân tích chính, kèm lý do loại 42 câu.<br>**Câu đã hạ giọng:**<br>• "Lỗi không sửa được" thành "không cách sửa nào vượt chạy lại một cách đáng tin cậy, nhưng chưa loại trừ được hiệu quả vừa phải".<br>• "Lỗi lớn nhất là thiếu kiến thức" thành "thiếu kiến thức và hiểu sai hình gần bằng nhau, 24 và 19 câu". Câu này khớp với kết quả bỏ hình và thay hình bằng mô tả. |
| 4. Thêm xác suất đáp án vào bảng chính và các hình | Đã tính xác suất đáp án theo Công thức 2.5 cho 1.614 câu Chấm và Dự trữ. Tính từ trạng thái lớp cuối đã lưu, qua lớp chuẩn hóa cuối và ma trận đầu ra; trùng token đáp án đã viết ở 97,7% số câu.<br>**Đã thêm vào** Bảng 4.6 (bảng chính), Hình 4.3, Hình 4.4 và Bảng 4.12, ghi là khám phá.<br>**Kết quả đáng chú ý:** theo đáp án gốc, xác suất đáp án ngang Dò-sau trên VMMU và EXAMS-V: +0,024 [−0,019; +0,064] trên Chấm. Dò-sau chỉ hơn trên MMMU-Pro, +0,095, và trên nhãn đã kiểm, +0,118. Câu "Dò-sau là tín hiệu đơn tốt nhất" đổi thành "tốt nhất trong các công cụ được học", và động lực ở chương 1 được viết lại cho khớp.<br>Mã: `scripts/p_sau_01_12.py`, `scripts/p_sau_bang_01_12.py`. Bảng: `results/thesis/tables/viega/p_sau_01_12.md`. |
| 5. Bảng tổng hợp giả thuyết; sắp chương 4 theo câu hỏi nghiên cứu | Chương 4 sắp lại thành 4.1 thiết lập, rồi 4.2 đến 4.5 ứng với bốn câu hỏi nghiên cứu, mỗi mục kết thúc bằng câu trả lời ngắn.<br>• **Phiên bản nhãn chính** là đáp án gốc. Mỗi bảng ghi rõ phiên bản nhãn.<br>• **Lịch sử đổi chiều theo nhãn** gom vào Mục 4.5.1 với Bảng 4.12 mới.<br>• **Bảng 4.14 mới** tổng hợp giả thuyết theo câu hỏi, gồm dữ liệu, nhãn và kết quả. Sổ ghi đầy đủ 26 giả thuyết ở Phụ lục A. |
| 6. Rút chương 2, chương 5; thống nhất thuật ngữ; thêm DOI | Chương 2 đổi tên thành "Cơ sở lý thuyết và các nghiên cứu liên quan" và còn 11 trang, trước là 13.<br>• Rút phần Transformer.<br>• Bỏ hình ví dụ dự đoán có chọn lọc.<br>• Bỏ các câu "Khóa luận dùng/cài đặt…" và đoạn giao thức đăng ký trước.<br>• Chow chỉ giải thích một lần ở 2.4.1.<br>Chương 5 còn khoảng 1,5 trang, mỗi câu hỏi hai đến ba câu. Thuật ngữ và tài liệu: xem mục dưới. |

### Phương pháp và tên gọi

| Nhận xét | Đã làm |
|---|---|
| "Tác tử" chỉ hai thứ | "Tác tử" chỉ còn nghĩa là cả hệ thống. Điểm trong bảng và hình gọi là "bộ gộp ba công cụ" và "bộ gộp năm công cụ". Đã sửa 7 hình. |
| Bốn cách gọi cho một hành động | Thống nhất là "gọi kiểm" trong chữ, hình và bảng thuật ngữ. |
| "Mô hình kiểm tra chéo" ở Bảng 4.1 | Đổi thành "Các mô hình giải khác". |
| Ký hiệu r_lặp | Đổi thành r_cạn, tức dự báo lời giải dùng cạn ngân sách, trong chữ và hai hình. |
| Từ tự đặt; dùng "hiệu chuẩn"; bỏ nhãn "1.0" | "Độ khớp" và "hiệu chỉnh" theo nghĩa calibration đổi thành "hiệu chuẩn".<br>Bỏ hẳn "1.0", "phát lại", "dò kỹ".<br>"Niêm phong" và "đạt giả" được giải thích ngay chỗ dùng lần đầu và trong bảng thuật ngữ.<br>Giữ Dò-trước, Dò-sau, Học, Chọn, Chấm, Dự trữ vì đã định nghĩa và dùng nhất quán; nếu đổi thì phải sửa mọi hình. |
| 3.5.4 thiếu công thức | Có hai công thức 3.8 và 3.9 cho giá trị dừng và quy hoạch động. |
| κ dùng trước khi định nghĩa | κ được định nghĩa trước công thức. |
| Chow giải thích ba lần; 5.1 lặp 4.8.2 | Chow chỉ còn ở 2.4.1. 3.3.2 chỉ dẫn lại. Chương 5 không lặp bảng số. |
| Tiêu đề dài, khẩu ngữ, trùng; 4.5 chỉ có một mục con | 2.4.3 thành "Gọi kiểm và cấp tính toán theo từng câu". 3.3.2 thành "Tác tử và quy tắc ngưỡng". Các tiêu đề trùng giữa chương 3 và 4 đã đổi. Không còn mục nào chỉ có một mục con. |
| Chú thích bảng quá dài trong danh sách bảng | Mọi bảng có chú thích dài đều có chú thích ngắn cho danh sách. |
| Bảng 4.4 có ô trống | Thay bằng Bảng 4.11 đủ ô: lợi ích theo bộ đề, độ chính xác, tỉ lệ gọi kiểm, số lần giải lại. Các số là trung bình qua 18 ô chi phí. |
| Bảng 4.1 gộp phần cứng và siêu tham số | Tách thành Bảng 4.1 "Mô hình và môi trường" và Bảng 4.2 "Siêu tham số và cách chọn". |

### Các điểm cần nói rõ thêm

| Nhận xét | Đã làm |
|---|---|
| Độ lệch do cách chọn câu kiểm | Nói ở 3.2.2, ở Mục 4.3 khi diễn giải mức tăng lên 0,808 và 0,832, và ở chương 5. |
| Dùng lại phần Chấm | Nói ở 4.1.4 và trong hạn chế ở chương 5. |
| Lý do biên 5 điểm | Mục 4.4.3: sai số chuẩn của hiệu giữa hai lần lấy mẫu đã khoảng 1,9 điểm ở 400 câu. |
| Mô tả tập 400 và 1.126 câu | Mục 4.4.3. Tập 400 gồm 196 câu VMMU và 204 câu MMMU-Pro. Tập 1.126 gồm 196 câu VMMU và 930 câu MMMU-Pro. |
| Gom kết quả bảo đảm mức sai | Bảng 4.9 gom 10 dòng, mỗi dòng ghi rõ tập chấm và phiên bản nhãn. |
| Self-consistency không cần nhãn | Nói ở 4.5.3. |
| Đánh đổi riêng tư khi gửi 26–39% câu ra ngoài | Nói ở 1.3 và 4.4.1. |
| Chi phí 1,26 lần | Ghi rõ là chưa tính việc nạp thêm bản đầy đủ của mô hình. |
| Ba con số thời gian 50, 71, 123 giây | Giải thích ba bối cảnh đo ở 4.5.3. |
| Chưa chạy trọn Hình 3.5 | Nói ở cuối chương 3, ở 4.1.3 và trong hạn chế. |
| Nhãn cùng nguồn | Có ở tóm tắt, đóng góp 2 và Mục 4.3.3: 0,661 với môn chưa có, 0,752 khi chuyển bộ đề. |
| Câu về GPU không xác định | Đổi thành "khác biệt nhỏ trong tính toán số thực giữa các lần chạy". |

### Tài liệu tham khảo và phần đầu

| Nhận xét | Đã làm |
|---|---|
| DOI và bản chính thức | Mọi mục có DOI đều ghi DOI. Gồm bốn bài ACL, VMMU, Nature DeepSeek-R1, JAIR. DeepSeek-R1 đổi sang tên bài đăng trên Nature. |
| Bài đang dẫn arXiv nhưng có bản hội nghị | NeurIPS, ICML và ICLR dùng trang kỷ yếu hoặc trang hội nghị chính thức. |
| Bài chỉ có arXiv | Giữ arXiv. |
| Danh sách tác giả | Ghi đủ khi không quá 10 tác giả; nhiều hơn thì ghi "et al.". Lugoloobi được ghi đủ bốn tác giả. |
| Sách | Ghi ISBN 978-0-13-461099-3. |
| Thiếu trích dẫn | Thêm McNemar 1947, Holm 1979, Efron 1979, scikit-learn, llama.cpp và Transformers. |
| Kiểm chứng | Mỗi mục mới được đối chiếu qua Crossref, trang kỷ yếu hoặc trang dự án. |
| Lời cam đoan chưa ghi ngày | Đã có dòng ngày, tháng 12 năm 2026. |
| Thiếu phụ lục | Phụ lục A mới có câu lệnh, 13 tệp kế hoạch niêm phong kèm mã băm, sổ 26 giả thuyết, đường dẫn kho mã. |

## 3. Số liệu mới tính trong đợt này

Mọi số khác lấy nguyên từ bản trước hoặc từ tệp kết quả đã có.

- **Xác suất đáp án**: AUROC trên mọi tập chấm, và 124 câu sai lọt qua trên 1.000 câu giữ ở bộ chuẩn tổng hợp. Có mã và bảng nêu ở mục 2.
- **Bảng giải lại tại chỗ**: trung bình qua 18 ô chi phí, lấy từ tệp kết quả của kế hoạch giải lại.
- **Kiểm tra lệch thứ tự phương án** trên 103 câu EXAMS-V.
- **Số câu Hóa** trong 103 câu đáp án chuẩn sai là 84, đếm lại từ `results/thesis/viega/label_audit_v1_0.json`.
