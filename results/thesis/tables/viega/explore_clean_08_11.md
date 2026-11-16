# KHÁM PHÁ 08/11: nhãn sạch hơn cho EXAMS-V cũ, đọc lại kết quả 02/11, và hai ý cải tiến tác tử

## A. Đáp án chuẩn của 500 câu EXAMS-V cũ (Gemini gọi ngày 08/11, cùng mô hình và tham số với câu dự trữ)

Có câu trả lời Gemini: 499 / 500. Qwen bị tính sai 145 câu; Gemini bị tính sai 67 câu (13.4%). Qwen = Gemini ≠ đáp án chuẩn: 46 câu (32% số câu Qwen bị tính sai); Qwen viết sai dạng đáp án: 19 câu.

| Môn | Câu | Qwen bị tính sai | Qwen = Gemini ≠ đáp án chuẩn |
|---|---|---|---|
| Biology | 47 | 17 | 3 |
| Chemistry | 180 | 84 | 39 |
| Physics | 169 | 36 | 4 |
| Science | 104 | 8 | 0 |

## B. Đọc lại phần Chấm ngày 02/11 với nhãn sạch hơn (điểm đã lưu, không học lại)

Câu nghi đáp án chuẩn sai: VMMU 10, EXAMS-V 46, MMMU-Pro 24.

| Bộ | Nhãn | Câu | Qwen sai | Số token | Entropy kiểu DeepConf | Dò-trước | Chữ của lời giải | Tự chấm | Dò-sau | Tác tử một lượt đọc |
|---|---|---|---|---|---|---|---|---|---|---|
| EXAMS-V | Như đã chấm | 500 | 0.290 | 0.523 | 0.598 | 0.655 | 0.685 | 0.738 | 0.741 | 0.732 |
| EXAMS-V | Sửa đáp án nghi sai (tính là Qwen đúng) | 481 | 0.166 | 0.727 | 0.790 | 0.734 | 0.805 | 0.789 | 0.778 | 0.828 |
| EXAMS-V | Bỏ câu nghi ngờ | 435 | 0.184 | 0.712 | 0.784 | 0.735 | 0.807 | 0.804 | 0.791 | 0.834 |
| VMMU | Như đã chấm | 417 | 0.242 | 0.662 | 0.735 | 0.765 | 0.776 | 0.730 | 0.784 | 0.804 |
| VMMU | Sửa đáp án nghi sai (tính là Qwen đúng) | 417 | 0.218 | 0.655 | 0.748 | 0.777 | 0.785 | 0.735 | 0.790 | 0.814 |
| VMMU | Bỏ câu nghi ngờ | 407 | 0.224 | 0.660 | 0.750 | 0.781 | 0.790 | 0.741 | 0.796 | 0.821 |

| Nhãn | Giả thuyết 1: AURC tác tử − Dò-sau, gộp VMMU + EXAMS-V [KTC 95%, lấy mẫu lại theo đề] | Dò-sau − entropy, AUROC, EXAMS-V | Bảo đảm trên EXAMS-V, mức 10 / 15 / 20 / 30%: sai thực tế |
|---|---|---|---|
| Như đã chấm | +0.0118 [-0.0035; +0.0300] | +0.143 [+0.086; +0.202] | 0.163 / 0.201 / 0.229 / 0.277 |
| Sửa đáp án nghi sai (tính là Qwen đúng) | -0.0075 [-0.0168; +0.0009] | -0.013 [-0.065; +0.044] | 0.038 / 0.077 / 0.100 / 0.151 |
| Bỏ câu nghi ngờ | -0.0069 [-0.0159; +0.0022] | +0.007 [-0.046; +0.066] | 0.043 / 0.085 / 0.111 / 0.167 |

## C. Ý cải tiến 1: học bộ dò và bộ gộp trên nhãn đã làm sạch (đánh giá trên 695 câu dự trữ)

Dữ liệu học 3710 câu, có câu trả lời Gemini 3691; câu nghi đáp án chuẩn sai 196 (EXAMS-V cũ 46).

| Học trên | Dò-sau: nhãn như đã chấm / sửa / bỏ nghi ngờ | Tác tử: như đã chấm / sửa / bỏ nghi ngờ | Dò-sau học không có EXAMS-V cũ (cùng cách làm sạch): như đã chấm / sửa / bỏ |
|---|---|---|---|
| Nhãn như đã chấm (3710 câu) | 0.848 / 0.808 / 0.851 | 0.849 / 0.845 / 0.877 | 0.694 / 0.849 / 0.851 |
| Sửa đáp án nghi sai (3691 câu) | 0.665 / 0.869 / 0.867 | 0.706 / 0.887 / 0.887 | 0.619 / 0.854 / 0.850 |
| Bỏ câu nghi ngờ (3495 câu) | 0.730 / 0.867 / 0.871 | 0.744 / 0.886 / 0.889 | 0.645 / 0.855 / 0.853 |

## D. Ý cải tiến 2: hiệu chỉnh lại bộ gộp có Gemini trên nhãn kiểm toán của bộ đề mới (câu dự trữ, nhãn như đã chấm)

Mỗi lần rút: lấy ngẫu nhiên m câu có nhãn, học hồi quy logistic trên (logit P(sai), Gemini khác Qwen) và (logit P(sai)) chỉ từ m câu đó; đo trên các câu còn lại. 200 lần rút.

| Nhãn kiểm toán | NLL tác tử + Gemini: bộ gộp đã khóa / hiệu chỉnh lại | Hiệu NLL ở 30%, bất định − ngẫu nhiên: bộ gộp đã khóa / hiệu chỉnh lại | Tỉ lệ lần rút hiệu chỉnh lại thắng ngẫu nhiên |
|---|---|---|---|
| 25 | 0.355 / 0.368 | +0.0336 / -0.0081 | 95% |
| 50 | 0.355 / 0.331 | +0.0337 / -0.0107 | 98% |
| 100 | 0.355 / 0.318 | +0.0344 / -0.0112 | 99% |
