# KHÁM PHÁ 08/11: sau khi chấm câu dự trữ một lần (nhãn dự trữ đã mở; không đổi bảng xác nhận)

## 0. Câu trùng giữa 500 câu EXAMS-V cũ và câu dự trữ

Dấu vân ảnh 256 bit (dHash), mỗi câu dự trữ so với câu cũ gần nhất: khoảng cách nhỏ nhất 20, trung vị 71; ≤ 10 bit: 0 câu; ≤ 30 bit: 6 câu. Xem bằng mắt các cặp gần nhất: câu khác nhau, chỉ cùng khuôn trình bày (cùng nguồn đề). Không có câu trùng; giả thuyết 3 đo giá trị của nhãn cùng nguồn đề, không phải học thuộc câu.

## 1. Chất lượng nhãn và phép so với Gemini

'Không tách được' = đáp án Qwen sau chuẩn hóa không cùng dạng với đáp án chuẩn (chữ cái hay số; thường vì Qwen viết nội dung phương án, ví dụ 'K' từ 'KNO3'); những câu này bị tính là sai. 'Cùng sai một đáp án' = Qwen và Gemini trả lời giống nhau mà khác đáp án chuẩn (nghi đáp án chuẩn sai).

| Bộ | Câu | Qwen sai | Không tách được | Có Gemini | Gemini khác Qwen | Qwen sai khi giống / khi khác | Cùng sai một đáp án (% số câu Qwen sai) | Cả hai đúng mà bị tính khác |
|---|---|---|---|---|---|---|---|---|
| VMMU, Chấm | 417 | 0.242 | 0.5% | 100.0% | 0.235 | 0.031 / 0.929 | 9 (8.9%) | 0 |
| MMMU-Pro, Chấm phụ | 500 | 0.444 | 0.8% | 98.8% | 0.431 | 0.085 / 0.901 | 24 (10.8%) | 4 |
| EXAMS-V cũ (500) | 500 | 0.290 | 3.8% | 0.0% | -- | -- | 0 (0.0%) | -- |
| EXAMS-V dự trữ | 695 | 0.209 | 1.4% | 100.0% | 0.132 | 0.111 / 0.848 | 67 (46.2%) | 0 |

Đặc trưng 'Gemini khác Qwen' của dữ liệu học dùng cách so cũ (chỉ bỏ khoảng trắng, viết hoa): 1161 câu khác nhau, trong đó 18 câu chỉ khác ở ký tự lạ (cách so của câu dự trữ coi là giống). Hai cách so lệch nhau ở những câu này.

## 2. Vì sao chọn câu gửi Gemini theo độ bất định không làm NLL tốt hơn trên câu dự trữ

Tính lại đúng phép thử đã chấm: hiệu NLL ở 30% +0.0340 [+0.0044; +0.0640] (bảng đã chấm: +0,0340). Phép thử so mức lợi của Gemini trên câu được chọn với mức lợi trung bình: hiệu = 30% × (lợi trung bình − lợi trên câu được chọn).

| | Câu | Qwen sai thực tế | P(sai) trung bình, tác tử | P(sai) trung bình, tác tử + Gemini | Đổi NLL khi thêm Gemini |
|---|---|---|---|---|---|
| Mọi câu | 695 | 0.209 | 0.186 | 0.154 | -0.020 |
| Gemini giống Qwen | 603 | 0.111 | 0.156 | 0.046 | +0.063 |
| Gemini khác Qwen | 92 | 0.848 | 0.379 | 0.856 | -0.563 |
| 30% câu bất định nhất | 208 | 0.510 | 0.398 | 0.341 | +0.093 |
|   trong đó giống | 140 | 0.343 | 0.377 | 0.079 | +0.321 |
|   trong đó khác | 68 | 0.853 | 0.440 | 0.878 | -0.376 |

So với dữ liệu học của bộ gộp (Qwen sai khi Gemini giống / khác): VMMU 0.039 / 0.929; MMMU-Pro 0.098 / 0.897.

**Khám phá: hiệu chỉnh lại trên chính bộ đề mới** (hồi quy logistic trên logit P(sai) và 'Gemini khác', học chéo hai nửa câu dự trữ, 20 lần):

| Cách | NLL tác tử | NLL tác tử + Gemini mọi câu | AUROC tác tử + Gemini | Hiệu NLL ở 30%, bất định − ngẫu nhiên [KTC 95%] | p một phía |
|---|---|---|---|---|---|
| Bộ gộp đã khóa (học trên VMMU + MMMU-Pro) | 0.375 | 0.355 | 0.886 | +0.0340 [+0.0044; +0.0640] | 0.986 |
| Hiệu chỉnh lại trên EXAMS-V (chéo) | 0.368 | 0.299 | 0.899 | -0.0116 [-0.0270; +0.0037] | 0.069 |
| Bộ gộp đã khóa, bỏ câu qwen không tách được đáp án (685 câu) | 0.364 | 0.357 | 0.879 | +0.0344 [+0.0037; +0.0646] | 0.986 |
| Bộ gộp đã khóa, bỏ thêm câu qwen và gemini cùng sai một đáp án (cận trên của ảnh hưởng nhãn sai) (618 câu) | 0.262 | 0.098 | 0.992 | -0.0581 [-0.0787; -0.0369] | 0.000 |

## 3. Hai câu không có vị trí "{" (đều sai): cận dưới của ba giả thuyết nếu đưa lại vào

Trường hợp xấu nhất: hai câu nhận điểm rủi ro thấp nhất ở Dò-sau (bản chính) và cao nhất ở phương pháp so sánh.

| Giả thuyết | Hiệu đã chấm (695 câu) | Hiệu xấu nhất (697 câu) |
|---|---|---|
| 1. Dò-sau hơn entropy | +0.2761 | +0.2587 |
| 2. Dò-sau hơn số token | +0.3328 | +0.3147 |
| 3. Dò-sau học có EXAMS-V cũ hơn không có | +0.1540 | +0.1383 |

## 4. Kiểm toán: 200 lần rút ngẫu nhiên tập kiểm toán trên câu dự trữ (bảng đã chấm dùng một lần rút cố định)

Giữ / sai / tỉ lệ lần rút có sai thực tế vượt mức cho phép, đo trên các câu ngoài tập kiểm toán. Không kiểm toán: ngưỡng từ dữ liệu học, đo trên mọi câu dự trữ.

| Mức | Không kiểm toán, học có EXAMS-V cũ | Không kiểm toán, học không có EXAMS-V cũ | Nhãn người | Clopper–Pearson | PPI, Gemini mọi câu | PPI nửa lượt Gemini |
|---|---|---|---|---|---|---|
| 10% | 0.66 / 0.063 | 0.72 / 0.131 | 25 | 0.00 / 0.000 / 0% | 0.53 / 0.067 / 32% | 0.50 / 0.058 / 17% |
| 10% |  |  | 50 | 0.10 / 0.011 / 1% | 0.41 / 0.049 / 11% | 0.36 / 0.044 / 7% |
| 10% |  |  | 100 | 0.26 / 0.029 / 2% | 0.55 / 0.061 / 8% | 0.36 / 0.043 / 4% |
| 20% | 0.88 / 0.145 | 0.92 / 0.173 | 25 | 0.33 / 0.042 / 0% | 0.75 / 0.114 / 9% | 0.55 / 0.085 / 8% |
| 20% |  |  | 50 | 0.64 / 0.082 / 0% | 0.83 / 0.127 / 5% | 0.58 / 0.088 / 3% |
| 20% |  |  | 100 | 0.82 / 0.120 / 2% | 0.87 / 0.140 / 4% | 0.75 / 0.120 / 2% |
| 30% | 0.99 / 0.199 | 1.00 / 0.205 | 25 | 0.74 / 0.112 / 0% | 0.93 / 0.175 / 0% | 0.87 / 0.161 / 0% |
| 30% |  |  | 50 | 0.91 / 0.160 / 0% | 0.97 / 0.191 / 0% | 0.88 / 0.172 / 0% |
| 30% |  |  | 100 | 0.98 / 0.193 / 0% | 0.99 / 0.204 / 0% | 0.99 / 0.202 / 0% |

## 5. Đường học: Dò-sau trên câu dự trữ theo số câu EXAMS-V cũ có nhãn đưa vào dữ liệu học

Cùng bộ dò (lớp 24 ở "{", C = 0,001); 5 lần lấy mẫu con mỗi mức (1 lần ở 0 và 500).

| Câu EXAMS-V có nhãn | AUROC | AURC |
|---|---|---|
| 0 | 0.694 | 0.137 |
| 50 | 0.767 (±0.042) | 0.098 |
| 100 | 0.819 (±0.010) | 0.074 |
| 200 | 0.834 (±0.007) | 0.071 |
| 300 | 0.843 (±0.004) | 0.068 |
| 500 | 0.848 | 0.066 |

