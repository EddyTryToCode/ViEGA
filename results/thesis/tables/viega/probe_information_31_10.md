# Bộ dò đọc được gì? (thăm dò 31/10/2026, không đăng ký trước)

## 1. Câu sai đoán được đến đâu? (chỉ dùng nhãn, không dùng bộ dò)

Tín hiệu nhị phân có nhiều giá trị trùng nên AUROC của chúng là cận dưới của thông tin thật.

| Dự đoán 'Qwen 8B tham lam sai' bằng | Tập | Số câu | AUROC |
|---|---|---|---|
| 4B sai | phần thử | 400 | 0,786 |
| Gemini sai | phần thử | 400 | 0,616 |
| 4B sai + Gemini sai (đếm) | phần thử | 400 | 0,811 |
| 4B sai | giữ riêng | 400 | 0,802 |
| Gemini sai | giữ riêng | 400 | 0,647 |
| 4B sai + Gemini sai (đếm) | giữ riêng | 400 | 0,826 |
| Chính 8B, lần lấy mẫu khác (E11, nhiệt độ 0,6) sai | giữ riêng | 930 | 0,842 |

Hai lần chạy 8B trùng đúng/sai ở 84.6% số câu; tỉ lệ sai 0.446 (tham lam), 0.419 (lấy mẫu).

E9 (120 câu, 3–4 lần lấy mẫu): dùng các lần khác của chính câu đó đoán lần còn lại, AUROC 0,888. 41 câu có cả đúng lẫn sai; tương quan trong câu ρ = 0,620.
Trần ước theo mô hình beta-nhị thức: nếu biết chính xác xác suất sai của từng câu, AUROC ≈ 0,945. Đây là giới hạn trên cho mọi tín hiệu chỉ theo câu như Dò-trước. Ước trên 130 câu ở nhiệt độ 0,6, không phải nhiệt độ 0.

## 2. Bản đồ thông tin trên dữ liệu phát triển (1160 câu; chỉ có 8/36 lớp đã lưu)

### AUROC đoán 'Qwen sai' theo vị trí và lớp (ngoài phần gấp; MMMU-Pro / VMMU)

| Vị trí | Lớp 6 | Lớp 12 | Lớp 16 | Lớp 20 | Lớp 24 | Lớp 28 | Lớp 32 | Lớp 36 |
|---|---|---|---|---|---|---|---|---|
| pre | 0,629 / 0,618 | 0,616 / 0,641 | 0,653 / 0,649 | 0,688 / 0,637 | 0,706 / 0,623 | 0,710 / 0,629 | 0,711 / 0,627 | 0,708 / 0,625 |
| r25 | 0,629 / 0,587 | 0,644 / 0,576 | 0,656 / 0,580 | 0,661 / 0,589 | 0,665 / 0,597 | 0,680 / 0,580 | 0,678 / 0,576 | 0,690 / 0,599 |
| r50 | 0,692 / 0,611 | 0,669 / 0,596 | 0,657 / 0,594 | 0,681 / 0,603 | 0,651 / 0,615 | 0,662 / 0,591 | 0,638 / 0,568 | 0,676 / 0,599 |
| r75 | 0,649 / 0,599 | 0,628 / 0,601 | 0,672 / 0,610 | 0,680 / 0,635 | 0,693 / 0,654 | 0,676 / 0,642 | 0,639 / 0,627 | 0,695 / 0,610 |
| end | 0,745 / 0,681 | 0,767 / 0,709 | 0,772 / 0,710 | 0,777 / 0,708 | 0,781 / 0,692 | 0,774 / 0,686 | 0,771 / 0,696 | 0,775 / 0,684 |

### Đối chứng dương: trạng thái có chứa những thứ chắc chắn phải có không? (lớp 28 và 16, ngoài phần gấp)

Mức đoán theo lớp đông nhất: môn 0,144; đáp án cuối của mô hình 0,250; đáp án đúng 0,214.

| Lớp, vị trí | Môn học | Đáp án cuối mô hình sẽ chọn | Đáp án đúng | Độ dài suy nghĩ (Spearman) |
|---|---|---|---|---|
| Lớp 28, pre | 0,910 | 0,235 | 0,225 | 0,643 |
| Lớp 28, r25 | 0,588 | 0,214 | 0,211 | 0,810 |
| Lớp 28, r50 | 0,542 | 0,222 | 0,211 | 0,840 |
| Lớp 28, r75 | 0,496 | 0,233 | 0,205 | 0,869 |
| Lớp 28, end | 0,749 | 0,862 | 0,451 | 0,898 |
| Lớp 16, pre | 0,892 | 0,225 | 0,203 | 0,608 |
| Lớp 16, r25 | 0,535 | 0,223 | 0,194 | 0,849 |
| Lớp 16, r50 | 0,511 | 0,226 | 0,224 | 0,857 |
| Lớp 16, r75 | 0,467 | 0,263 | 0,192 | 0,873 |
| Lớp 16, end | 0,841 | 0,375 | 0,260 | 0,924 |

### Nhãn xáo trộn (phải quanh 0,5 nếu quy trình không rò)

Dò-trước, 3 lần xáo: 0,495, 0,510, 0,497.

### Có cấu trúc phi tuyến mà hồi quy logistic bỏ sót không? (giảm còn 64 chiều, học PCA trong từng gấp)

| Trạng thái | Logistic | Gradient boosting | SVM RBF |
|---|---|---|---|
| Trước khi nghĩ, lớp 28 | 0,702 / 0,612 | 0,650 / 0,605 | 0,688 / 0,609 |
| Sau khi nghĩ, lớp 16 | 0,758 / 0,700 | 0,734 / 0,695 | 0,764 / 0,698 |

### Dò-trước đọc gì trong cùng môn, và có phân biệt được lỗi của Qwen với lỗi của Gemini không?

- Dò-trước, MMMU-Pro: AUROC gộp 0,710, trung bình trong từng môn (11 môn) 0,616.
- Dò-trước, VMMU: AUROC gộp 0,629, trung bình trong từng môn (7 môn) 0,604.
- Dò-sau, MMMU-Pro: AUROC gộp 0,772, trung bình trong từng môn (11 môn) 0,764.
- Dò-sau, VMMU: AUROC gộp 0,710, trung bình trong từng môn (7 môn) 0,696.
- Cùng trạng thái trước khi nghĩ: đoán Qwen sai 0,710 / 0,629; đoán **Gemini** sai 0,684 / 0,663; điểm bộ dò Qwen đoán Gemini sai 0,659 / 0,667 (MMMU-Pro / VMMU).
- Cùng trạng thái sau khi nghĩ: đoán Qwen sai 0,772 / 0,710; đoán **Gemini** sai 0,632 / 0,696; điểm bộ dò Qwen đoán Gemini sai 0,622 / 0,638 (MMMU-Pro / VMMU).

## 3. Hai lần chạy bất đồng: tín hiệu dùng được thật, không cần đáp án (`scripts/explore_run_agreement_31_10.py`)

Chỉ dùng chữ cái trả lời và nhãn trên các câu giữ riêng, không chấm bộ dò nào, không chọn phương pháp nào.

| Tín hiệu | Số câu | AUROC đoán sai | Ghi chú |
|---|---|---|---|
| Lần chạy khác có đáp án khác (tham lam so với E11) | 930 | 0,690 | P(sai \| khác) = 0,777; P(sai \| giống) = 0,315; khác nhau ở 28,4% câu; lần chạy thêm tốn trung bình 3.747 token |
| Một lần chạy thêm (E9) | 120 × 4 | 0,633 | Nhiệt độ 0,6 |
| Hai lần chạy thêm (E9) | 120 × 4 | 0,645 | |
| Ba lần chạy thêm (E9) | 120 × 4 | 0,659 | |

Con số 0,842 ở mục 1 cần biết đáp án đúng nên không triển khai được. P(sai | giống) = 0,315 cho thấy mô hình **lặp lại cùng một đáp án sai** ở nhiều câu, nên bất đồng không bắt được các lỗi này.

## 4. Cùng trạng thái trước khi nghĩ: đoán lỗi của trả lời thẳng hay lỗi sau khi nghĩ? (`scripts/explore_direct_vs_thinking_31_10.py`)

| Bộ đề | Số câu | Đúng khi trả lời thẳng | Đúng sau khi nghĩ | Giữ nguyên chữ cái | Lớp 28: đoán sai khi trả lời thẳng | Lớp 28: đoán sai sau khi nghĩ |
|---|---|---|---|---|---|---|
| MMMU-Pro | 400 | 0,325 | 0,555 | 0,395 | 0,637 | 0,711 |
| VMMU | 170 | 0,424 | 0,635 | 0,559 | 0,462 | 0,701 |

Trái với giả thuyết "suy nghĩ làm bộ dò mất tín hiệu". Hệ quả: nhãn "trả lời thẳng có sai không" là nhãn yếu tồi, loại hướng nhãn yếu quy mô lớn. VMMU chỉ có 170 câu có phân phối trả lời thẳng trong tập này.

## Đọc kết quả
- Quan sát: trạng thái trước khi nghĩ giải mã được môn học (0,910 so với mức nền 0,144) và độ dài suy nghĩ (Spearman 0,643), nhưng không giải mã được đáp án mô hình sẽ chọn (0,235 so với 0,250) hay đáp án đúng (0,225 so với 0,214). Sau khi nghĩ, lớp 28 giải mã đáp án của chính mô hình ở mức 0,862.
- Quan sát: từ lớp 24 trở lên AUROC gần phẳng (MMMU-Pro), phi tuyến không hơn; nhãn xáo trộn quanh 0,5.
- Diễn giải: bộ dò trước khi nghĩ đo chủ đề và độ khó, chưa có thông tin về đáp án. Giới hạn nằm ở **thời điểm đọc**, không ở lớp hay kiểu bộ phân loại.
- Hạn chế: chỉ có 8/36 lớp; "không giải mã được" với 1.160 câu và bộ phân loại tuyến tính chưa chứng minh là không có; trung bình trong từng môn của MMMU-Pro chỉ tính trên 11 môn ≥ 15 câu; E9 ở nhiệt độ 0,6.
