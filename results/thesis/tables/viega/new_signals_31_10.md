# Tín hiệu mới không cần GPU (thăm dò 31/10/2026, chỉ dữ liệu phát triển)

1160 câu. Số trong bảng là AUROC đoán Qwen sai, ngoài phần gấp; các ô hai số là MMMU-Pro / VMMU. KTC bootstrap 1.000 lần theo câu.

## Mốc so

| Tín hiệu | Chi phí | MMMU-Pro | VMMU | Trong cùng môn | Đoán Gemini sai | Qwen − Gemini | Hiệu với mốc so, MMMU-Pro [KTC 95%] | Hiệu với mốc so, VMMU [KTC 95%] |
|---|---|---|---|---|---|---|---|---|
| Dò-trước | 1 lượt đọc đề | 0,710 | 0,629 | 0,616 / 0,604 | 0,659 / 0,667 | +0.051 / -0.038 | — | — |
| Dò-sau | cả lời giải + 1 lượt đọc lại | 0,772 | 0,710 | 0,764 / 0,696 | 0,622 / 0,638 | +0.151 / +0.072 | — | — |
| Độ dài suy nghĩ | cả lời giải | 0,687 | 0,684 | 0,815 / 0,690 | 0,530 / 0,566 | +0.156 / +0.118 | — | — |
| 1 − Độ tự tin | cả lời giải + 1 lượt đọc lại | 0,714 | 0,687 | 0,775 / 0,670 | 0,559 / 0,564 | +0.154 / +0.124 | — | — |

## Ý của người đi trước: entropy theo giai đoạn và tại từ chuyển ý (LEAD, V-STAR, RTWI)

Mốc so: Dò-trước cộng biết câu đã xong chưa và số token đã dùng ở mốc N.

| Tín hiệu | Chi phí | MMMU-Pro | VMMU | Trong cùng môn | Đoán Gemini sai | Qwen − Gemini | Hiệu với mốc so, MMMU-Pro [KTC 95%] | Hiệu với mốc so, VMMU [KTC 95%] |
|---|---|---|---|---|---|---|---|---|
| Mốc so ở 256 token | 256 token | 0,713 | 0,634 | 0,618 / 0,611 | 0,659 / 0,667 | +0.054 / -0.033 | — | — |
| Thêm entropy, 256 token | 256 token | 0,717 | 0,623 | 0,635 / 0,593 | 0,670 / 0,666 | +0.047 / -0.043 | +0.004 [-0.012; +0.019] | -0.011 [-0.027; +0.004] |
| Mốc so ở 512 token | 512 token | 0,706 | 0,636 | 0,626 / 0,611 | 0,656 / 0,669 | +0.050 / -0.033 | — | — |
| Thêm entropy, 512 token | 512 token | 0,714 | 0,635 | 0,673 / 0,601 | 0,677 / 0,663 | +0.037 / -0.028 | +0.008 [-0.015; +0.028] | -0.001 [-0.019; +0.018] |
| Mốc so ở 1024 token | 1024 token | 0,705 | 0,643 | 0,649 / 0,623 | 0,632 / 0,668 | +0.073 / -0.025 | — | — |
| Thêm entropy, 1024 token | 1024 token | 0,749 | 0,629 | 0,719 / 0,599 | 0,667 / 0,641 | +0.082 / -0.012 | +0.044 [+0.019; +0.071] | -0.014 [-0.036; +0.008] |
| Entropy cả lời giải + Dò-sau | cả lời giải + 1 lượt | 0,780 | 0,702 | 0,769 / 0,690 | 0,636 / 0,631 | +0.144 / +0.070 | +0.007 [-0.006; +0.021] | -0.008 [-0.019; +0.003] |

## Ý mới của mình

### Độ lệch độ dài: lời giải dài hơn hẳn mức trang đề dự đoán

| Tín hiệu | Chi phí | MMMU-Pro | VMMU | Trong cùng môn | Đoán Gemini sai | Qwen − Gemini | Hiệu với mốc so, MMMU-Pro [KTC 95%] | Hiệu với mốc so, VMMU [KTC 95%] |
|---|---|---|---|---|---|---|---|---|
| Độ lệch độ dài (một mình) | cả lời giải + 1 lượt đọc đề | 0,678 | 0,637 | 0,719 / 0,641 | 0,501 / 0,485 | +0.177 / +0.151 | — | — |
| Dò-trước + độ dài | cả lời giải + 1 lượt đọc đề, không đọc lại | 0,739 | 0,669 | 0,754 / 0,657 | 0,609 / 0,658 | +0.131 / +0.011 | -0.033 [-0.074; +0.006] | -0.041 [-0.072; -0.014] |
| Dò-trước + độ dài + độ lệch | như trên | 0,768 | 0,674 | 0,761 / 0,658 | 0,605 / 0,613 | +0.164 / +0.061 | -0.004 [-0.036; +0.028] | -0.036 [-0.064; -0.011] |

Hiệu ở hai dòng cuối so với **Dò-sau**: nếu ngang nhau thì không cần lượt đọc lại lời giải.

### Hình dạng phân phối đáp án sau khi nghĩ, ngoài đáp án cao nhất

| Tín hiệu | Chi phí | MMMU-Pro | VMMU | Trong cùng môn | Đoán Gemini sai | Qwen − Gemini | Hiệu với mốc so, MMMU-Pro [KTC 95%] | Hiệu với mốc so, VMMU [KTC 95%] |
|---|---|---|---|---|---|---|---|---|
| Biên log và phần còn lại | cả lời giải + 1 lượt | 0,725 | 0,696 | 0,786 / 0,668 | 0,574 / 0,615 | +0.150 / +0.081 | +0.011 [-0.016; +0.036] | +0.009 [-0.013; +0.032] |
| Dò-sau + phần còn lại | cả lời giải + 1 lượt | 0,782 | 0,709 | 0,793 / 0,692 | 0,616 / 0,637 | +0.166 / +0.073 | +0.010 [-0.003; +0.023] | -0.000 [-0.014; +0.012] |

### Đáp án ổn định khi nào: ép trả lời ở các mốc 0, 256, 512, 1.024, 2.048 token (đã lưu)

Có dữ liệu mốc cho 1160/1160 câu; câu không có giữ số 0.

| Tín hiệu | Chi phí | MMMU-Pro | VMMU | Trong cùng môn | Đoán Gemini sai | Qwen − Gemini | Hiệu với mốc so, MMMU-Pro [KTC 95%] | Hiệu với mốc so, VMMU [KTC 95%] |
|---|---|---|---|---|---|---|---|---|
| Quỹ đạo đáp án ép (cần đáp án cuối) | cả lời giải + nhiều lượt | 0,617 | 0,621 | 0,687 / 0,598 | 0,522 / 0,574 | +0.095 / +0.047 | -0.070 [-0.123; -0.017] | -0.063 [-0.110; -0.012] |
| Dò-sau + quỹ đạo | cả lời giải + nhiều lượt | 0,772 | 0,710 | 0,788 / 0,693 | 0,611 / 0,638 | +0.161 / +0.072 | -0.000 [-0.016; +0.015] | +0.000 [-0.011; +0.011] |

### Quãng đường trạng thái đi trong lúc nghĩ (vector sau − trước)

| Tín hiệu | Chi phí | MMMU-Pro | VMMU | Trong cùng môn | Đoán Gemini sai | Qwen − Gemini | Hiệu với mốc so, MMMU-Pro [KTC 95%] | Hiệu với mốc so, VMMU [KTC 95%] |
|---|---|---|---|---|---|---|---|---|
| Vector sau − trước, lớp 16 | cả lời giải + 1 lượt | 0,776 | 0,715 | 0,780 / 0,701 | 0,612 / 0,641 | +0.164 / +0.074 | +0.003 [-0.008; +0.014] | +0.005 [-0.003; +0.013] |
| Vector sau − trước, lớp 28 | cả lời giải + 1 lượt | 0,780 | 0,677 | 0,796 / 0,657 | 0,649 / 0,637 | +0.131 / +0.041 | +0.008 [-0.023; +0.039] | -0.033 [-0.061; -0.008] |
| Độ dài và góc của quãng đường (16 số) | cả lời giải + 1 lượt | 0,723 | 0,689 | 0,767 / 0,672 | 0,564 / 0,612 | +0.159 / +0.076 | +0.036 [-0.009; +0.081] | +0.005 [-0.024; +0.035] |


## Kiểm tra lại (kiểm định chéo lồng nhau, lặp 5 lần; `scripts/explore_prefix_stability_31_10.py`, `scripts/explore_prefix_entropy_31_10.py`)

**Sửa cách đọc:** tập X của VMMU được chọn vì hết ngân sách (72% câu chạm trần, tỉ lệ sai 0,59, trung vị 12.005 token) nên không đại diện. Số "VMMU" ở trên bị X kéo xuống; từ đây chỉ chấm trên MMMU-Pro phần thử (M, 400 câu) và VMMU H (H, 210 câu). X vẫn dùng để học.

| Tín hiệu | M | H | Đoán Gemini M / H | Hiệu [KTC 95%] M | Hiệu [KTC 95%] H |
|---|---|---|---|---|---|
| Dò-trước | 0,701 | 0,696 | 0,663 / 0,696 | | |
| Dò-sau | 0,763 | 0,783 | 0,618 / 0,586 | | |
| Mốc so 1.024 token (Dò-trước, xong chưa, số token) | 0,699 | 0,712 | 0,636 / 0,667 | | |
| Mốc so + entropy, 1.024 token | 0,742 | 0,724 | 0,664 / 0,643 | +0,044 [+0,020; +0,072] so với mốc so | +0,012 [−0,016; +0,039] |
| Mốc so 2.048 token | 0,711 | 0,727 | 0,624 / 0,674 | | |
| Mốc so + entropy, 2.048 token | 0,751 | 0,736 | 0,653 / 0,627 | +0,041 [+0,013; +0,071] so với mốc so; −0,012 [−0,049; +0,026] so với Dò-sau | +0,005 [−0,022; +0,031]; −0,049 [−0,091; −0,004] so với Dò-sau |
| Chỉ entropy (11 số, không bộ dò), 1.024 token | 0,730 | 0,692 | 0,638 / 0,555 | | |
| Chỉ entropy, 2.048 token | 0,740 | 0,716 | 0,624 / 0,568 | | |
| Dò-trước + độ dài tương đối theo môn, cả lời giải, không đọc lại | 0,752 | 0,761 | 0,624 / 0,643 | −0,011 [−0,048; +0,025] so với Dò-sau | −0,024 [−0,062; +0,016] so với Dò-sau |

Học trên bộ này, chấm bộ kia, ở mốc 2.048 token:

| Học → chấm | Dò-trước | Mốc so | + entropy | Dò-sau |
|---|---|---|---|---|
| M → H | 0,666 | 0,708 | 0,729 | 0,717 |
| H → M | 0,659 | 0,700 | 0,734 | 0,723 |

Hai lần chạy trên VMMU H (210 câu), chia theo Dò-sau cao/thấp: thấp + giống P(sai) = 0,138 (94 câu); cao + giống 0,457 (70); thấp + khác 0,364 (11); cao + khác 0,800 (35).

Token trung bình ở M + H: ước khoảng 880 khi dừng ở 1.024 và khoảng 1.500 khi dừng ở 2.048; cả lời giải ≈ 4.700. Chưa tính lại riêng M + H (bảng trên có X kéo lên).
