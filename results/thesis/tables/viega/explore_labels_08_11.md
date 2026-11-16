# KHÁM PHÁ 08/11: đáp án chuẩn của EXAMS-V và độ vững của kết quả câu dự trữ (nhãn dự trữ đã mở; không đổi bảng xác nhận)

Kiểm tay (trợ lý AI, cần tác giả xem lại) 24 câu rút ngẫu nhiên trong 67 câu Qwen và Gemini cùng một đáp án khác đáp án chuẩn: đáp án chuẩn sai 20, đúng 2, có tranh cãi 2. Đáp án chuẩn lấy nguyên cột answer_key của MBZUAI/EXAMS-V; hai lần tải độc lập (02/11 và 07/11) khớp nhau ở cả 1.197 câu.

Trên 695 câu dự trữ, Qwen bị tính sai 145 câu; trong đó 67 câu (46%) là Qwen và Gemini cùng một đáp án khác đáp án chuẩn, 10 câu Qwen không ghi chữ cái.

## Câu nghi đáp án chuẩn sai nằm ở đâu

| Môn | Phần gốc của EXAMS-V | Câu | Qwen bị tính sai | Qwen = Gemini ≠ đáp án chuẩn |
|---|---|---|---|---|
| Chemistry | train | 100 | 50 | 33 |
| Chemistry | validation | 47 | 24 | 16 |
| Physics | test | 404 | 54 | 15 |
| Physics | train | 44 | 6 | 1 |
| Physics | validation | 39 | 6 | 2 |
| Science | train | 21 | 4 | 0 |
| Science | validation | 40 | 1 | 0 |

## Các kết luận với nhãn sạch hơn

| Nhãn | Câu | Qwen sai | Số token | Entropy kiểu DeepConf | Dò-trước | Chữ của lời giải | Tự chấm | Dò-sau | Dò-sau, học không có EXAMS-V cũ | Tác tử |
|---|---|---|---|---|---|---|---|---|---|---|
| Như đã chấm | 695 | 0.209 | 0.515 | 0.572 | 0.800 | 0.785 | 0.748 | 0.848 | 0.694 | 0.849 |
| Bỏ câu Qwen không ghi chữ cái | 685 | 0.197 | 0.534 | 0.589 | 0.797 | 0.788 | 0.760 | 0.842 | 0.703 | 0.847 |
| Sửa đáp án: Qwen = Gemini ≠ đáp án chuẩn tính là Qwen đúng | 685 | 0.099 | 0.785 | 0.809 | 0.697 | 0.818 | 0.842 | 0.808 | 0.849 | 0.845 |
| Bỏ cả hai nhóm nghi ngờ | 618 | 0.110 | 0.773 | 0.804 | 0.747 | 0.839 | 0.852 | 0.851 | 0.851 | 0.877 |

| Nhãn | GT1: Dò-sau − entropy | GT2: Dò-sau − số token | GT3: Dò-sau có − không có EXAMS-V cũ | AURC tác tử − Dò-sau | Gemini, NLL ở 30%: bất định − ngẫu nhiên [KTC], p | Bảo đảm không kiểm toán, mức 10 / 20 / 30%: sai thực tế |
|---|---|---|---|---|---|---|
| Như đã chấm | +0.276 [+0.213; +0.341] | +0.333 [+0.262; +0.404] | +0.154 [+0.108; +0.202] | -0.001 [-0.006; +0.005] | +0.034 [+0.004; +0.064], p = 0.99 | 0.063 / 0.145 / 0.199 |
| Bỏ câu Qwen không ghi chữ cái | +0.252 [+0.185; +0.319] | +0.308 [+0.239; +0.381] | +0.138 [+0.093; +0.187] | -0.002 [-0.007; +0.003] | +0.034 [+0.004; +0.065], p = 0.99 | 0.057 / 0.137 / 0.188 |
| Sửa đáp án: Qwen = Gemini ≠ đáp án chuẩn tính là Qwen đúng | -0.002 [-0.051; +0.053] | +0.023 [-0.044; +0.093] | -0.041 [-0.069; -0.010] | -0.004 [-0.007; -0.001] | -0.064 [-0.083; -0.044], p = 0.00 | 0.022 / 0.063 / 0.095 |
| Bỏ cả hai nhóm nghi ngờ | +0.047 [+0.000; +0.099] | +0.078 [+0.012; +0.149] | +0.000 [-0.023; +0.027] | -0.003 [-0.006; -0.000] | -0.058 [-0.079; -0.037], p = 0.00 | 0.023 / 0.068 / 0.104 |

Lưu ý: hai phiên bản dựa vào Gemini để nhận ra đáp án chuẩn sai, nên cột Gemini ở hai dòng đó có lợi cho Gemini một cách tự nhiên; chỉ dùng để biết nhãn sai giải thích được bao nhiêu.

## Giả thuyết 3 học được gì: tách từng nhóm câu khỏi câu Qwen đúng thật (AUROC)

| Nhóm so với câu Qwen đúng thật | Câu | Dò-sau học có EXAMS-V cũ | Dò-sau học không có |
|---|---|---|---|
| Câu nghi đáp án chuẩn sai (Qwen = Gemini ≠ đáp án chuẩn) | 67 | 0.832 | 0.553 |
| Câu Qwen sai thật (Gemini khác Qwen, Qwen sai) | 68 | 0.851 | 0.851 |
| Câu Qwen không ghi chữ cái | 10 | 0.930 | 0.566 |

Câu Qwen đúng thật (Gemini cùng đáp án, khớp đáp án chuẩn): 550.
