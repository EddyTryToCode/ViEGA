# Kế hoạch đăng ký trước: tác tử leo thang ưu tiên chạy tại chỗ

Viết ngày 22/11/2026, trước khi ghép bất kỳ lời giải SC3 nào và bất kỳ lời giải SC2 nào của EXAMS-V với nhãn. Băm SHA-256 ở `docs/plan_thang_22_11.sha256`.

## Những gì đã biết trước khi viết
- Trên 417 câu VMMU, lời giải SC2 đã được so với nhãn ngày 14/11: tác tử 1.0 đạt 0,829, self-consistency hai lời giải đạt 0,691, gộp hai điểm đạt 0,865.
- Ngày 22/11, các thống kê sau được tính mà không dùng nhãn: tương quan hạng giữa xác suất sai của tác tử và tỉ lệ lời giải thêm khác đáp án là 0,48; tỉ lệ câu có ít nhất một lời giải thêm khác đáp án theo năm nhóm xác suất sai tăng dần là 2%, 5%, 13%, 27%, 58%; thời gian trung vị một lời giải thêm là 123 giây.
- Phân tích khám phá ngày 21/11 trên bộ chuẩn 1.0 về đổi chi phí, không liên quan tới lời giải SC.

## Câu hỏi
Khi việc gửi đề ra ngoài có thêm một chi phí riêng tư, một tác tử chọn hành động theo giá trị thông tin, gồm việc giải lại tại chỗ trước khi gửi Gemini, có giữ được lợi ích so với chuỗi quy tắc có ngưỡng được dò trên dữ liệu học, và có gọi Gemini ít hơn tác tử không giải lại không?

## Dữ liệu
- 917 câu Chấm, gồm 417 câu VMMU và 500 câu EXAMS-V, nhãn bản 1.0.
- Xác suất sai của tác tử 1.0 (`P1`) và việc Gemini sai (`gw`), lấy từ `results/thesis/viega/final_bench_v1_0_scores.npz`; không học lại tác tử.
- Đáp án được chấm: `results/thesis/viega/test_02_11/p0.jsonl` và `p1.jsonl`. Lời giải thêm: `results/thesis/runs/E22/thinking/SC2/` và `SC3/`. Đáp án không đọc được tính là khác đáp án được chấm.
- Không dùng kết quả kernel `vmmu-mm-sc19a` đợt 2, vì nó làm lại các câu đã có.

## Hành động và lợi ích
- Đơn vị là giá trị của một câu trả lời cuối đúng: đúng được 1, sai được 0.
- Giữ: câu trả lời cuối là đáp án được chấm của Qwen.
- Giải lại: tốn c_r, quan sát được lời giải thêm có cùng đáp án với đáp án được chấm hay không; tối đa hai lần, lần đầu dùng SC2, lần hai dùng SC3. Câu trả lời cuối không đổi vì giải lại chỉ để thu thông tin.
- Gọi Gemini: tốn c_g + c_p, câu trả lời cuối là đáp án của Gemini.
- Lưới chi phí: c_g thuộc {0,05; 0,1; 0,2}, c_p thuộc {0; 0,1; 0,3}, c_r thuộc {0,02; 0,05}; 18 ô.

## Học chéo
5 phần, chia theo đề với VMMU và theo câu với EXAMS-V, hạt 2026. Mọi mô hình niềm tin của tác tử và mọi ngưỡng của đối chứng chỉ học trên 4 phần, áp cho phần còn lại.

## Tác tử leo thang
- Niềm tin về việc Qwen sai và việc Gemini sai sau mỗi bước: hồi quy logistic trên logit của `P1` và các biến bất đồng đã quan sát; xác suất bất đồng ở lần giải tiếp theo: hồi quy logistic trên cùng đặc trưng.
- Ở mỗi bước, tác tử tính lợi ích kỳ vọng của giữ, gọi Gemini và giải lại; lợi ích của giải lại tính bằng quy hoạch động trên các bước còn lại. Chọn hành động có lợi ích kỳ vọng lớn nhất. Không dò ngưỡng nào trên nhãn.

## Đối chứng
- B1, tác tử không giải lại: giữ hoặc gọi Gemini theo lợi ích kỳ vọng, cùng mô hình niềm tin.
- B2, chuỗi quy tắc ba vùng: P1 dưới a thì giữ; P1 trên b thì gọi Gemini; ở giữa thì giải lại một lần, nếu khác đáp án thì gọi Gemini, nếu không thì giữ. a và b dò trên lưới phân vị 2,5% của phần học để tối đa lợi ích.
- B3, self-consistency cố định: luôn giải lại hai lần, gọi Gemini khi tỉ lệ bất đồng không dưới t; t dò trên phần học.

## Giả thuyết, hiệu chỉnh Holm trên hai giả thuyết
- GT1, không kém: trung bình trên 18 ô của hiệu lợi ích, tác tử trừ đối chứng tốt hơn trong B2 và B3 ở từng ô, có cận dưới khoảng tin cậy một phía 95% lớn hơn −0,005.
- GT2, ít lượt gọi hơn: trên 12 ô có c_p dương, tác tử gọi Gemini ít hơn B1, tính trung bình; khoảng tin cậy của hiệu tỉ lệ lượt gọi nằm dưới 0; đồng thời cận dưới của hiệu độ chính xác cuối lớn hơn −0,005.
- Khoảng tin cậy: bootstrap 2.000 lần trên các câu, theo đề với VMMU và theo câu với EXAMS-V, giữ cố định các dự đoán học chéo.

## Báo cáo
Lợi ích, độ chính xác cuối, tỉ lệ gọi Gemini và số lần giải lại cho từng ô và từng phương pháp; tách VMMU và EXAMS-V. Báo cáo mọi kết quả kể cả khi không đạt. Nếu GT1 không đạt, khóa luận không khẳng định tác tử leo thang tốt hơn quy tắc. Mọi phân tích ngoài kế hoạch này ghi là khám phá.
