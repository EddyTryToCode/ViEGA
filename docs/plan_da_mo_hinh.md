# Kế hoạch: chạy tác tử ViEGA trên nhiều mô hình (viết 08/11/2026, TRƯỚC khi có lời giải nào của hai mô hình mới)

**Câu hỏi.** Các kết luận của bộ chuẩn 1.0 có giữ khi đổi mô hình được tự đánh giá không: Dò-sau là tín hiệu nội bộ đơn tốt nhất; tác tử gộp không kém Dò-sau; chọn câu kiểm bằng Gemini theo độ bất định hơn chọn ngẫu nhiên.

**Mô hình** (tệp GGUF đã kiểm có trên Hugging Face ngày 08/11):
1. Qwen3-VL-8B-Thinking (mô hình chính; lời giải Chấm đã có từ 02/11).
2. Qwen3-VL-4B-Thinking Q4_K_M: cùng họ, nhỏ hơn. Lượt E20/thinking4b/SC1.
3. Qwen3-VL-8B-Instruct Q4_K_M: cùng cỡ, không suy nghĩ dài (entropy và chữ của lời giải gần như không còn thông tin). Lượt E21/instruct/SC1.
GLM-4.1V-9B-Thinking (khác họ) để lần sau: cần mã đọc trạng thái riêng và kiểm giấy phép.

**Dữ liệu.** 917 câu Chấm (VMMU 417 + EXAMS-V 500), cùng câu lệnh, cùng cách lấy mẫu SC1 (T 0,6, top-p 0,95, hạt 3408) như lời giải 8B, thứ tự xáo cố định (hạt 2026) để phần chạy kịp là mẫu ngẫu nhiên. Kaggle 2×T4, llama.cpp b11053. Không gọi Gemini mới (câu trả lời Gemini đã có cho cả 917 câu).

**Nhãn.** Nhãn bản 1.0 (`results/thesis/viega/label_audit_v1_0.json`): với câu kiểm mù kết luận đáp án chuẩn sai, đáp án đúng là đáp án người kiểm giải ra; câu hỏng bị bỏ. Nhãn của mỗi mô hình = đáp án của mô hình đó khác đáp án đúng. Câu mô hình không chốt được đáp án tính là sai.

**Đọc trạng thái.** Cùng bộ đọc như 8B (một lượt đọc, khung tự chấm, vị trí "{"), bản fp16 trên transformers; với Instruct không có thẻ suy nghĩ, phần "lời giải" là nội dung trả lời trước dòng đáp án. Lớp 24 cho mọi mô hình (cả ba đều 36 lớp; cùng độ sâu tương đối với lựa chọn của 8B), không chọn lại.

**Học và chấm.** Không có câu học riêng cho mô hình mới, nên mọi phương pháp (cả của 8B, để so được) học bằng kiểm định chéo 5 phần theo đề (VMMU) hoặc theo câu (EXAMS-V) trên chính 917 câu, cùng chia phần cho cả ba mô hình. Bộ dò: hồi quy logistic C = 0,001; bộ gộp: như tác tử 1.0, học trên điểm chéo lồng trong phần học.

**Giả thuyết cho mỗi mô hình** (một phía, Holm trong từng mô hình, lấy mẫu lại theo đề 4.000 lần):
1. AUROC của Dò-sau cao hơn entropy kiểu DeepConf.
2. Tác tử 1.0 không kém Dò-sau quá 0,01 AUROC (cận dưới KTC 95% của hiệu > −0,01).
3. Kiểm 30% câu bằng Gemini theo độ bất định cho NLL thấp hơn kiểm ngẫu nhiên.
Báo cáo kèm, không kiểm định: AUROC mọi công cụ; % lượt gọi Gemini để đi 75% quãng từ mô hình đến Gemini.

**Cổng.** Nếu một mô hình chạy được dưới 300 câu, chỉ báo mô tả. Nếu cổng đọc trạng thái hỏng (dưới 90% câu có vị trí "{"), dừng mô hình đó.

**Tài nguyên.** Kaggle (miễn phí): hai phiên sinh lời giải song song, rồi một phiên đọc trạng thái. Modal không dùng nếu chưa được tác giả duyệt.
