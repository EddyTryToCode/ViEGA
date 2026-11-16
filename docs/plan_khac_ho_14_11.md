# Kế hoạch: tác tử trên mô hình khác họ + chạy đủ 917 câu cho 4B (viết 14/11/2026, TRƯỚC khi có lời giải nào của hai mô hình mới)

Mở rộng `docs/plan_da_mo_hinh.md` (08/11). Câu hỏi, dữ liệu, nhãn, cách học và ba giả thuyết giữ nguyên; chỉ thêm mô hình.

**Câu hỏi.** Các kết luận của bộ chuẩn 1.0 có giữ khi mô hình được tự đánh giá không thuộc họ Qwen không: Dò-sau là tín hiệu nội bộ đơn tốt nhất; tác tử gộp không kém Dò-sau; chọn câu kiểm bằng Gemini theo độ bất định hơn chọn ngẫu nhiên.

**Mô hình** (tệp đã kiểm có trên Hugging Face ngày 14/11; cả hai không bị khóa, giấy phép mở):
1. GLM-4.6V-Flash (Zhipu, 9B, giấy phép MIT), **có suy nghĩ dài** (chế độ mặc định). GGUF Q4_K_M + mmproj Q8_0 của `ggml-org/GLM-4.6V-Flash-GGUF`. Lượt E23/glm46v/SC1. GLM-4.1V-9B-Thinking bị loại vì không có tệp mmproj cho llama.cpp.
2. Gemma 4 12B-it (Google, giấy phép Apache-2.0), **không suy nghĩ dài** (chế độ mặc định, `enable_thinking` tắt). GGUF Q4_K_M + mmproj F16 của `unsloth/gemma-4-12b-it-GGUF` (đã chạy được với llama.cpp b11053 ngày 02/11). Lượt E24/gemma4/SC1.
3. Qwen3-VL-4B-Thinking: chạy nốt 288 câu còn thiếu (629/917 ngày 08/11) theo đúng thứ tự xáo cũ, cùng cấu hình; ghi tiếp vào E20/thinking4b/SC1. Qwen3-VL-8B-Instruct đã đủ 917 câu, không chạy lại.

**Dữ liệu và sinh lời giải.** 917 câu Chấm (VMMU 417 + EXAMS-V 500), thứ tự xáo cố định `results/thesis/viega/mm_order_08_11.json` (hạt 2026), cùng câu lệnh, cùng cách lấy mẫu SC1 (T 0,6, top-p 0,95, top-k 40, hạt 3408). Kaggle 2×T4, llama.cpp b11053, mẫu trò chuyện có sẵn trong tệp GGUF. GLM: ngân sách suy nghĩ 12.000 token, tối đa 16.384 token (như các mô hình Thinking). Gemma: tối đa 8.192 token (như lượt Gemma 02/11). Không gọi Gemini mới (đã có câu trả lời Gemini cho cả 917 câu).

**Cổng sinh lời giải** (sau 30 câu đầu, dừng mô hình nếu không đạt để giữ hạn mức): ít nhất 60% câu có đáp án đọc được; riêng GLM, ít nhất 80% câu có phần suy nghĩ được tách riêng (`reasoning_content` khác rỗng).

**Nhãn.** Nhãn bản 1.0 (`results/thesis/viega/label_audit_v1_0.json`), như kế hoạch 08/11. Câu mô hình không chốt được đáp án tính là sai.

**Đọc trạng thái.** Cùng bộ đọc (một lượt đọc, khung tự chấm, vị trí "{"), viết theo mẫu trò chuyện của từng mô hình: khung = phần sau "Đáp án: {X}" khi dựng mẫu trò chuyện cho [đề + ảnh, "Đáp án: {X}", câu hỏi tự chấm] với chế độ không suy nghĩ, để câu tự chấm được trả lời ngay. GLM: lời giải là phần suy nghĩ đặt giữa `<think>` và `</think>`. Gemma: như Instruct, lời giải là nội dung trả lời trước dòng đáp án. Ảnh dùng kích thước mặc định của bộ xử lý từng mô hình (cách khớp số token ảnh với llama.cpp chỉ có cho Qwen). transformers 5.16.1.
- GLM: fp16 trên hai T4.
- Gemma: trọng số 4-bit NF4, tính toán fp32 (bản fp16 12B không vừa hai T4, và Gemma dễ tràn số ở fp16); logit đã áp giới hạn mềm 30 của Gemma.
- Nếu ở cổng đọc trạng thái GLM fp16 cho giá trị không hữu hạn, GLM chuyển sang cách đọc của Gemma (ghi lại).

**Lớp.** Cùng độ sâu tương đối với lựa chọn lớp 24/36 của Qwen: lớp round(2/3 × số lớp), tức lớp 27/40 cho GLM và lớp 32/48 cho Gemma. Không chọn lại. Đường AUROC theo lớp chỉ báo mô tả.

**Cổng đọc trạng thái** (30 câu đầu, mỗi mô hình): ít nhất 90% tệp có token "{" ở vị trí đáp án và mọi giá trị hữu hạn; không đạt thì dừng mô hình đó.

**Học và chấm.** Như kế hoạch 08/11: kiểm định chéo 5 phần theo đề (VMMU) hoặc theo câu (EXAMS-V), cùng chia phần cho mọi mô hình; bộ dò C = 0,001; bộ gộp như tác tử 1.0. Ba giả thuyết cho mỗi mô hình mới (một phía, Holm trong từng mô hình, lấy mẫu lại theo đề 4.000 lần):
1. AUROC của Dò-sau cao hơn entropy kiểu DeepConf.
2. Tác tử 1.0 không kém Dò-sau quá 0,01 AUROC (cận dưới KTC 95% của hiệu > −0,01).
3. Kiểm 30% câu bằng Gemini theo độ bất định cho NLL thấp hơn kiểm ngẫu nhiên.
4B chạy lại cả ba giả thuyết trên đủ câu (thay kết quả 629 câu, ghi rõ cả hai). Báo cáo kèm, không kiểm định: AUROC mọi công cụ; % lượt gọi Gemini để đi 75% quãng; bảng trên các câu chung của cả năm mô hình.

**Phạm vi.** Một mô hình chạy được dưới 300 câu thì chỉ báo mô tả. Phần chạy kịp theo thứ tự xáo cố định là một mẫu ngẫu nhiên.

**Tài nguyên.** Chỉ Kaggle (hạn mức tuần đã hồi), tối đa hai phiên song song. Ước tính: GLM sinh lời giải ~9–11 giờ, Gemma ~2 giờ, 4B nốt ~4 giờ, đọc trạng thái ~4 giờ. Modal không dùng.
