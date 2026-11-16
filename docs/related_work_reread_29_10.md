# Đọc lại các công trình gần nhất (29/10/2026)

Mỗi bài: mô hình và dữ liệu · đọc tín hiệu gì, ở đâu · so với đối chứng nào · khóa luận khác ở đâu / học được gì.
Nguồn: trang arXiv (HTML/abs) đọc ngày 29/10. Số liệu chép từ bài; chỗ bài tự mâu thuẫn có ghi chú.

## 1. Lugoloobi, Foster, Bankes, Russell — *LLMs Encode Their Failures: Predicting Success from Pre-Generation Activations* (arXiv:2602.09924, bản v4, chưa ghi hội nghị)
- **Mô hình, dữ liệu**: chỉ mô hình chữ (GPT-OSS-20B ba mức suy nghĩ, DeepSeek-R1-Distill-Qwen-7B, Qwen2.5 Math/Coder/Instruct 1,5–7B).
  Toán và lập trình (MATH, GSM8K, AIME, E2H-AMC, LiveCodeBench), không phải trắc nghiệm. Tập học lớn: MATH 6.000 câu.
- **Tín hiệu**: activation trước khi sinh, ở token trong phần đuôi khuôn mẫu chat; lớp, vị trí, mức phạt chọn trên tập kiểm định.
  Bộ dò tuyến tính (ridge cho tỉ lệ thành công, logistic cho đúng/sai); MLP 2 lớp để so.
- **Dùng**: định tuyến giữa nhiều mô hình theo luật lợi ích p̂ − λ·chi phí (giống tinh thần tác tử của khóa luận). Không dừng sớm.
- **Đối chứng**: độ dài câu hỏi, TF-IDF, router IRT, ngẫu nhiên, lý tưởng. **Không** so với xác suất đầu ra hay tự báo độ tin.
- **Số chính**: độ khó theo người giải mã được tốt (ρ 0,83–0,87), tỉ lệ thành công của chính mô hình kém hơn (ρ 0,40–0,64).
  AUROC đúng/sai 0,84 (Qwen2.5-Math-1.5B, greedy). **Suy nghĩ càng dài, bộ dò càng kém**: GPT-OSS-20B 0,78 → 0,64 (mức thấp → cao).
  Định tuyến trên MATH: bằng GPT-OSS-20B-high (92%) với chi phí thấp hơn ≈70% (bảng phụ lục: 10,35 so với 40,00). AIME 2025: văn bản ghi
  giảm 37%, bảng ghi 1,57 so với 1,74 — bài tự lệch.
- **Hạn chế họ nêu**: một vị trí đọc; kém đi khi suy nghĩ dài; không dò trong lúc sinh; không chuyển miền.
- **Khóa luận khác**: VLM có suy nghĩ, đề nằm trong ảnh, tiếng Việt; đoán **không hội tụ**; tác tử chọn **ngân sách suy nghĩ** từng câu,
  không chỉ chọn mô hình; so với Limit token cùng lượt gọi; chạy thật. Kết quả của họ "suy nghĩ dài thì bộ dò kém" **khớp** với khóa luận
  (đoán câu sai trước khi nghĩ chỉ 0,70–0,74).

## 2. Zhang, Fu, Wang, Yan, Wei, Xu, Huang, Qiu — *Stop Before You Fail* (arXiv:2509.24711, v4; Tsinghua + Ant Group)
- **Mô hình, dữ liệu**: chỉ mô hình chữ suy luận (GPT-oss-20B, DeepSeek-R1-0528-Qwen3-8B, R1-Distill-Qwen-32B, QwQ-32B), greedy. Toán thi
  (AIME'24/'25, HMMT, AMC'23); phụ lục GSM8K, HLE chữ, LiveCodeBench, GPQA-Diamond.
- **Tín hiệu**: **cả hai loại**. Hộp đen: mật độ từ ngữ tự tin/lưỡng lự trong lúc nghĩ ("wait"...), chỉ số ConfDiff, ConfCurv.
  Hộp trắng: trạng thái ẩn **token cuối của đầu vào lúc prefill** (trước khi nghĩ), bộ phân loại tuyến tính LDA/LR; trang không ghi lớp.
- **Dùng**: không định tuyến. Dừng sớm rồi bắt viết hướng giải ngắn (theo hộp đen), hoặc ép tiền tố để mô hình từ chối và nêu hướng
  ngắn (theo trạng thái ẩn).
- **Đối chứng**: BoostAbstention (lời dặn từ chối), tự kiểm, ước lượng bất định, BudgetPrompt, Dynamic-Early-Exit.
- **Số chính**: phân biệt câu giải được/không giải được 96,7–98,9% (trạng thái ẩn); giảm 62,7–93,6% token **chỉ tính trên câu trả lời sai**;
  độ chính xác gần như giữ nguyên.
- **Hạn chế họ nêu**: "ranh giới năng lực" định nghĩa theo thao tác, có thể chỉ phản ánh độ khó; chỉ toán; cần trạng thái ẩn.
- **Sửa ghi chú**: `related_work_verified.md` chỉ ghi phần hộp đen; slide DP 44 ghi phần trạng thái ẩn. Cả hai đúng một nửa — bài có cả hai.
- **Khóa luận khác**: VLM, đề ảnh; nhãn "không hội tụ" và "sai" trên trắc nghiệm; chuyển sang Gemini thay vì từ chối; đối chứng
  Limit token cùng lượt gọi; số token tính trên mọi câu.

## 3. Zeng, Wang, Chen, Lin — *ReLope: From Hidden-State Probing to a Decision Module for Multimodal LLM Routing* (arXiv:2603.24787, v3 05/10/2026) — **BÀI GẦN NHẤT, chưa có trong slide**
- **Mô hình, dữ liệu**: **VLM** Qwen2.5-VL-7B-Instruct, Gemma3-12B, Phi-4-Multimodal (không có chế độ suy nghĩ); mô hình lớn GPT-4.1.
  MMMU, A-OKVQA, ScienceQA (ảnh), ChartQA, MathVision; tập học lớn (A-OKVQA: 15.350 câu học).
- **Tín hiệu**: trạng thái ẩn **token cuối của câu lệnh, trước khi sinh** (lớp 24 với Qwen2.5-VL). Ba loại: MLP 4 lớp; **Attention Probe**
  (một truy vấn học được gộp mọi token đã đông cứng); ReLope (LoRA trên một bản sao của lớp đọc + nút thắt ngẫu nhiên, ≈29,5 triệu tham số).
- **Dùng**: mô hình nhỏ trả lời; điểm thấp thì chuyển GPT-4.1; so ở cùng tỉ lệ chuyển 20/40/60%.
- **Đối chứng**: RouteLLM, Cascade Routing, MoT, BEST-Route, MMR-Bench, bộ dò chuẩn.
- **Số chính**: AUC đúng/sai với Qwen2.5-VL 80,8 (MMMU) đến 93,6 (MathVision); bộ dò chuẩn trên A-OKVQA 81,9. A-OKVQA: Qwen một mình 78,8%,
  GPT-4.1 một mình 90,5%; chuyển 40% đạt 89,3% và tiết kiệm 60% chi phí API.
- **Phát hiện đáng chú ý**: đoán đúng/sai **khó hơn khi có ảnh** so với khi thay ảnh bằng mô tả; ảnh không liên quan làm giảm AUC trên MMMU.
- **Hạn chế**: không có suy nghĩ, không kiểm soát ngân sách token, không đoán vòng lặp; chuyển giữa bộ đề yếu (MathVision).
- **Hệ quả cho khóa luận**:
  - **Không còn nói được "chưa ai dò trạng thái ẩn để định tuyến cho VLM".** Đã có, trước khóa luận.
  - Khác biệt còn lại: mô hình **có suy nghĩ** (Qwen3-VL-Thinking); đoán **không hội tụ**; tác tử **chọn ngân sách suy nghĩ** từng câu cùng
    lúc với định tuyến; đối chứng Limit token; đề thi tiếng Việt nằm trọn trong ảnh; chạy thật có đăng ký trước.
  - **Hướng cải tiến trực tiếp**: Attention Probe (gộp mọi token, kể cả token ảnh) thay vì chỉ token cuối. Khóa luận đã thử MLP trên
    token cuối (không hơn), chưa thử gộp token.

## 4. Bulut — *It's the Problem, Not the Path: Budget and Difficulty Confounds in LLM Reasoning Trajectories* (arXiv:2609.03436) — **phê bình phương pháp**
- 89 bài MATH × 2 mô hình mở nhỏ. Kiểm định đăng ký trước, có kiểm soát độ khó: tín hiệu nội tại **đầu lời giải không mang thêm thông tin**
  ngoài một mốc độ khó của câu hỏi.
- Một chỉ số độ khó **không nhìn lời giải** đạt AUROC 0,873 trên 192 nghìn lời giải DeepSeek-R1, ngang các bộ dò đã công bố. Dựng lại một
  kết quả dương đã công bố: gộp mọi câu 0,849, nhưng **trong cùng một câu** thì bằng đoán bừa (0,496).
- **Khuyến nghị**: luôn có đối chứng chỉ dùng câu hỏi (độ khó), đánh giá **trong cùng một câu**, so ở cùng ngân sách, đăng ký trước.
- **Hệ quả cho khóa luận**:
  - **Dò-trước về bản chất là bộ đoán theo câu**: cùng một câu thì trạng thái trước khi nghĩ giống hệt nhau giữa các lần lấy mẫu, nên
    nó không thể phân biệt lần nào sẽ sai. Nên nói: "bộ dò ước lượng rủi ro của **câu hỏi đối với mô hình này**", không nói "mô hình biết
    lần giải này sẽ sai".
  - Với mục tiêu định tuyến, đoán độ khó vẫn có ích; nhưng đối chứng "môn + độ dài đề" còn yếu. Nên thêm đối chứng chỉ dùng câu hỏi mạnh
    hơn (ví dụ vector nhúng của câu hỏi, hoặc độ khó ước từ mô hình khác) để chứng minh bộ dò thêm được gì.
  - Dò-sau thì có thể kiểm trong cùng một câu (đã có dữ liệu lấy mẫu nhiều lần ở nhiệt độ 0,6).

## 5. Subhnil và cs. — *Effectiveness of Hidden-State Probes for Localizing Reasoning Failures* (arXiv:2610.22046, NeurIPS 2026 InterpScience Workshop)
- Mô hình suy luận 4B, 8B (nhiều khả năng chỉ chữ). Bộ dò học trên "đáp án cuối đúng/sai" trộn lẫn nhiều kiểu thất bại: bỏ sót 81% ca
  một bước làm hỏng cả lời giải, 47% ca chạy lại sẽ đúng. Không bộ dò nào định vị bước sai tốt hơn luật chỉ dựa vào độ dài.
- **Hệ quả**: khớp với phần chẩn đoán của khóa luận (nhãn "sai" gộp nhiều nguyên nhân; chạy lại tự sửa 15,4%). Có thể trích khi giải
  thích vì sao bộ dò không dùng được để chọn "thuốc".

## 6. Nền tảng (chỉ đọc tóm tắt)
- **Snell và cs. 2024** (arXiv:2408.03314): chia tính toán lúc suy luận theo độ khó từng câu, hiệu quả hơn best-of-N hơn 4 lần. Trang tóm
  tắt không nói cách ước độ khó — cần đọc bản đầy đủ (mục ước lượng độ khó) vì đây là cơ sở lý thuyết cho tác tử tự cấp ngân sách.
- **s1, Muennighoff và cs. 2025** (arXiv:2501.19393): budget forcing — cắt suy nghĩ khi chạm ngân sách, hoặc thêm "Wait" để kéo dài.
  Tóm tắt không nói ngân sách có chọn theo từng câu hay không.

## Việc cần làm sau khi đọc
1. Thêm ReLope vào DP 44 và câu hỏi đáp N21; bỏ mọi câu ngụ ý "chưa ai làm với VLM".
2. Sửa ghi chú Zhang 2025 trong `related_work_verified.md` (có cả hộp đen lẫn trạng thái ẩn).
3. Đổi cách nói về Dò-trước: rủi ro của câu hỏi đối với mô hình, không phải "biết lần giải này sẽ sai".
4. Thí nghiệm rẻ nên cân nhắc: (a) Attention Probe trên trạng thái đã trích; (b) đối chứng chỉ dùng câu hỏi mạnh hơn;
   (c) đánh giá Dò-sau trong cùng một câu trên dữ liệu lấy mẫu nhiều lần.
5. Đọc bản đầy đủ Snell 2024 phần ước lượng độ khó.

## Đọc lại kỹ phương pháp ReLope (29/10 tối, bản HTML arXiv:2603.24787)
- **Đọc ở đâu**: token hợp lệ cuối của câu lệnh, trước khi sinh (prefill). Lớp 24 (Qwen2.5-VL, Phi-4), 40 (Gemma3). Quét lớp 4–28 với
  token cuối / trung bình chữ / trung bình ảnh / mọi token (Bảng 6, một seed): **token cuối lớp 24 tốt nhất** (AUC 82,03).
- **Bộ dò chuẩn** của họ là MLP 4 lớp (d→256→128→64→1, ReLU, BCE, 0,96 triệu tham số), không phải hồi quy logistic.
- **Attention Probe**: một truy vấn học được q, softmax(qᵀz/√d) trên mọi token chữ + ảnh đã đông cứng ở lớp l−1, rồi qua cùng MLP;
  q khởi tạo gần 0 (≈ trung bình). Hơn bộ dò chuẩn ở 12/15 cặp; A-OKVQA ảnh +2,12 (81,94 → 84,06), bản mô tả chữ chỉ +0,06.
- **ReLope**: bản sao lớp l gắn LoRA (q/k/v/o, hạng 128), đầu ra token cuối → nút thắt ngẫu nhiên (μ, log σ²), mất mát BCE + β·KL
  (β = 1), 29,5 triệu tham số. Mô hình chính đóng băng. Hơn bộ dò chuẩn 1,9–8,1 điểm AUC; MLP rộng cùng số tham số vẫn thua 2,1–5,7.
- **Dữ liệu học**: A-OKVQA 15.350 câu học; 3 epoch, AdamW 1e-4; 3 seed. MMMU/ScienceQA không nói rõ số câu học. Nhãn đúng/sai bằng so
  đáp án, không dùng mô hình chấm.
- **Điểm yếu tự nêu / thấy được**: so ảnh với mô tả chữ chỉ là mô tả (nhãn đổi theo đầu vào); nhiều phân tích một seed; chuyển sang
  MathVision kém (ReLope 66,83 so với MoT 82,59); không có mô hình suy nghĩ, không chọn ngân sách.
- **Đối chiếu với kết quả tối 29/10 của khóa luận**:
  - B1 (trung bình token ảnh, hồi quy logistic, 1.160 câu học) không hơn token cuối: **khớp** Bảng 6 của họ (trung bình ảnh < token cuối).
    Phần họ thắng là truy vấn **học được** + MLP + 15 nghìn câu học; bản rẻ "trung bình" không tương đương Attention Probe.
  - Lý do khả dĩ lớn nhất khiến khóa luận khó lấy thêm điểm: chỉ ~1.160 câu học (ít hơn họ ≈13 lần); ReLope 29,5 triệu tham số sẽ quá
    khớp ở cỡ này. Muốn thử Attention Probe thật cần lưu **mọi token** ở một lớp (≈8 MB/câu) — chưa làm.
