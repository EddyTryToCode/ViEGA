# Báo cáo tiến độ đồ án — tuần 29/09–04/10 và tuần 05/10–11/10

**Đề tài:** Chẩn đoán lỗi và can thiệp thích ứng cho mô hình suy luận đa phương thức trên đề thi tiếng Việt — tác tử ViEGA
**Sinh viên:** Hoàng Minh Quyền · **Mốc:** báo cáo tiến độ 08/10 · nộp 15/10
**Mô hình nghiên cứu:** Qwen3-VL-8B-Thinking (mô hình mở, 8 tỉ tham số, đọc được ảnh, có bước "suy nghĩ" trước khi trả lời), chạy trên máy tự thuê.
**Dữ liệu:** VMMU — 2.548 câu trắc nghiệm đề thi Việt Nam (Toán, Lý, Hoá, Sinh, Địa, IQ, Lái xe); mỗi câu là **một ảnh chụp trang đề** gồm cả chữ lẫn hình.

---

## Tóm tắt (đọc trong 1 phút)

1. **Chẩn đoán:** Qwen trả lời đúng 67% đề VMMU. Thí nghiệm "thay đổi đầu vào có kiểm soát" cho thấy model **cần ảnh nhưng đọc ảnh kém**: thay ảnh bằng một đoạn mô tả bằng lời thì đúng nhiều hơn (+7,6 điểm, có ý nghĩa thống kê). Phân tích lỗi có người duyệt cho thấy lỗi chủ yếu do **thiếu kiến thức** (Luật giao thông, quy ước biểu đồ Địa lý) và **suy nghĩ lặp vòng không ra kết luận**.
2. **Lỗi của bộ dữ liệu:** khoảng **3,9% câu VMMU có đáp án đáng ngờ**; 34 câu đã được người kiểm tra xác nhận là đáp án sai.
3. **Can thiệp trong chính model không hiệu quả:** cho model tự mô tả ảnh, cho nghĩ lâu gấp đôi, ép suy luận có cấu trúc — đều **không cải thiện** khi kiểm tra trên quy mô lớn có nhóm đối chứng.
4. **Tác tử ViEGA hiệu quả ở việc "biết khi nào cần trợ giúp":** chỉ chuyển 20–45% câu khó sang một mô hình mạnh hơn (Gemini) đã nâng độ chính xác từ **68% lên 81–89%**, luôn hơn cách chọn ngẫu nhiên 8–10 điểm. Phiên bản V2 **tự học từ kinh nghiệm mà không cần đáp án đúng** và **vẫn hoạt động trên một bộ đề quốc tế khác (MMMU-Pro)**.
5. **Chi phí đến nay ≈ $13** (thuê GPU $11,1; API Google $2,1). Dự kiến tổng ≈ $18–19.

---

## Bảng chú thích ký hiệu

### Các tập câu hỏi
| Ký hiệu  | Tên gọi                | Gồm những gì                                                     | Dùng để làm gì                                                 |
| ----------| ------------------------| ------------------------------------------------------------------| ----------------------------------------------------------------|
| **VMMU** | Toàn bộ benchmark      | 2.548 câu                                                        | Đánh giá trên quy mô đầy đủ                                    |
| **H**    | Tập phát triển         | 210 câu VMMU chọn sẵn ngẫu nhiên, **có mô tả ảnh do người viết** | Chạy thí nghiệm chẩn đoán; **viết luật** cho ViEGA             |
| **T**    | Tập kiểm tra giữ riêng | 200 câu VMMU ngẫu nhiên khác H                                   | **Chỉ dùng để chấm điểm**; luật luôn được khoá trước khi xem T |
| **F**    | Tập câu sai bổ sung    | 200 câu Qwen làm sai, chọn đều theo môn                          | Mở rộng chẩn đoán (từ 65 lên 265 câu sai)                      |
| **X**    | Câu "bí" còn lại       | 550 câu VMMU mà model hết giới hạn suy nghĩ, ngoài H và T        | Kiểm tra can thiệp trên quy mô lớn                             |
| **M**    | MMMU-Pro               | 150 câu từ một benchmark quốc tế (tiếng Anh, 30 môn)             | Kiểm tra phương pháp **không chỉ đúng với VMMU**               |

### Các phiên bản đầu vào trong thí nghiệm chẩn đoán ("thang phản thực tế")
Ý tưởng: giữ nguyên câu hỏi, chỉ thay **cách đưa thông tin** cho model, rồi xem độ chính xác thay đổi thế nào → suy ra lỗi nằm ở khâu nào.

| Ký hiệu | Model nhận được gì                                     | Câu hỏi được trả lời                           |
| ---------| --------------------------------------------------------| ------------------------------------------------|
| **C0**  | Ảnh trang đề gốc (như baseline)                        | Mốc ban đầu                                    |
| **C0′** | Y hệt C0, **chạy lại lần hai**                         | Kết quả có ổn định không? (mốc so sánh chính)  |
| **C1**  | Chữ của đề (dạng văn bản) + ảnh đã cắt chỉ còn hình vẽ | Lỗi có do phải "đọc chữ trong ảnh" không?      |
| **C2**  | Như C1 + đoạn mô tả hình bằng lời                      | Mô tả có bổ trợ cho ảnh không?                 |
| **C3**  | Chữ của đề + mô tả hình bằng lời, **không có ảnh**     | Nếu ai đó "nhìn hộ", model có giải được không? |
| **C4**  | Chỉ chữ của đề, không ảnh, không mô tả                 | Câu này có giải được mà không cần hình không?  |

### Các can thiệp đã thử
| Ký hiệu         | Tên gọi              | Cách làm                                                                        |
| -----------------| ----------------------| ---------------------------------------------------------------------------------|
| **I2**          | Suy luận có cấu trúc | Yêu cầu model trình bày theo khung: bằng chứng → thông tin → lập luận → đáp án  |
| **I5**          | Tự mô tả ảnh         | Bước 1: model tự mô tả ảnh thành chữ. Bước 2: model giải lại chỉ dựa trên chữ   |
| **I7**          | Nghĩ lâu hơn         | Tăng giới hạn suy nghĩ từ 12.000 lên 24.000 token                               |
| **Chuyển tầng** | Hỏi mô hình mạnh hơn | Gửi riêng câu đó sang Gemini 3.8 Flash (mô hình thương mại, đắt hơn, đúng ~92%) |

### Các phiên bản tác tử ViEGA
| Phiên bản    | Ý tưởng                                                                                                                                                                                             | Học từ đâu                               |
| --------------| -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------| ------------------------------------------|
| **V0**       | Luật đơn giản: nếu model **hết giới hạn suy nghĩ** thì can thiệp (tự mô tả ảnh, hoặc chuyển sang Gemini)                                                                                            | Viết tay từ tập H                        |
| **V1**       | Bộ "ước lượng rủi ro" dựa trên các tín hiệu có sẵn lúc làm bài (độ dài suy nghĩ, môn, độ dài đề…) → chuyển những câu rủi ro nhất sang Gemini, theo một **ngân sách** cho trước (vd. tối đa 30% câu) | Học từ VMMU (trừ T), có dùng đáp án đúng |
| **V2**       | Như V1 nhưng **tự học dần trong lúc làm việc**: mỗi lần hỏi Gemini, tác tử ghi lại "lần này mình có trả lời khác Gemini không" vào **bộ nhớ kinh nghiệm**, và tự cập nhật                           | **Không dùng đáp án đúng**               |
| **V3-probe** | Như V1 + thêm một phép tự kiểm tra: so đáp án khi có ảnh và khi không có ảnh                                                                                                                        | Trọng số chọn trên H                     |

### Thuật ngữ và chỉ số
| Thuật ngữ                               | Nghĩa                                                                                                                                                                                    |
| -----------------------------------------| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Giới hạn suy nghĩ (thinking budget)** | Số token tối đa model được "nghĩ" trước khi bị buộc trả lời (12.000, như cấu hình baseline). **"Hết giới hạn suy nghĩ"** = model nghĩ đến hết mức mà chưa ra kết luận → dấu hiệu đang bí |
| **GT (ground truth)**                   | Đáp án chính thức của bộ dữ liệu                                                                                                                                                         |
| **Độ chính xác**                        | Tỉ lệ câu trả lời đúng                                                                                                                                                                   |
| **So sánh ghép cặp / McNemar**          | So hai cách làm **trên cùng các câu**; đếm số câu "sai → đúng" và "đúng → sai". Giá trị **p < 0,05** = khác biệt có ý nghĩa thống kê                                                     |
| **Khoảng tin cậy 95%**                  | Phạm vi mà độ chính xác thật có 95% khả năng nằm trong                                                                                                                                   |
| **AUROC**                               | Khả năng phân biệt câu sai và câu đúng của một tín hiệu: 0,5 = đoán mò, 1,0 = hoàn hảo                                                                                                   |
| **Chọn ngẫu nhiên**                     | Mốc so sánh: chuyển **cùng số lượng** câu sang Gemini nhưng chọn bừa                                                                                                                     |
| **Khoá luật trước khi chấm**            | Luật/tham số được lưu (commit, có thời điểm) **trước** khi mở kết quả tập kiểm tra → không thể chỉnh luật theo kết quả                                                                   |
| **Kết quả âm tính có đối chứng**        | Thử nghiệm cho thấy can thiệp **không** hiệu quả, có nhóm đối chứng để chắc chắn                                                                                                         |

---

## TUẦN TRƯỚC (29/09 – 04/10): xây nền tảng và chẩn đoán

### 1. Hạ tầng thí nghiệm (01/10)
- [x] Chuẩn hoá mã nguồn: một quy trình chung để tạo đầu vào, gọi model, lưu kết quả từng câu (chạy tiếp được khi bị gián đoạn), ghi chi phí.
- [x] Viết **kế hoạch phân tích đăng ký trước**: ghi rõ giả thuyết, cách đo, phép kiểm định thống kê **trước** khi có kết quả.
- [x] Thiết lập chạy miễn phí trên Kaggle (2 GPU T4), đúng phần mềm (llama.cpp b11053), đúng model và tham số với lần chạy baseline gốc.

### 2. Kiểm tra đáp án của bộ dữ liệu (01–02/10)
**Vì sao:** khi phân tích lỗi, nếu đáp án của đề sai thì "lỗi của model" thực chất là lỗi của đề.
- [x] Xem lại 169 câu mà **cả Qwen lẫn Gemini đều sai**: tự giải lại từng câu.
- [x] Kết quả: **≥ 94 câu có đáp án đáng ngờ** (≈ 3,9% toàn bộ VMMU); sinh viên kiểm tra lại và **xác nhận 34/34** câu sai đáp án ở mức chắc chắn.
- [x] Khi loại các câu này: Qwen ≈ 68,9%, Gemini ≈ 94,9% → benchmark hiện **đánh giá thấp** các mô hình.

### 3. Thí nghiệm chẩn đoán trên tập H (02–04/10)
- [x] Chạy 5 phiên bản đầu vào (C0′, C1, C2, C3, C4) × 210 câu = 1.050 lượt.
- [x] Viết bộ kiểm tra tự động tính toàn vẹn của kết quả (phát hiện bản ghi giả, chấm lại, đối chiếu đáp án, kiểm tra số ảnh…).

| Model nhận được                 | Độ chính xác | So với chạy lại C0′ (số câu sai→đúng / đúng→sai) |
| ---------------------------------| --------------| --------------------------------------------------|
| Ảnh gốc, chạy lại (C0′)         | 63,3%        | — (mốc)                                          |
| Chữ + ảnh cắt (C1)              | 66,2%        | +28 / −22 (không có ý nghĩa)                     |
| Chữ + ảnh cắt + mô tả (C2)      | 69,5%        | +30 / −17 (p = 0,08)                             |
| **Chữ + mô tả, không ảnh (C3)** | **71,0%**    | **+30 / −14 (p = 0,023)**                        |
| Chỉ chữ (C4)                    | 48,6%        | +28 / −59 (p = 0,001)                            |

**Kết quả nói lên điều gì:**
- Bỏ hẳn ảnh làm model kém đi rất nhiều (C4) → **ảnh là cần thiết**.
- Nhưng khi thông tin trong ảnh được **người diễn đạt lại bằng lời** (C3), model làm **tốt hơn** khi tự nhìn ảnh → **khâu đọc hiểu ảnh là điểm yếu**.
- **Chạy lại y hệt, 15% câu đổi kết quả** (đúng thành sai hoặc ngược lại) → model không ổn định; vì vậy mọi so sánh phải ghép cặp với lần chạy lại.
- Câu mà model **hết giới hạn suy nghĩ** chỉ đúng **29%**, so với 75% ở các câu còn lại → đây là **dấu hiệu cảnh báo** rất mạnh, dùng được ngay lúc làm bài.

---

## TUẦN NÀY (05/10 – 11/10): tác tử ViEGA và đánh giá quy mô lớn

### 4. Hạ tầng quy mô lớn (06/10)
- [x] Chuyển sang thuê 2 GPU RTX 3090 (Vast.ai) — **cùng loại GPU với lần chạy baseline gốc**. Toàn bộ quy trình tự động: dựng máy 1 lệnh, chạy hàng đợi liên tục, tự kéo kết quả và kiểm tra mỗi 45 phút, tự dừng nếu GPU lỗi (đã xảy ra 1 lần và được xử lý), theo dõi số dư.
- [x] Tạo tập kiểm tra giữ riêng **T** và tập quốc tế **M (MMMU-Pro)**.

### 5. Phân tích lỗi có người duyệt (06/10)
**Vì sao:** thí nghiệm ở mục 3 cho biết lỗi xảy ra ở **khâu** nào; phân tích tay cho biết lỗi **cụ thể** là gì.
- [x] 100 câu sai được gán nhãn lỗi theo bộ quy tắc (codebook) dựa trên **chuỗi suy nghĩ thật** của model; 79/100 câu tái hiện được lỗi khi chạy lại.
- [x] Sinh viên duyệt **toàn bộ 100 câu** bằng công cụ trực quan (3 câu hỏi có/không, nhãn hiển thị bằng tiếng Việt thường): đồng ý 91, không chắc 3, **phát hiện và sửa 1 kết luận sai** của máy.
- [x] 58 câu có đáp án đã kiểm chứng dùng cho phân tích chính:

| Loại lỗi                                                         | Số câu | Ví dụ                                                              |
| ------------------------------------------------------------------| --------| --------------------------------------------------------------------|
| **Thiếu hoặc sai kiến thức / luật**                              | **24** | Nhầm ý nghĩa biển báo; chọn sai loại biểu đồ cho "thay đổi cơ cấu" |
| **Lỗi thị giác** (đọc sai, hiểu sai, bỏ sót chi tiết trong hình) | **19** | Đọc nhầm số liệu giữa hai chuỗi trên biểu đồ                       |
| **Suy nghĩ lặp vòng, không hội tụ**                              | **8**  | Lặp một câu hàng chục lần tới khi hết giới hạn suy nghĩ            |
| Khác (tính toán sai, ghi nhầm đáp án…)                           | 7      | Suy ra đúng thứ tự nhưng ghi nhầm chữ cái                          |

### 6. Thử các can thiệp trong chính model (06–07/10)
| Can thiệp                                           | Quy mô kiểm tra           | Kết quả                             | Kết luận                                               |
| -----------------------------------------------------| ---------------------------| -------------------------------------| --------------------------------------------------------|
| **Nghĩ lâu gấp đôi** (I7)                           | 55 câu "bí" trong H       | 29,1% → 30,9% (+8/−7)               | Không hiệu quả; 32/55 câu **vẫn bí** dù nghĩ gấp đôi   |
| **Tự mô tả ảnh** (I5), chỉ khi model bí — *luật V0* | Toàn bộ VMMU (641 câu bí) | 67,1% → 67,3% (+117/−112, p = 0,79) | Không hiệu quả                                         |
| Đối chứng: chỉ **chạy lại lần hai**                 | 550 câu bí                | Tự mô tả **không hơn** chạy lại     | Hiệu quả thấy trên H trước đó là ngẫu nhiên do mẫu nhỏ |
| **Suy luận có cấu trúc** (I2)                       | 65 câu sai trong H        | +6 / −4                             | Không hiệu quả                                         |

**Ý nghĩa:** các cách "khéo léo hơn với chính model" không bù được **kiến thức còn thiếu** — khớp với phân tích lỗi ở mục 5. Đây là **kết quả âm tính có đối chứng**, được báo cáo đầy đủ.

### 7. Tác tử ViEGA: biết khi nào cần trợ giúp (06–07/10)
**Ý tưởng:** Qwen chạy miễn phí trên máy tự host; Gemini giỏi hơn nhưng tính tiền theo lượt. ViEGA để Qwen làm trước, **tự ước lượng mức rủi ro** của câu trả lời, và chỉ chuyển những câu rủi ro nhất sang Gemini.

**Kết quả trên tập kiểm tra giữ riêng T** (luật khoá trước khi chấm; Qwen một mình 68,0%, Gemini một mình 93,5%):

| Tỉ lệ câu chuyển sang Gemini | **ViEGA V1** | Chọn ngẫu nhiên cùng tỉ lệ | Số câu ViEGA sửa đúng / làm hỏng |
| ------------------------------| --------------| ----------------------------| ----------------------------------|
| 20%                          | **81,5%**    | 73,2%                      | 27 / 0                           |
| 30%                          | **84,5%**    | 75,0%                      | 33 / 0                           |
| 45%                          | **89,0%**    | 79,5%                      | 44 / 2                           |

**ViEGA V2 — tự học từ kinh nghiệm, không dùng đáp án đúng:**
- Mỗi lần hỏi Gemini, tác tử ghi vào **bộ nhớ kinh nghiệm** (file `experience_v2_seed0.jsonl`, 592 mục): tín hiệu của câu, quyết định, đáp án Qwen, đáp án Gemini, hai bên có khớp không. Sau mỗi 100 câu, tác tử tự cập nhật cách ước lượng rủi ro (23 phiên bản được lưu lại).
- Đánh giá theo kiểu "làm trước, học sau" (mỗi câu được quyết định **trước** khi tác tử biết kết quả của chính câu đó), lặp 5 thứ tự ngẫu nhiên.

| Tình huống (chuyển 30% câu) | V2 (không cần đáp án) | V1 (dùng đáp án để học) | Chọn ngẫu nhiên |
|---|---|---|---|
| Trên dòng câu VMMU (học dần) | 79,9% ± 0,5 | — | 74,4% |
| Tập kiểm tra T | 83,5% | 85,0% | 75,7% |
| **MMMU-Pro (bộ đề quốc tế khác)** | **65,3%** | 65,3% | 61,6% |

**Ý nghĩa:**
- ViEGA chọn đúng câu cần trợ giúp tốt hơn hẳn chọn ngẫu nhiên, gần như **không làm hỏng câu đang đúng**.
- V2 đạt **ngang V1 mà không cần đáp án đúng** → trả lời được phê bình "có đáp án trong tay".
- Vẫn có lợi trên **MMMU-Pro** → trả lời được phê bình "chỉ hợp với VMMU".
- Thử thêm tín hiệu "so đáp án có ảnh và không ảnh" (V3-probe): +1 điểm, **chưa có ý nghĩa thống kê**.

### 8. Tổng quan tài liệu (06–07/10)
- [x] **35+ bài báo đã được kiểm chứng tồn tại** trực tiếp trên arXiv (tên, tác giả, năm, tóm tắt), gồm các bài ở ICLR, NeurIPS, ICML, CVPR, ECCV, COLM (2023–2026); danh mục trích dẫn tự sinh để tránh sai sót.
- Ba nhóm chính: (a) chẩn đoán tách khâu nhìn và khâu suy luận; (b) tín hiệu cảnh báo khi model "nghĩ quá lâu"; (c) hệ thống nhiều tầng mô hình và tác tử học từ kinh nghiệm.

### Đang chạy tự động (máy thuê, dự kiến xong 08/10)
- [ ] Đối chứng "chạy lại" trên 550 câu bí (hoàn thiện mục 6).
- [ ] Mô tả ảnh **do máy viết** (Gemini Flash-Lite) thay cho mô tả do người viết, trên H và T → phương pháp chẩn đoán có mở rộng được mà **không cần người viết mô tả** không?
- [ ] Thí nghiệm chẩn đoán trên tập F (200 câu sai) → tổng **265 câu sai** được chẩn đoán.

### Sẽ làm (08–11/10)
- [ ] **08/10:** báo cáo tiến độ với giảng viên.
- [ ] **08–09/10:** phân tích tập F; so sánh mô tả máy và người; bổ sung kết quả trên "VMMU trừ H".
- [ ] **09–10/10:** đọc toàn văn 5 bài cốt lõi; viết chương Phương pháp và Thí nghiệm.
- [ ] **10/10:** nhờ một người thứ hai gán nhãn độc lập 30 câu (không xem nhãn của máy) để đo mức đồng thuận.
- [ ] **11/10:** viết chương Kết quả.

---

## Kế hoạch đến khi nộp (12–15/10)
- [ ] 12/10: tính mức đồng thuận giữa hai người gán; hoàn thiện Kết quả và Thảo luận.
- [ ] 13/10: viết Hạn chế và Hướng phát triển; rà soát để mọi con số đều truy được tới file kết quả.
- [ ] 14/10: dự phòng; làm slide.
- [ ] **15/10: nộp.**

## Đóng góp dự kiến của đồ án
1. **Chẩn đoán lỗi đáng tin cậy** cho mô hình suy luận đa phương thức trên đề thi tiếng Việt: thí nghiệm thay đổi đầu vào có kiểm soát + phân tích lỗi có người duyệt + phát hiện lỗi đáp án của bộ dữ liệu.
2. **Bằng chứng quy mô lớn, có đối chứng** rằng các can thiệp trong chính model không sửa được loại lỗi này.
3. **Tác tử ViEGA** biết khi nào cần trợ giúp, **tự học không cần đáp án**, và **khái quát sang bộ đề quốc tế**.

## Hạn chế hiện tại
- Tập kiểm tra T có 200 câu → sai số khoảng ±5–6 điểm.
- Người duyệt nhãn nhìn thấy nhãn của máy trước, nên mức đồng ý (97%) có thể cao hơn thực tế → cần một người gán độc lập (kế hoạch 10/10).
- Lợi ích của ViEGA phụ thuộc vào chênh lệch giá giữa model nhỏ và model lớn; đồ án báo cáo cả tỉ lệ gọi và chi phí USD đo thực tế.

## Chi phí
| Khoản                           | Đã chi      | Dự kiến thêm              |
| ---------------------------------| -------------| ---------------------------|
| Thuê GPU (Vast.ai, 2× RTX 3090) | $11,1       | ~$4–5                     |
| API Google (Gemini)             | $2,1        | ~$0,5                     |
| Kaggle                          | miễn phí    | —                         |
| **Tổng**                        | **≈ $13,2** | **≈ $18–19 khi hoàn tất** |
