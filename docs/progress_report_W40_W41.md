# Báo cáo tiến độ đồ án — tuần 29/09–04/10 và tuần 05/10–11/10

**Đề tài:** Từ chẩn đoán lỗi đến can thiệp thích ứng cho mô hình suy luận đa phương thức: phương pháp phản thực tế và tác tử ViEGA trên đề thi tiếng Việt
**Sinh viên:** Hoàng Minh Quyền · **Báo cáo:** 08/10/2026 · **Nộp:** 15/10/2026
**Mô hình nghiên cứu:** Qwen3-VL-8B-Thinking — mô hình mở 8 tỉ tham số, đọc được ảnh, có bước "suy nghĩ" trước khi trả lời; chạy trên máy tự thuê.
**Dữ liệu:** VMMU — 2.548 câu trắc nghiệm đề thi Việt Nam (Toán, Lý, Hoá, Sinh, Địa, IQ, Lái xe); mỗi câu là **một ảnh chụp trang đề** gồm cả chữ lẫn hình. Kiểm chứng thêm trên MMMU-Pro (đề thi đại học tiếng Anh, 30 môn, cùng dạng ảnh).

---

## Tóm tắt (đọc trong 1 phút)

1. **Chẩn đoán:** Qwen đúng 67% đề VMMU. Thí nghiệm thay đổi đầu vào có kiểm soát cho thấy model **cần ảnh nhưng đọc ảnh kém**: thay ảnh bằng mô tả bằng lời → đúng nhiều hơn (+7,6 điểm, p = 0,023). Mô tả do máy viết cho hiệu ứng tương đương mô tả người trên H (+8,9 điểm, p = 0,005), nhưng **không lặp lại trên tập giữ riêng T** (67,5% → 66,5%): giúp câu bí và câu số liệu, hại câu đố hình (IQ).
2. **Phân tích lỗi có người duyệt** (100 ca): lỗi chủ yếu do **thiếu kiến thức** (luật giao thông, quy ước biểu đồ) và **suy nghĩ lặp vòng không ra kết luận**.
3. **Lỗi của bộ dữ liệu:** khoảng **3,9% câu VMMU có đáp án đáng ngờ**; 34 câu đã được người xác nhận sai đáp án.
4. **Các cách để model tự sửa đều không đạt ngưỡng** trên quy mô lớn, có nhóm đối chứng: tự mô tả ảnh, nghĩ lâu gấp đôi, suy luận có cấu trúc, tham khảo kinh nghiệm cũ; riêng tự bỏ phiếu 5 lời giải có xu hướng tốt (+5 điểm) nhưng chưa có ý nghĩa thống kê và tốn gấp 9 lần.
5. **Tác tử ViEGA biết khi nào cần trợ giúp:** chỉ chuyển 20–45% câu khó sang mô hình mạnh (Gemini) → độ chính xác **68% → 81–89%**, luôn hơn chọn ngẫu nhiên 8–10 điểm; có **chế độ cam kết chất lượng** với bảo đảm thống kê; phiên bản V2 **tự học không cần đáp án đúng** và vẫn hoạt động trên MMMU-Pro. Đối chứng cơ chế: với model **không có bước suy nghĩ**, ViEGA mất tác dụng → tín hiệu nằm ở chuỗi suy nghĩ.
6. **Chi phí đến nay ≈ $15** (thuê GPU $13,0; API Google $2,1).

---

## Bảng chú thích ký hiệu

### Các tập câu hỏi
| Ký hiệu | Tên gọi | Gồm những gì | Dùng để làm gì |
|---|---|---|---|
| **VMMU** | Toàn bộ benchmark | 2.548 câu | Đánh giá trên quy mô đầy đủ |
| **H** | Tập phát triển | 210 câu VMMU ngẫu nhiên, **có mô tả ảnh do người viết** | Thí nghiệm chẩn đoán; **viết luật** cho ViEGA |
| **T** | Tập kiểm tra giữ riêng | 200 câu VMMU ngẫu nhiên khác H | **Chỉ để chấm điểm**; luật luôn được khoá trước khi xem T |
| **TR** | Câu rủi ro cao của T | 60 câu T mà ViEGA đánh giá rủi ro cao nhất | Thử các cách giúp model tự giải |
| **F** | Tập câu sai bổ sung | 200 câu Qwen làm sai, chọn đều theo môn | Mở rộng chẩn đoán (từ 65 lên 265 câu sai) |
| **X** | Câu "bí" còn lại | 550 câu VMMU model hết giới hạn suy nghĩ, ngoài H và T | Kiểm tra can thiệp trên quy mô lớn |
| **M** | MMMU-Pro | 150 câu (trong 1.730) từ benchmark quốc tế tiếng Anh, 30 môn | Kiểm tra phương pháp **không chỉ đúng với VMMU** |

### Các phiên bản đầu vào trong thí nghiệm chẩn đoán ("thang phản thực tế")
Giữ nguyên câu hỏi, chỉ thay **cách đưa thông tin** cho model → xem độ chính xác đổi thế nào → suy ra lỗi nằm ở khâu nào.

| Ký hiệu | Model nhận được gì | Trả lời câu hỏi |
|---|---|---|
| **C0** | Ảnh trang đề gốc | Mốc ban đầu |
| **C0′** | Y hệt C0, **chạy lại lần hai** | Kết quả có ổn định không? (mốc so sánh chính) |
| **C1** | Chữ của đề + ảnh đã cắt chỉ còn hình | Lỗi có do phải "đọc chữ trong ảnh"? |
| **C2** | Như C1 + mô tả hình bằng lời | Mô tả có bổ trợ cho ảnh? |
| **C3** | Chữ của đề + mô tả hình bằng lời, **không ảnh** | Nếu ai đó "nhìn hộ", model có giải được? |
| **C4** | Chỉ chữ của đề | Câu có giải được mà không cần hình? |

### Các can thiệp đã thử
| Ký hiệu | Tên gọi | Cách làm |
|---|---|---|
| **I2** | Suy luận có cấu trúc | Bắt trình bày theo khung: bằng chứng → thông tin → lập luận → đáp án |
| **I5** | Tự mô tả ảnh | Model tự mô tả ảnh thành chữ, rồi giải lại chỉ dựa trên chữ |
| **I7** | Nghĩ lâu hơn | Tăng giới hạn suy nghĩ từ 12.000 lên 24.000 token |
| **I8 / I9** | Tham khảo kinh nghiệm | Đưa cho model lời giải của 3 câu tương tự từng được Gemini giải (I8); đối chứng: 3 câu chọn ngẫu nhiên (I9) |
| **SC** | Tự bỏ phiếu (self-consistency) | Model giải 5 lần độc lập có yếu tố ngẫu nhiên, lấy đáp án được chọn nhiều nhất |
| **Chuyển tầng** | Hỏi mô hình mạnh hơn | Gửi câu đó sang Gemini 3.8 Flash (mô hình thương mại, đúng ~92%) |

### Các phiên bản tác tử ViEGA
| Phiên bản | Ý tưởng | Học từ đâu |
|---|---|---|
| **V0** | Luật: nếu model **hết giới hạn suy nghĩ** thì can thiệp | Viết tay từ H |
| **V1** | Ước lượng **rủi ro** từ tín hiệu lúc làm bài (độ dài suy nghĩ, môn, độ dài đề…) → chuyển các câu rủi ro nhất sang Gemini theo **ngân sách** (vd. tối đa 30% câu) | VMMU trừ T, có dùng đáp án |
| **V1 – chế độ bảo đảm** | Người dùng đặt "câu tự trả lời sai ≤ 15%"; ViEGA tự tính cần chuyển bao nhiêu câu, **bảo đảm thống kê 95%** | Hiệu chỉnh trên VMMU trừ T |
| **V2** | **Tự học dần trong lúc làm việc**: mỗi lần hỏi Gemini, ghi "mình có trả lời khác Gemini không" vào **bộ nhớ kinh nghiệm** rồi tự cập nhật | **Không dùng đáp án đúng** |

### Thuật ngữ và chỉ số
| Thuật ngữ | Nghĩa |
|---|---|
| **Giới hạn suy nghĩ** | Số token tối đa model được "nghĩ" trước khi buộc trả lời (12.000, như baseline). **Hết giới hạn** = nghĩ đến hết mà chưa ra kết luận → đang bí |
| **GT** | Đáp án chính thức của bộ dữ liệu |
| **So sánh ghép cặp / McNemar** | So hai cách làm **trên cùng các câu**, đếm "sai → đúng" và "đúng → sai". **p < 0,05** = khác biệt có ý nghĩa thống kê |
| **AUROC** | Khả năng phân biệt câu sai/đúng của một tín hiệu: 0,5 = đoán mò, 1,0 = hoàn hảo |
| **Chọn ngẫu nhiên** | Mốc so sánh: chuyển **cùng số lượng** câu sang Gemini nhưng chọn bừa |
| **Khoá luật trước khi chấm** | Luật được lưu (commit, có thời điểm) **trước** khi mở kết quả tập kiểm tra |
| **Kết quả âm tính có đối chứng** | Can thiệp được chứng minh **không** hiệu quả, có nhóm đối chứng |

---

## TUẦN TRƯỚC (29/09 – 04/10): xây nền tảng và chẩn đoán

### 1. Hạ tầng thí nghiệm (01/10)
- [x] Quy trình chung: tạo đầu vào, gọi model, lưu kết quả từng câu (chạy tiếp được khi gián đoạn), ghi chi phí.
- [x] **Kế hoạch phân tích đăng ký trước**: giả thuyết, cách đo, kiểm định thống kê ghi **trước** khi có kết quả.
- [x] Chạy miễn phí trên Kaggle (2 GPU T4), đúng phần mềm (llama.cpp b11053), model và tham số như baseline.

### 2. Kiểm tra đáp án của bộ dữ liệu (01–02/10)
- [x] Giải lại 169 câu mà **cả Qwen lẫn Gemini đều sai** → **≥ 94 câu đáp án đáng ngờ** (≈ 3,9% VMMU); sinh viên **xác nhận 34/34** câu sai đáp án mức chắc chắn.
- [x] Loại các câu này: Qwen ≈ 68,9%, Gemini ≈ 94,9% → benchmark đang **đánh giá thấp** các mô hình.

### 3. Thí nghiệm chẩn đoán trên H (02–04/10)
| Model nhận được | Độ chính xác | So với chạy lại C0′ (sai→đúng / đúng→sai) |
|---|---|---|
| Ảnh gốc, chạy lại (C0′) | 63,3% | — |
| Chữ + ảnh cắt (C1) | 66,2% | +28 / −22 (không ý nghĩa) |
| Chữ + ảnh cắt + mô tả (C2) | 69,5% | +30 / −17 (p = 0,08) |
| **Chữ + mô tả, không ảnh (C3)** | **71,0%** | **+30 / −14 (p = 0,023)** |
| Chỉ chữ (C4) | 48,6% | +28 / −59 (p = 0,001) |

- Bỏ ảnh → kém đi nhiều (C4): **ảnh là cần thiết**. Nhưng khi thông tin ảnh được **diễn đạt bằng lời** (C3) → **tốt hơn** tự nhìn ảnh: **khâu đọc hiểu ảnh là điểm yếu**.
- **Chạy lại y hệt, 15% câu đổi kết quả** → mọi so sánh phải ghép cặp với lần chạy lại.
- Câu **hết giới hạn suy nghĩ** chỉ đúng **29%** (so với 75%) → dấu hiệu cảnh báo dùng được ngay lúc làm bài.

---

## TUẦN NÀY (05/10 – 11/10): tác tử ViEGA và đánh giá quy mô lớn

### 4. Hạ tầng quy mô lớn (06/10)
- [x] Thuê 2 GPU RTX 3090 (cùng loại GPU với baseline gốc). Tự động hoàn toàn: dựng máy 1 lệnh, hàng đợi liên tục, tự kéo kết quả và kiểm tra mỗi 45 phút, tự dừng khi GPU lỗi (đã xảy ra 1 lần, đã xử lý), theo dõi số dư.
- [x] Tạo tập kiểm tra giữ riêng **T** và tập quốc tế **M (MMMU-Pro)**.

### 5. Phân tích lỗi có người duyệt (06/10)
- [x] 100 câu sai gán nhãn theo bộ quy tắc dựa trên **chuỗi suy nghĩ thật** của model (79/100 tái hiện được lỗi).
- [x] Sinh viên **duyệt toàn bộ** bằng công cụ trực quan: đồng ý 91, không chắc 3, **phát hiện và sửa 1 kết luận sai** của máy.

| Loại lỗi (58 câu đáp án đã kiểm chứng) | Số câu | Ví dụ |
|---|---|---|
| **Thiếu/sai kiến thức, luật** | **24** | Nhầm ý nghĩa biển báo; chọn sai loại biểu đồ |
| **Lỗi thị giác** | **19** | Đọc nhầm số liệu giữa hai chuỗi trên biểu đồ |
| **Lặp vòng, không hội tụ** | **8** | Lặp một câu hàng chục lần tới khi hết giới hạn |
| Khác | 7 | Suy ra đúng nhưng ghi nhầm chữ cái |

### 6. Mô tả do máy viết thay mô tả do người (07/10) — **mới**
| Trên H (203 câu) | Đúng | So với C0′ |
|---|---|---|
| Ảnh gốc (C0′) | 64,0% | — |
| Mô tả **người viết**, không ảnh | 72,4% | +30 / −13 (p = 0,014) |
| Mô tả **Gemini Flash-Lite viết**, không ảnh | **72,9%** | **+28 / −10 (p = 0,005)** |

→ Trên H, máy và người **tương đương** (+21 / −20).

**Kiểm chứng trên tập giữ riêng T (194 câu ngẫu nhiên): không lặp lại** — 67,5% → 66,5% (+19/−21). Hiệu ứng phụ thuộc loại câu: giúp câu bí (21,7% → 30,4%), Địa (71% → 79%), Toán (86% → 92%); **hại IQ** (65% → 45%) vì câu đố hình mất thông tin khi chuyển thành chữ. H không có câu IQ nào — giải thích sự khác biệt.

### 7. Các cách để model tự sửa (06–07/10) — đều **không hiệu quả**
| Can thiệp | Quy mô | Kết quả | Giải thích |
|---|---|---|---|
| **Nghĩ lâu gấp đôi** (I7) | 55 câu bí | 29,1% → 30,9% (+8/−7) | 32/55 câu **vẫn bí** dù nghĩ gấp đôi |
| **Tự mô tả ảnh khi bí** (I5, luật V0) | Toàn VMMU, 641 câu bí | 67,1% → 67,3% (+117/−112) | Không hơn việc đơn giản là **chạy lại lần hai** (đối chứng 550 câu) |
| **Suy luận có cấu trúc** (I2) | 65 câu sai | +6 / −4 | |
| **Tham khảo kinh nghiệm cũ** (I8) | 60 câu rủi ro cao | 30,0% → 26,7%; **không hơn kinh nghiệm ngẫu nhiên** (I9: +6/−6) | Lợi ích nhỏ chỉ ở câu gần trùng đề cũ → không đưa vào ViEGA |
| **Tự bỏ phiếu 5 lời giải** (SC) | 60 câu rủi ro cao | 30,0% → 35,0% (+9/−6, p = 0,61) | Xu hướng tốt nhưng chưa đạt ngưỡng đăng ký trước; tốn gấp 9 lần |

→ Khớp với tài liệu: mô hình **không tự sửa được lập luận khi thiếu phản hồi bên ngoài** (Huang et al., ICLR 2024); và khớp với chẩn đoán: **lỗi chủ yếu là thiếu kiến thức**.

### 8. Tác tử ViEGA — biết khi nào cần trợ giúp (06–07/10)
**Ý tưởng:** Qwen chạy miễn phí; Gemini giỏi hơn nhưng tính tiền. ViEGA để Qwen làm trước, **tự ước lượng rủi ro**, chỉ chuyển những câu rủi ro nhất sang Gemini — đúng khung **"phân bổ tính toán theo độ khó"** của Snell et al. (Google DeepMind, 2024).

**Chế độ ngân sách — tập kiểm tra giữ riêng T** (luật khoá trước khi chấm; Qwen 68,0%, Gemini 93,5%):
| Chuyển sang Gemini | **ViEGA** | Chọn ngẫu nhiên | Sửa đúng / làm hỏng |
|---|---|---|---|
| 20% câu | **81,5%** | 73,2% | 27 / 0 |
| 30% câu | **84,5%** | 75,0% | 33 / 0 |
| 45% câu | **89,0%** | 79,5% | 44 / 2 |

**Chế độ bảo đảm — tập T** (mục tiêu: câu ViEGA tự trả lời sai không quá ε, độ tin cậy 95%):
| Mục tiêu | ViEGA tự trả lời | Sai thực tế | Đạt? | Độ chính xác chung |
|---|---|---|---|---|
| ≤ 15% | 45% số câu | 8,9% | ✅ | **90,5%** |
| ≤ 20% | 63% | 13,5% | ✅ | 87,0% |
| ≤ 25% | 73,5% | 17,0% | ✅ | 83,5% |

**V2 — tự học từ kinh nghiệm, không dùng đáp án đúng** (bộ nhớ 592 kinh nghiệm, 23 lần tự cập nhật):
| Chuyển 30% câu | V2 (không đáp án) | V1 (có đáp án) | Ngẫu nhiên |
|---|---|---|---|
| Tập kiểm tra T | 83,5% | 85,0% | 75,7% |
| **MMMU-Pro (tiếng Anh, 30 môn lạ)** | **65,3%** | 65,3% | 61,6% |

**Đối chứng cơ chế — thay Qwen-Thinking bằng Qwen-Instruct (không có bước suy nghĩ):** khả năng phân biệt câu sai rơi từ AUROC 0,76 xuống **0,57** (gần đoán mò) → **chính chuỗi suy nghĩ để lộ dấu hiệu "đang bí"**; ViEGA khai thác đúng tín hiệu này.

**Giới hạn đã phát hiện:** chế độ bảo đảm **không giữ được khi sang MMMU-Pro** (Qwen đúng 54% thay vì 67% → ngưỡng cũ quá lạc quan). Thứ tự rủi ro vẫn chuyển được, nhưng ngưỡng phải **hiệu chỉnh lại với vài trăm câu của miền mới**.

### 9. Tổng quan tài liệu
- [x] **40+ bài báo đã được kiểm chứng tồn tại** trực tiếp trên arXiv, gồm ICLR, NeurIPS, ICML, CVPR, ECCV, EMNLP, COLM (2023–2026); danh mục trích dẫn tự sinh để tránh sai sót.

### Đang chạy tự động (dự kiến xong 07–08/10)
- [ ] **MMMU-Pro đầy đủ (1.730 câu)** — đăng ký trước tiêu chí (`docs/mmmu_pro_prereg.md`); Qwen chạy trên GPU thuê, Gemini chạy qua đêm. *Kết quả sáng 08/10.*
- [ ] Thí nghiệm chẩn đoán trên tập **F** (200 câu sai) → tổng **265 câu sai** được chẩn đoán.

---

## Kế hoạch đến khi nộp

| Ngày | Việc |
|---|---|
| **08/10** | Báo cáo tiến độ 14h30. Phân tích MMMU-Pro đầy đủ theo kế hoạch đã đăng ký. |
| 08–09/10 | Phân tích tập F (265 câu sai); bổ sung kết quả "VMMU trừ H"; phân tích ViEGA theo từng môn trên toàn VMMU. |
| 09–10/10 | Đọc toàn văn 5 bài cốt lõi; viết chương Phương pháp và Thí nghiệm. |
| 10/10 | Nhờ người thứ hai gán nhãn độc lập 30 câu (không xem nhãn của máy) để đo mức đồng thuận. |
| 11–12/10 | Viết chương Kết quả, Thảo luận; tính mức đồng thuận. |
| 13/10 | Hạn chế, hướng phát triển; rà soát mọi con số truy được tới file kết quả. |
| 14/10 | Dự phòng; slide bảo vệ. |
| **15/10** | **Nộp.** |

## Đóng góp dự kiến
1. **Phương pháp chẩn đoán lỗi đáng tin cậy** cho mô hình suy luận đa phương thức — thí nghiệm thay đổi đầu vào có kiểm soát, mở rộng được bằng mô tả máy; phân tích lỗi có người duyệt; phát hiện lỗi đáp án của bộ dữ liệu.
2. **Bằng chứng quy mô lớn, có đối chứng** rằng các cách để model tự sửa (5 phương pháp) không khắc phục được loại lỗi này.
3. **Tác tử ViEGA**: biết khi nào cần trợ giúp, có cam kết chất lượng, tự học không cần đáp án, khái quát sang benchmark tiếng Anh; cơ chế được xác nhận bằng đối chứng với model không suy nghĩ.

## Hạn chế hiện tại
- Tập kiểm tra T có 200 câu (sai số ±5–6 điểm); MMMU-Pro mới có 150 câu.
- Người duyệt nhãn thấy nhãn của máy trước → mức đồng ý 97% có thể cao hơn thực tế → cần người gán độc lập.
- Lợi ích của ViEGA phụ thuộc chênh lệch giá giữa model nhỏ và model lớn; báo cáo cả tỉ lệ gọi và USD đo thực tế.
- Cam kết chất lượng chỉ giữ khi dữ liệu mới giống dữ liệu hiệu chỉnh.

## Chi phí
| Khoản | Đã chi | Dự kiến thêm |
|---|---|---|
| Thuê GPU (Vast.ai, 2× RTX 3090) | $13,0 | ~$5 (hàng đợi hiện tại) + ~$3 nếu chạy MMMU-Pro đầy đủ |
| API Google (Gemini) | $2,1 | ~$7–8 nếu chạy MMMU-Pro đầy đủ |
| Kaggle | miễn phí | — |
| **Tổng** | **≈ $15** | **≈ $20 (không MMMU-Pro) · ≈ $30 (có MMMU-Pro)** |
