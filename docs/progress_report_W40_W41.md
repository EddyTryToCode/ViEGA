# Báo cáo tiến độ — ViEGA / VMMU (29/09 – 11/10/2026)

**Đề tài:** Chẩn đoán lỗi và can thiệp thích ứng cho mô hình suy luận đa phương thức (Qwen3-VL-8B-Thinking) trên đề thi tiếng Việt (VMMU, 2.548 câu) — tác tử ViEGA
**Mốc:** báo cáo tiến độ 08/10 · nộp 15/10
**Chi phí đến nay:** ≈ $5,7 (Kaggle miễn phí; Vast.ai 2× RTX 3090 $5,3; Google API $0,4). Dự kiến tổng ≈ $17–20.

---

## Tuần trước (29/09 – 04/10): xây nền tảng chẩn đoán

### 1. Hạ tầng và quy trình (01/10)
- [x] Dọn repo, chuẩn hoá cấu trúc (`ViEGA/` là repo chính, `VMMU/` là repo gốc)
- [x] Pipeline thí nghiệm `src/thesis/`: nạp dữ liệu, prompt C0–C5 và I1–I7, client nhiều server, runner chạy tiếp được sau gián đoạn, ghi chi phí
- [x] Kế hoạch thesis và bản phân tích đăng ký trước (prereg): giả thuyết, tiêu chí, thống kê (Clopper–Pearson, McNemar, bootstrap, Holm)
- [x] Notebook Kaggle (2× T4, llama.cpp b11053, cùng model và tham số với baseline)

### 2. Kiểm tra đáp án (GT) của bộ dữ liệu (01–02/10)
- [x] Kiểm tra 169 câu mà cả Qwen và Gemini đều sai → **≥ 94 câu có đáp án đáng ngờ (≈ 3,9% benchmark)**
- [x] **Người xác nhận 34/34 lỗi GT** ở mức tin cậy cao
- [x] Sau khi loại câu lỗi: Qwen ≈ 68,9%, Gemini ≈ 94,9% (benchmark đang đánh giá thấp model)

### 3. Chuẩn bị gán nhãn (01/10)
- [x] Codebook lỗi v2 (E1-T/E1-V, E2/E3, E4, EK, E5, E6, E8) + công cụ gán nhãn
- [x] Chọn 100 ca (65 tập H + 35 tập F), gán nhãn trước bằng Claude

### 4. Thang chẩn đoán phản thực tế trên H (210 câu) — chạy Kaggle (02–04/10)
- [x] C0′ (chạy lại), C1 (ảnh cắt), C2 (ảnh + mô tả), C3 (mô tả, không ảnh), C4 (chỉ chữ): 1.050 lượt
- [x] Bộ kiểm tra toàn vẹn kết quả (chống "kết quả ảo")
- [x] Can thiệp ban đầu trên H: I5 (tự mô tả ảnh), I2 (suy luận có cấu trúc)

**Kết quả chính tuần trước**

| Điều kiện | Accuracy | So với C0′ (McNemar) |
|---|---|---|
| C0′ (chạy lại câu gốc) | 63,3% | — |
| C3: mô tả thay ảnh | **71,0%** | **+7,6 điểm, p = 0,023** |
| C4: chỉ chữ | 48,6% | −14,8 điểm, p = 0,001 |

→ Ảnh là cần thiết, nhưng model **khai thác ảnh kém** (nút thắt ở tri giác/tích hợp).
→ **Chạy lại cùng cấu hình làm 15% câu đổi đúng/sai** → mọi so sánh phải ghép cặp với C0′.
→ Câu **cạn thinking budget 12k** chỉ đúng 29% (so với 75%) → tín hiệu lỗi mạnh.

---

## Tuần này (05/10 – 11/10): ViEGA, đánh giá quy mô lớn, nhãn người

### Đã xong
**Hạ tầng (06/10)**
- [x] Chuyển sang Vast.ai 2× RTX 3090 (cùng loại GPU với baseline): dựng bằng 1 lệnh, tự kéo kết quả, tự kiểm tra, tự dừng khi GPU lỗi, theo dõi số dư
- [x] Tập **T** (200 câu VMMU giữ riêng để test) và **M** (150 câu MMMU-Pro, kiểm tra khái quát)

**Nhãn lỗi có người duyệt (06/10)**
- [x] Claude gán trước từ chuỗi suy luận thật (79/100 ca tái hiện được lỗi) → **người duyệt 100%**: 91 đồng ý, 3 không chắc, sửa 1 kết luận sai của Claude
- [x] Công cụ duyệt bằng tiếng Việt thường (3 câu hỏi đóng) + phân loại trạng thái đáp án
- [x] 58 ca cho phân tích chính: **thiếu/sai kiến thức 24**, lỗi thị giác 19, lặp vòng/không hội tụ 8, khác 7

**Can thiệp và ViEGA (06–07/10)** — mọi luật được khoá (commit) **trước** khi chấm tập test
- [x] I7 (nới thinking budget lên 24k): không hiệu quả (+8/−7); 32/55 câu vẫn cạn budget ở 24k
- [x] **V0** (tự can thiệp I5 khi cạn budget), toàn VMMU: 67,1% → 67,3%, **không hiệu quả**. Đối chứng "chạy lại" cho thấy I5 không hơn trả lời lại → kết quả âm tính có đối chứng
- [x] **V1** (bộ định tuyến chuyển câu khó lên Gemini, học trên VMMU trừ T) trên **T**:

| Tỉ lệ chuyển lên Gemini | V1 | Chọn ngẫu nhiên |
|---|---|---|
| 20% | 81,5% | 73,2% |
| 30% | 84,5% | 75,0% |
| 45% | 89,0% | 79,5% |

  Mốc: Qwen 68,0%, Gemini 93,5%.
- [x] **V2** (tác tử có bộ nhớ kinh nghiệm, học trực tuyến, **không dùng đáp án đúng**): ngang V1. Trên MMMU-Pro, khi chuyển 30% câu: V2 65,3% = V1 65,3% > ngẫu nhiên 61,6%
- [x] V3-probe (tín hiệu nhất quán khi bỏ ảnh): +1 điểm, chưa có ý nghĩa thống kê
- [x] Tài liệu: 35+ bài **đã kiểm chứng trên arXiv** (ICLR/NeurIPS/ICML/CVPR/ECCV 2023–2026) + BibTeX

### Đang chạy (máy thuê, tự động)
- [ ] Đối chứng "chạy lại" trên 550 câu cạn budget (tập X)
- [ ] Mô tả do máy viết (Gemini Flash-Lite) thay cho mô tả người trên H và T: phương pháp có mở rộng được không cần người không?
- [ ] Thang chẩn đoán trên F (200 câu sai) → chẩn đoán từ 65 lên **265 câu sai**
- [ ] Biến thể tự động C1/C2/C4 trên H

### Sẽ làm (08–11/10)
- [ ] **08/10:** báo cáo tiến độ (bảng và hình: thang chẩn đoán, ViEGA V0/V1/V2, đường chi phí–độ chính xác)
- [ ] **08–09/10:** phân tích F (265 câu), độ khớp mô tả máy/người, đối chứng X; báo cáo thêm bản "VMMU trừ H"
- [ ] **09–10/10:** đọc full-text 5 bài cốt lõi; viết chương Phương pháp và Thí nghiệm
- [ ] **10/10:** gửi bạn cùng lớp gán mù 30 ca (κ độc lập)
- [ ] **11/10:** viết chương Kết quả

---

## Kế hoạch đến khi nộp (12–15/10)
- [ ] 12/10: nhận nhãn gán mù → tính κ; hoàn thiện Kết quả và Thảo luận
- [ ] 13/10: Hạn chế và hướng phát triển; rà soát số liệu (mọi con số truy được tới file kết quả)
- [ ] 14/10: dự phòng, slide
- [ ] **15/10: nộp**

## Kết luận dự kiến
1. **Chẩn đoán:** lỗi của Qwen3-VL-8B-Thinking chủ yếu do **thiếu kiến thức** và **không hội tụ**, cộng với tri giác ảnh kém. Ngoài ra ~3,9% câu VMMU có đáp án đáng ngờ.
2. **Can thiệp trong chính model** (tự mô tả, nới budget, suy luận có cấu trúc, tự nhất quán) **không sửa được lỗi trên quy mô lớn** (kết quả âm tính có đối chứng).
3. **ViEGA** biết **khi nào cần trợ giúp**: 68% → 81–89% khi chỉ chuyển 20–45% câu, hơn chọn ngẫu nhiên 8–10 điểm; **học được không cần đáp án đúng** và **chuyển được sang MMMU-Pro**.

## Rủi ro và hạn chế
- Tập test T chỉ 200 câu (khoảng tin cậy ±5–6 điểm); hiệu ứng tự can thiệp nhỏ.
- Độ đồng thuận nhãn hiện bị ảnh hưởng vì người duyệt thấy nhãn của Claude trước → cần κ gán mù.
- Kết quả phụ thuộc giá Gemini rất rẻ; chi phí báo cáo bằng tỉ lệ gọi và USD đo thực tế.
