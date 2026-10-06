# Tài liệu liên quan — đã kiểm chứng (06/10/2026)

Mọi bài dưới đây được kiểm tra trực tiếp qua arXiv API (tiêu đề, tác giả, ngày đăng, abstract); BibTeX sinh tự động ở `docs/refs.bib`.
Cột "Dùng trong ViEGA" chỉ ghi điều **abstract** của bài nói; trước khi trích dẫn chi tiết (số liệu, phương pháp) trong báo cáo cần đọc full-text.

## A. Chẩn đoán tách nhận thức và suy luận (phần chẩn đoán)

| Bài | Abstract nói gì (tóm tắt) | Dùng trong thesis |
|---|---|---|
| **Lost in Perception** — Jaiswal et al., 2026, arXiv:2609.18991 (`jaiswal2026lost`) | Thí nghiệm 5 nhiệm vụ tách lỗi nhận thức/suy luận (vật lý, hình học); độ chính xác tăng từ ảnh thô → caption do người viết; suy luận thường bị cắt trước khi xong | Gần nhất với thang C0–C4. **Khác biệt của ta:** đề thi tiếng Việt đa môn, kiểm chứng GT, và dùng chẩn đoán để **định tuyến can thiệp** lúc test. Kết quả C3 > C0′ (+7,6 điểm, p=0,023) cùng chiều với họ |
| **Where MLLMs Fail and Why (CADET)** — Hu et al., 2026, arXiv:2609.38851 (`hu2026where`) | Phân rã nhân quả: cung cấp tiền đề đúng/sai để biết lỗi do năng lực đích hay do tiền đề; cung cấp **một** tiền đề quan trọng nhất đạt 84% lợi ích của cung cấp tất cả | Cơ sở cho khái niệm **"can thiệp tối thiểu"**: một can thiệp đúng chỗ thay vì cung cấp mọi thứ |
| **Prism** — Qiao et al., 2024, arXiv:2406.14544 (`qiao2024prism`) | Tách năng lực nhận thức và suy luận của VLM | Tiền lệ cho tách perception/reasoning bằng mô tả văn bản |
| **MMStar** — Chen et al., 2024, arXiv:2403.20330 (`chen2024are`) | Nhiều câu hỏi đa phương thức giải được không cần ảnh | Cờ PRIOR_SOLVABLE (C4 đúng) |
| **More Thought, Less Accuracy?** — Tian et al., 2025, arXiv:2509.25848 (`tian2025more`) | Suy luận dài làm model **bỏ quên ảnh** ("visual forgetting") | Giải thích cơ chế vì sao câu cạn budget hưởng lợi từ I5 (chuyển bằng chứng thị giác sang chữ từ đầu) |
| **MLLMs Know Where to Look (ViCrop)** — Zhang et al., 2025, arXiv:2502.17422 | Model nhạy với kích thước chi tiết nhỏ; can thiệp thị giác không cần huấn luyện (cắt/phóng to) | Cơ sở cho I4 (tự-zoom) — **chưa chạy** |

## B. Tín hiệu lỗi lúc test: độ dài suy luận, cạn budget (bộ định tuyến)

| Bài | Abstract nói gì | Dùng trong thesis |
|---|---|---|
| **Token Budget Saturation…** — Oladri et al., 2026, arXiv:2607.21433 (`oladri2026token`) | Hội tụ hai mốt: bài cạn budget đạt 6,6% so với 90,3% bài hội tụ (DeepSeek-R1-Distill-Qwen-7B, AIME) | Cùng hiện tượng với ta (C0′: 29% khi cạn budget so với 75%). Ủng hộ dùng cạn budget làm tín hiệu |
| **Stop Before You Fail** — Zhang et al., 2025, arXiv:2509.24711 (`zhang2025stop`) | Có tín hiệu sớm dự báo suy luận không hiệu quả; giám sát lúc test giảm token 62,7–93,6% | Tiền lệ cho dùng tín hiệu hành vi (black-box) để quyết định lúc test |
| **Between Underthinking and Overthinking** — Su et al., 2025, arXiv:2505.00127 (`su2025between`) | Quan hệ độ dài suy luận – đúng/sai; model overthink câu dễ, underthink câu khó | Bối cảnh cho tín hiệu độ dài (AUROC 0,76) |
| **How Language Models Fail** — Thoria et al., 2026, arXiv:2606.06635 (`thoria2026how`) | Hai kiểu lỗi: chốt sớm vào hướng sai, và bất định kéo dài | Đối chiếu với nhãn E8 (lặp vòng) và EK (chốt sai sớm) |

## C. Can thiệp thích ứng và định tuyến / cascade (ViEGA)

| Bài | Abstract nói gì | Dùng trong thesis |
|---|---|---|
| **Are Tools Always Beneficial? (AutoTool)** — Ma et al., 2026, arXiv:2605.19852 (`ma2026are`) | Dùng công cụ không phải lúc nào cũng có lợi; gọi thừa còn làm sai; đề xuất quyết định gọi công cụ thích ứng (RL) | Động cơ trực tiếp cho ViEGA: I5 áp đại trà thì hoà (+25/−27), áp có chọn lọc thì có lợi. **Khác biệt:** ViEGA không huấn luyện, dựa trên tín hiệu + chẩn đoán |
| **Is Escalation Worth It?** — Bouchard et al., 2026, arXiv:2605.06350 (`bouchard2026is`) | Điều kiện tối ưu cho cascade; phân rã lợi ích của escalation theo điểm so với ngẫu nhiên thành các số hạng AUROC; cascade 2 model là đủ | Khung đánh giá tầng ESCALATE (Qwen → Gemini): so với escalation ngẫu nhiên cùng tỉ lệ |
| **BEST-Route** — Ding et al., 2025, arXiv:2506.22716 (`ding2025bestroute`) | Định tuyến chọn model và số lần lấy mẫu theo độ khó; giảm tới 60% chi phí | Khung chi phí – chất lượng (đường Pareto) |

## D. Benchmark
`dang2025vmmu` (VMMU, arXiv:2508.13680), `yue2023mmmu` (MMMU, arXiv:2311.16502), `yue2024mmmupro` (MMMU-Pro, arXiv:2409.02813).

## Việc còn lại trước khi viết báo cáo
- Đọc full-text: Lost in Perception, CADET, AutoTool, Is Escalation Worth It?, Token Budget Saturation (các bài sẽ so sánh trực tiếp).
- Không trích số liệu nào ngoài abstract cho tới khi đã đọc full-text.
