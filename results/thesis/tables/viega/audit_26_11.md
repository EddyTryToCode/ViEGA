# Đối chiếu số liệu khóa luận (26/11), tính lại từ dữ liệu gốc

## A. Lần chạy đủ 2.548 câu VMMU (results/w3_qwen3vl_baseline_thinking)

- 2548 câu, đúng 1688 = 0.6625; sai 860.
- Dùng hết 12.000 token: 648 lời giải = 25.4%; đúng 38.1% so với 75.8% ở 1900 lời giải còn lại.
- Chiếm 401 trong 860 câu sai = 46.6%; chiếm 62.6% tổng token.

## B. Khảo sát lỗi ban đầu, 210 câu tập phát triển (results/thesis/runs/E1)

- Chạy gốc 69.0%, chạy lại cùng cấu hình nhiệt độ 0 63.3%; đổi kết quả 32/210 câu.

| Biến thể | Câu | Đúng | Hơn / kém lần chạy lại | McNemar p | Hiệu, điểm |
|---|---|---|---|---|---|
| Ảnh + chữ của đề do người gõ | 210 | 66.2% | +28/−22 | 0.480 | +2.9 |
| Ảnh + chữ + mô tả hình | 210 | 69.5% | +30/−17 | 0.079 | +6.2 |
| Chữ + mô tả hình, không ảnh | 210 | 71.0% | +30/−14 | 0.023 | +7.6 |
| Chỉ chữ, không ảnh | 210 | 48.6% | +28/−59 | 0.001 | -14.8 |

Holm trên năm cách sửa so với chạy lại (số +/− lấy từ interventions_i134.md): I1 p = 1.000, p Holm = 1.000, I2 p = 0.143, p Holm = 0.287, I3 p = 0.041, p Holm = 0.207, I4 p = 0.064, p Holm = 0.254, I5 p = 0.093, p Holm = 0.279

Nhãn loại lỗi (results/thesis/labels/annotation_final_v2.csv): 100 câu, 58 vào phân tích chính, 42 bị loại.
- Họ lỗi trong phân tích chính: {'INTEGRATION': 1, 'KNOWLEDGE': 24, 'NON_CONVERGENCE': 8, 'OTHER': 3, 'REASONING': 3, 'VISUAL_EVIDENCE': 19}; nhãn chính: {'E1-T': 1, 'E1-V': 9, 'E2/E3': 3, 'E4': 7, 'E5': 3, 'E6': 3, 'E8': 8, 'EK': 24}.
- Bị loại theo nhãn chính: {'E1-V': 2, 'E4': 1, 'E5': 1, 'E8': 5, 'EK': 1, 'NOT_A_MODEL_FAILURE': 12, 'UNCERTAIN': 20}; theo trạng thái đáp án: {'confirmed_wrong': 6, 'contested': 1, 'suspect': 8, 'unverified': 14, 'verified': 13}; theo người duyệt: {'amb': 2, 'gt': 9, 'ok': 31}.

## C. Bộ chuẩn 1.0 (final_bench_v1_0_scores.npz)

- Tương quan hạng giữa điểm năm công cụ trên 917 câu Chấm: từ 0.44 đến 0.73. pre–entropy 0.44; pre–text 0.60; pre–end 0.66; pre–self 0.48; entropy–text 0.63; entropy–end 0.51; entropy–self 0.49; text–end 0.73; text–self 0.59; end–self 0.70.
- Ngân sách kiểm 30% trên 1612 câu, tỉ lệ câu sai nằm trong 30% rủi ro nhất: tác tử 1.0 73.0%, Dò-sau 68.1%, entropy 64.2%, ngẫu nhiên 30%.
- Lái xe: 118 câu trong phần Chấm, Dò-sau AUROC 0.661; số câu Lái xe ở Học/Chọn: 0.
- VMMU Chấm: 417 câu thuộc 114 đề; Lái xe chiếm 28.3%.
- VMMU Chấm, sai thật theo nhãn 1.0: 95 câu; lời giải thứ hai đúng ở 27 câu (28%). Tỉ lệ nằm trong 30% rủi ro nhất: 56% (giải lại đúng) so với 66% (giải lại vẫn sai).

## D. Đáp án chuẩn EXAMS-V

- Hai lần tải (cache_02_11/exams_v_meta.json và exams_v_full, ngày 07/11): 1197 và 1197 câu, chung 1197, trùng đáp án 1197.
- Môn Hóa của tập dự trữ, 147 câu: Qwen bị tính sai 50.3% theo đáp án gốc, 19.0% theo nhãn sau kiểm mù (bản 1.0), 17.0% theo quy tắc thay thế.
- Cả tập dự trữ, 695 câu: 20.9% theo đáp án gốc, 12.2% theo nhãn 1.0; quy tắc thay thế trên 685 câu giữ lại 9.9%.
- Kiểm mù 24 câu MMMU-Pro: sửa 7, bỏ 5. Sai thực tế sau khi sửa, ở ngưỡng tái tạo đúng Bảng 4: mức 10%: 0.068; mức 20%: 0.184; mức 30%: 0.321.

## E. Gemma 4 trên các câu VMMU bất định nhất (test_02_11/gemma_first200.jsonl)

- 109 câu VMMU, Gemma chốt được 77; trên đúng 77 câu này Gemma đúng 70.1%, Gemini 94.8%; Gemini trên cả 109 câu 91.7%.

## F. Chia theo câu so với chia theo đề, Dò-sau lớp 24, phần Học

- 902 lời giải, VMMU 244: AUROC VMMU 0.770 khi chia theo đề, 0.750 khi chia theo câu.

