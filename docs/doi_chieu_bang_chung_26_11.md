# Sổ đối chiếu bằng chứng (26/11/2026)

Mục đích: mỗi mô tả phương pháp và mỗi con số trong khóa luận và slide đều có nguồn: một tệp kết quả, một đoạn mã, hoặc một lần tính lại từ dữ liệu gốc. Khi bị hỏi "số này lấy từ đâu", mở dòng tương ứng ở đây.

Các con số chưa có bảng nguồn riêng được tính lại bằng `python scripts/audit_26_11.py --states`. Kết quả nằm ở `results/thesis/tables/viega/audit_26_11.md`, viết tắt là **audit** trong sổ này. Mọi đường dẫn tính từ `ViEGA/`.

## 1. Những chỗ đã sửa trong lần đối chiếu này

| Chỗ | Trước | Sau | Bằng chứng |
|---|---|---|---|
| Ch2, ch3 bảng công cụ, slide dự phòng 28: công cụ entropy | "độ tự tin theo cửa sổ trượt", "cài theo bài gốc" | hồi quy logistic trên các thống kê entropy và log-xác suất của cả lời giải; thêm đoạn liệt kê các thống kê | `scripts/explore_new_signals_31_10.py`, hàm `entropy_features`; `scripts/score_test_02_11.py`, hàm `entropy_of`; `scripts/score_reserve_07_11.py`, `fit_tools` với `"entropy": (F, C=1)` |
| Ch3 Công thức 3.5 và Thuật toán 3.1 | thiếu bước tự kiểm của Kế hoạch | thêm chỉ báo κ và bước tự kiểm; nói rõ Kế hoạch và bộ gộp được đánh giá riêng | `src/thesis/agent.py`: `Planner.plan`, `PostCheck`, `keep` |
| Ch3 bảng thành phần: C của bộ dò | "chọn trên Học và Chọn" | chọn bằng kiểm định chéo ở giai đoạn thử nghiệm đầu rồi giữ cố định | `docs/adaptive_plan_FROZEN.md` dòng 52–53; `docs/benchmark_02_11_lock.md` dòng 13 |
| Ch3 nguyên tắc chia theo đề | "chia theo câu 0,824, theo đề 0,799" | bỏ con số không có nguồn; tính lại: 0,770 theo đề, 0,750 theo câu | audit mục F |
| Ch3 kiểm đáp án chuẩn | "người giải" | ghi rõ người giải là trợ lý AI Claude | `results/thesis/viega/label_audit_v1_0.json`, trường `mo_ta` |
| Ch4 độ chính xác của lần chạy đủ VMMU | 66,3% | 66,2% | audit mục A: 1.688/2.548 = 0,6625 |
| Ch4 bỏ hình | giảm 14,7 điểm | giảm 14,8 điểm, từ 63,3% xuống 48,6% | audit mục B |
| Ch4 vì sao gộp công cụ không hơn | tương quan 0,61 đến 0,86 | tương quan hạng 0,44 đến 0,73 trên 917 câu | audit mục C |
| Ch4 đường học | khoảng 100/460/1.600 | 112/238/457/921/1.594/2.293, có chỗ giảm ở 238 | `results/thesis/tables/viega/learning_curve_13_11.md` |
| Ch4 nguồn kiểm chứng tại chỗ: +0,058 | gán cho PaddleOCR | +0,058 là chữ do người gõ trên 96 câu; OCR trên 504 câu chỉ +0,007 | `results/thesis/tables/viega/views_02_11.txt` dòng 2; `view_val_02_11.md` dòng 11 |
| Ch4 Gemma so với Gemini | 70,1% so với 91,7% | 70,1% so với 94,8% trên cùng 77 câu | audit mục E |
| Ch4 giả thuyết 2, khoảng tin cậy | [−0,072; −0,014] | [−0,071; −0,012], đúng bảng giả thuyết | `benchmark_test_02_11.md` dòng 58 |
| Ch4 phần đáp án chuẩn sai | "nhãn đã sửa" lẫn giữa hai cách | tách rõ quy tắc thay thế, tức tính câu Qwen = Gemini ≠ đáp án chuẩn là Qwen đúng, với nhãn sau kiểm mù | `scripts/explore_clean_08_11.py` dòng 6 và 37; `final_bench_v1_0.py` hàm `audit` |
| Ch4 môn Hóa của tập dự trữ | còn 17% | 19,0% theo nhãn sau kiểm mù; 17,0% là theo quy tắc thay thế | audit mục D |
| Ch4 phát lại cấp ngân sách trên VMMU | "tác tử còn đúng hơn" | thêm khoảng tin cậy [−0,5; +5,6] điểm, chưa đủ để nói đúng hơn | `results/thesis/tables/viega/agent.md` dòng 25 |
| Ch4 năm mô hình | entropy Instruct 0,549, GLM 0,743 | 0,547 và 0,739 trên toàn bộ câu của mỗi mô hình, khớp kiểm định | `mm_14_11.md` dòng 5–9 |
| Ch4 bảng năm mô hình | không nói vì sao ô Ministral đạt dù khoảng tin cậy chạm 0 | ghi rõ: p một phía sau Holm 0,030; khoảng hai phía | `mm_14_11.md` dòng 19 |
| Ch4 thiết lập: số lần bootstrap | 2.000 đến 4.000 | 4.000 cho giả thuyết chính, 1.000 đến 2.000 cho phân tích phụ | `score_test_02_11.py` dòng 88–92; `score_layers_02_11.py` dòng 57 |
| Ch1, tóm tắt, ch4, ch5, slide: chạy thật | chỉ nói bớt 46% | nói cả hai lần: 46% ở lần 1, 25% với độ chính xác thấp hơn 2,6 điểm ở lần 2 | `agent_live.md`, `agent_live2.md` |
| Ch4, ch5: tác tử so với quy tắc khi cấp ngân sách | "tác tử hơn" | ngang quy tắc có bộ dò trên MMMU-Pro, ít token hơn trên VMMU | `agent.md` |
| Ch4 tác tử so với bộ định tuyến cùng chi phí | "ngang" | thêm: ở chi phí 0,1 tác tử kém 0,004, khoảng nằm dưới 0 | `agent_vs_rules_21_11.md` dòng 8 |
| Bảng leo thang | tràn lề | chia cột lại | biên dịch không còn hộp tràn |

## 2. Mô tả phương pháp, đối chiếu với mã

| Mô tả trong khóa luận | Mã | Ghi chú khi bị hỏi |
|---|---|---|
| Dò-trước đọc ở token cuối của đề, Dò-sau ở dấu { của đáp án, lớp 24 | `scripts/score_test_02_11.py`, `read_state`: vị trí 0 là trước khi nghĩ, vị trí 3 là "{", có kiểm `assert` | Lớp đánh số từ 1 tới 36 |
| Bộ dò: chuẩn hóa từng chiều, hồi quy logistic C = 0,001 trên 4.096 chiều | `score_reserve_07_11.py`, `fit_tools`: `"pre"`, `"end"` với `.001` | C cố định từ đầu, xem mục 1 |
| Luật chọn lớp 3 bước | `score_layers_02_11.py` dòng 86–92 | Một lớp vào tập khi phân vị 5% của hiệu bootstrap giữa lớp tốt nhất và nó không lớn hơn 0, bootstrap 1.000 lần theo đề. Tập chung: Dò-trước 23–27, Dò-sau 13 và 21–24. Lớp đã lưu duy nhất trong cả hai là 24. Nguồn: `layers_02_11.md` |
| Vì sao chỉ ưu tiên 8 lớp đã lưu | `score_layers_02_11.py` dòng 92 | Trạng thái của mọi phần dữ liệu chỉ được lưu ở các lớp 6, 12, 16, 20, 24, 28, 32, 36; chọn lớp khác phải đọc lại toàn bộ |
| Công cụ entropy | `explore_new_signals_31_10.py` dòng 50–62; `score_test_02_11.py` dòng 38–39 | Mã tính 11 đặc trưng trên cả lời giải. Đặc trưng thứ nhất là cờ "xong trong N token", luôn bằng 1 vì N = 10^6. Mười đặc trưng còn lại được liệt kê trong ch3. Từ chuyển ý gồm wait, but, however, hmm, actually, alternatively, because, although, maybe, perhaps, khoan, nhưng, tuy, vì, có lẽ. Xác suất token tính trong lượt đọc lại fp16 (`scripts/extract_states.py` dòng 8) |
| Chữ của lời giải | `score_test_02_11.py`, `text_tool` | TF-IDF, max_features 80.000, từ và cặp từ, sublinear_tf, min_df 3, hồi quy logistic C = 1, trên 6.000 ký tự cuối |
| Tự chấm | `scripts/extract_any_14_11.py`, `ASK`; `self_of` | Câu hỏi: "Đáp án trên của bạn đúng hay sai? Chỉ trả lời một chữ số: 1 nếu đúng, 2 nếu sai." Điểm = −logit(P(1)/(P(1)+P(2))) |
| Bộ gộp | `score_reserve_07_11.py`, `head`; `score_test_02_11.py`, `groups_folds` | Chuẩn hóa, hồi quy logistic C = 1 trên 5 điểm chéo; GroupKFold 5 phần theo đề, hoán vị nhóm hạt 3407 |
| Kế hoạch: 200 câu gần nhất, lưới 0..12.000 bước 1.000 | `src/thesis/agent.py`: `budget_grid`, `Planner(k=200)`, `plan` | Không hội tụ: từ 11.900 token (`loop_tokens`) |
| Kế hoạch: bước tự kiểm | `agent.py`, `PostCheck` | Hồi quy logistic trên log(1+T), logit r_lặp, logit r_sai, học trên các lời giải đã xong; giữ khi q̂ ≥ ḡ − R/V |
| Kế hoạch: chọn V, R | `agent.py`, `calibrate` | Lưới V 4.000–64.000, R 2.000–32.000; giữ cặp có tỉ lệ gọi 25% ± 2 điểm và độ chính xác không kém Hạn token cùng lượt gọi, lấy cặp ít token nhất. Lần chạy thật 2 có luật dự phòng ghi trong `docs/agent_live2_prereg.md` |
| Kết hợp(X): chuyển ngay 10% câu r_lặp cao nhất, rồi Hạn token(X) | `fresh.md` dòng 22–41 | |
| Chọn câu kiểm theo độ bất định = gần 0,5 nhất | `score_test_02_11.py` dòng 114 | Hành động thật chuyển k% câu rủi ro nhất, khác với phép thử NLL |
| ĝ theo 10 nhóm của p̂ | `scripts/agent_vs_rules_21_11.py`, `binfit` | Ước lượng trên nửa học của mỗi lần chia đôi; ĝ cần nhãn một lần, đổi chi phí thì không cần nhãn mới |
| Clopper–Pearson 95%, ít nhất 30 câu giữ | `score_test_02_11.py` dòng 151; `final_bench_v1_0.py` dòng 124 | Các biến thể kiểm toán ít nhãn ở 07/11 dùng tối thiểu 10 câu (`explore_07_11.py`) |
| Cận trên PPI với hệ số 1,645 | `explore_07_11.py` dòng 27–34 | Khớp công thức PPI ở Mục 3.5.3 |
| Chia VMMU 40/24/36 theo đề | `src/thesis/bench.py`, `assign` | Chấm: 417 câu thuộc 114 đề (audit mục C) |
| 500 câu EXAMS-V của phần Chấm | `docs/benchmark_02_11.md` dòng 18 | Lấy mọi câu `image_text` (175) rồi câu `text` đều theo môn: Hóa 180, Lý 169, Khoa học 104, Sinh 47 |
| Biến thể leo thang | `scripts/ladder_22_11.py` | Niềm tin: hồi quy logistic trên logit p̂ và các biến bất đồng d2, d3; quy hoạch động; tối đa hai lần giải lại; học chéo 5 phần |
| Năm mô hình: lớp 27/40 của GLM, 23/34 của Ministral | `docs/plan_khac_ho_14_11.md` dòng 23; `layers_mm_15_11.md` | Lớp ≈ 2/3 độ sâu, chọn trước |
| Self-consistency: tỉ lệ lời giải thêm khác đáp án được chấm | `scripts/score_sc_19_11.py`, `O.sc_risk` | |

## 3. Con số theo chương

### Chương 1 và tóm tắt
| Con số | Nguồn |
|---|---|
| 75,8% VMMU, 55,6% MMMU-Pro; Gemini 95,0% và 84,0% | `benchmark_test_02_11.md`, bảng hành động thật |
| AUROC 0,697 trên 1.330 câu MMMU-Pro | `final_eval.md` dòng 66 |
| 697 câu dự trữ = 1.197 − 500 | `docs/plan_07_11.md` dòng 7 |
| 0,808 và 0,832 trên 1.612 câu | `final_bench_v1_0.md` Bảng 1 |
| 13 trên 15 kiểm định | `mm_14_11.md` bảng giả thuyết |
| +0,134 và +0,074; 1,26 lần | `sc_19_11.md`; `cost_time_12_11.md` |
| 26–39% so với 74–75% | `final_bench_v1_0.md` Bảng 2, dòng "đi 75% quãng" |
| 46% và 25% token khi chạy thật | `agent_live.md` dòng 9; `agent_live2.md` dòng 9–10 |
| 113 câu nghi sai, 103 câu đáp án chuẩn sai | `label_audit_v1_0.json`, `examsv`: 103 sai, 8 chưa chắc, 2 đúng |
| 0,018 đến 0,044; −0,004 đến +0,002 | `agent_vs_rules_21_11.md` |

### Chương 4, chẩn đoán lỗi ban đầu
| Con số | Nguồn |
|---|---|
| 32/210 câu đổi kết quả, cả hai lần nhiệt độ 0 | audit mục B; `results/w3_qwen3vl_baseline_thinking/run_config.yaml`, `results/thesis/runs/E1/thinking/C0/run_config.yaml` |
| 63,3%; 48,6%; 71,0%; p = 0,001 và 0,023; chữ người gõ +2,9 điểm, p = 0,48 | audit mục B |
| 100 câu: 12 không phải lỗi mô hình, 20 chưa đủ căn cứ, 8 đáp án chưa kiểm chứng hoặc đáng ngờ, 2 bị người duyệt đánh dấu mơ hồ; 58 câu: kiến thức 24, hình 19, chữ 1 | audit mục B; `annotation_final_v2.csv`; `scripts/finalize_annotations.py` dòng 5 và 36 |
| Chạy lại sửa 15,4%; tự đọc chữ 30,8%, p = 0,041, p Holm 0,21 | `interventions_i134.md`; Holm trên năm cách sửa tính ở audit mục B |
| 11/30 so với 29/90 | `interventions_i134.md`, H2 |
| 544 câu: 39,2% so với 41,4% | `results/thesis/tables/viega/summary.md`, mục X |
| 24.000 token: 29,1% → 30,9%, +8/−7 trên 55 câu | `docs/progress_report_W40_W41.md` mục 6; `docs/viega_policy_v0_FROZEN.md` dòng 5 |
| 66,2%; 648 lời giải 25,4%; 38,1% so với 75,8%; 401/860 = 46,6%; 62,6% token | audit mục A |
| 169 câu cùng sai, ít nhất 94 câu đáng ngờ, 3,7%; ước lượng 3,9% | `results/thesis/tables/benchmark_audit/estimates_after_claude_audit.json`. Lần kiểm này không mù với đáp án mô hình, nên chỉ dùng làm mô tả |

### Chương 4, tín hiệu và lần chấm chính thức
| Con số | Nguồn |
|---|---|
| Mọi AUROC, AURC trên 917 câu; giả thuyết 1 và 2; bảo đảm | `benchmark_test_02_11.md` |
| Bỏ một công cụ đổi NLL tối đa 0,005 | `agent_val_02_11.md`, dòng "Bỏ Dò-sau" +0,0045 |
| Lớp: 902 lời giải, 658 + 244; lớp 22 là 0,810 và 0,790; lớp 14 là 0,799; mất trung bình 0,0087 | `layers_02_11.md` |
| Vị trí đọc 0,729/0,659; 0,727/0,668; 0,804/0,770 | `layers_02_11.md`, bảng vị trí |
| Tiếng Anh 57,0% so với 55,0%, p = 0,40, 400 câu | `probe_night.md` dòng 76 |
| 50 và 13 giây mỗi câu | `cost_time_12_11.md` |
| Lái xe 118 câu, 0,661; không có ở Học và Chọn | audit mục C |
| Nguồn tại chỗ: Granite +0,001; 2B, 4B; VisualPRM | `docs/benchmark_02_11_lock.md`; `prm_val_07_11.md` |
| Gemma +0,071 trên 139 câu; không đổi trên 200 câu Chấm | `view_val_02_11.md` dòng 61; `gemma_test_02_11.md` |
| Gemini khác Qwen 0,891 trên Chọn | `benchmark_val_02_11.md` dòng 42 |
| VisualPRM −0,001 [−0,008; +0,007] | `prm_val_07_11.md` dòng 13 |
| Kiểm phép tính trong lời giải: AUROC 0,467 trên MMMU-Pro và 0,510 trên VMMU, Học + Chọn; thêm vào tác tử +0,000 | `scripts/explore_verifiers_02_11.py`, đầu ra lưu ở `results/thesis/tables/viega/verifiers_02_11.txt`, dòng "arithmetic: any wrong" |

### Chương 4, hành động
| Con số | Nguồn |
|---|---|
| 1.024 token: 0,716 so với 0,685, p Holm 0,21 | `early_stop.md` dòng 9 |
| Sáu bối cảnh 0,836 đến 0,921 | `runaway.md` R1–R3; `sampling.md` Q1; `fresh.md` F2, F3 |
| Kết hợp(6.000) 57,9% so với 68,6%, cùng 25,3% lượt gọi; 66,5% và 66,6% | `fresh.md` dòng 9–10 |
| Trạng thái 4-bit | `quant.md` dòng 9 |
| Lần 1: 1.452 so với 2.674, 75,2%; lần 2: 1.948 so với 2.608, −2,6 [−4,5; −0,3] | `agent_live.md`; `agent_live2.md` |
| Phân rã −2,1 và −0,6 điểm; phát lại 0,693 so với 0,694; 71 so với 226 giây | `agent_live2_gap.md`; `agent_live2.md` dòng 9 và 44 |

### Chương 4, tập dự trữ và đáp án chuẩn
| Con số | Nguồn |
|---|---|
| Bảng 4.x và ba giả thuyết | `reserve_07_11.md` |
| Trường hợp xấu nhất +0,26, +0,31, +0,14 | `explore_reserve_08_11.md` mục 3 |
| 7 câu dự trữ, 1%, có câu cùng đề bài | `label_audit_v1_0.json`, `cau_trung_noi_dung`: cosin trạng thái ≥ 0,93 rồi xem bằng mắt |
| Gemini 85,9% so với Qwen 79,1%; 84,3% so với 81,1%; NLL +0,034 | `reserve_07_11.md` |
| Bảo đảm 5,9% và 14,9%; 13,1% khi bỏ EXAMS-V cũ | `reserve_07_11.md`; `explore_reserve_08_11.md` mục 4 |
| Câu nghi sai 8,9%, 10,8%, 32%, 46% | `explore_reserve_08_11.md` mục 1; 32% = 46/145 câu ở phần Chấm, `explore_clean_08_11.md` mục B |
| Quy tắc thay thế trên phần Chấm: entropy 0,598 → 0,790; +0,143 → −0,013; bảo đảm 16,4% → 3,8%; giả thuyết 1 −0,0075 | `explore_clean_08_11.md` mục B |
| Kiểm mù VMMU 30 câu: 15 sai, 5 đúng, 1 hỏng, 9 chưa chắc | `label_audit_v1_0.json`, `vmmu` |
| Hai lần tải khớp ở 1.197 câu | audit mục D |
| Dự trữ: 20,9% → 9,9% theo quy tắc thay thế trên 685 câu; 12,2% theo nhãn 1.0 | audit mục D; `explore_labels_08_11.md` |
| Giả thuyết 3: −0,041 và +0,000; giả thuyết 1, 2: +0,047, +0,078, −0,002, +0,023 | `explore_labels_08_11.md` |
| 0,832 so với 0,553; 0,851 | `explore_labels_08_11.md` |
| Gemini đồng ý mà Qwen sai: 11,1%, 3,9%, 9,8%; 34% so với 8%; −0,012 | `explore_reserve_08_11.md` mục 2 |

### Chương 4, bộ chuẩn 1.0, quy tắc, nhiều mô hình
| Con số | Nguồn |
|---|---|
| Mọi số của Hình bộ chuẩn, chuyển ngôn ngữ, gửi Gemini, bảo đảm | `final_bench_v1_0.md` Bảng 1–5 và phụ lục |
| 73%, 68%, 64%, 30% câu sai trong 30% rủi ro nhất | audit mục C |
| MMMU-Pro kiểm mù: 7 sửa, 5 bỏ; sau khi sửa 18,4% và 32,1% | audit mục D, ngưỡng tái tạo đúng Bảng 4 |
| Phát lại quy tắc: 75,3/63,5/63,0; 60,1/49,9/36,8; 83,7 so với 80,6 | `agent.md` |
| Bảng leo thang; giả thuyết −0,0029, cận −0,0056; p = 0,041 | `ladder_22_11.md` |
| Nhóm hành động: 21/22%, 60/80%, 100/60%; AUROC 0,817, 0,849, 0,953, 0,779; 0,812 | `diag_action_10_11.md` |
| Năm mô hình: bảng giả thuyết; 870 câu; độ chính xác 78,7/68,7/61,6/67,1/50,5 | `mm_14_11.md`; `extra_mm_14_11.md` |
| Loại 3/21/1/23 câu; 277 câu GLM; Gemma trung vị 3.079 token | `docs/plan_khac_ho_14_11_lech.md` |
| Instruct trung vị 4 token | tính lại: trung vị `completion_tokens` của `results/thesis/runs/E21/instruct/SC1` |
| Lớp tốt nhất +0,007 GLM, +0,000 Ministral | `layers_mm_15_11.md` |
| GLM đọc chặt 67,4% → 45,3%, +0,082 | `mm_14_11_strict.md` |
| ECE 0,041–0,049; Ministral 2% giữ, sai 11,8% | `extra_mm_14_11.md` |
| Self-consistency: mọi số; 123 giây | `sc_19_11.md` |
| 27/95 câu giải lại thì đúng; 56% so với 66% | audit mục C |
| Bỏ k = 5 trên 200 câu, khoảng 35 câu sai | `docs/plan_sc_19_11_lech.md` mục 4 |

## 4. Ba phiên bản nhãn, cần nói đúng tên

1. Đáp án gốc: dùng cho hai lần chấm chính thức.
2. Quy tắc thay thế, khám phá ngày 08/11: câu Qwen và Gemini cùng một đáp án, đúng dạng, khác đáp án chuẩn thì tính là Qwen đúng; câu Qwen viết sai dạng bị bỏ. Quy tắc này dựa vào Gemini.
3. Nhãn sau kiểm mù, bản 1.0: chỉ sửa câu mà người giải mù, là trợ lý AI, kết luận đáp án chuẩn sai với độ tự tin cao hoặc vừa. Dùng cho bộ chuẩn 1.0, năm mô hình, self-consistency và leo thang.

## 5. Câu hỏi dễ bị vặn

- **Entropy của bạn có phải DeepConf không?** Không nguyên bản. Đó là hồi quy logistic trên các thống kê entropy và log-xác suất, trong đó có phần token kém tự tin nhất theo ý DeepConf. Đối chứng này được học trên cùng dữ liệu với bộ dò, nên phép so công bằng hơn so với một công thức cố định.
- **Entropy có thật không tốn thêm?** Về nguyên tắc là không, vì xác suất token có ngay lúc sinh. Trong thực nghiệm, xác suất được tính lại trong lượt đọc lại fp16 để mọi công cụ dùng cùng một bản mô hình.
- **Kế hoạch có dùng bộ gộp năm công cụ không?** Không. Khi chạy thật, Kế hoạch dùng bước tự kiểm của chính nó trên số token và hai điểm trước khi nghĩ. Bộ gộp được đánh giá riêng trên bộ chuẩn. Hình quy trình là thiết kế ghép.
- **Vì sao lớp 24 mà không phải 22?** Xem `layers_02_11.md`. Lớp 22 không có trạng thái lưu cho mọi phần dữ liệu. Lớp 24 là lớp đã lưu duy nhất nằm trong cả hai tập chung, và chọn trên nửa đề rồi đo trên nửa kia chỉ mất trung bình 0,009.
- **Ai kiểm đáp án?** Trợ lý AI giải mù, ảnh đổi tên, không thấy đáp án nào. Hạn chế này được ghi ở ch5 và phụ lục. Tác giả cần tự xem lại các câu đã sửa trước buổi bảo vệ.
- **Ô Ministral đạt dù khoảng tin cậy chạm 0?** Kiểm định là một phía, p sau Holm 0,030; khoảng trong bảng là hai phía 95%.
- **Tác tử có thật hơn quy tắc?** Ở chi phí cố định thì không. Tác tử hơn rõ khi chi phí đổi, từ 0,018 đến 0,044. Khi cấp ngân sách, tác tử ngang quy tắc có bộ dò trên MMMU-Pro và ít token hơn trên VMMU, và đó là phân tích khám phá.
