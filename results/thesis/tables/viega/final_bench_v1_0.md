# Bộ chuẩn ViEGA 1.0 (08/11/2026)

## Thành phần

| Phần | Tiếng Việt | Tiếng Anh | Dùng để |
|---|---|---|---|
| Học + Chọn | VMMU 642 | MMMU-Pro 1.230 | học bộ dò, bộ gộp, chọn cấu hình (2292 lời giải) |
| Chấm chính | VMMU 417 câu | EXAMS-V 1195 câu (500 Chấm 02/11 + 695 dự trữ) | bảng chính |
| Chấm phụ | | MMMU-Pro 500 câu | đã lộ trong thăm dò cũ, đáp án chưa kiểm |

Nhãn chính = đáp án gốc, sửa ở những câu kiểm mù kết luận đáp án chuẩn sai: VMMU Chấm 6 câu (bỏ 0 câu hỏng), EXAMS-V 103 câu, dữ liệu học 10 câu (bỏ 1). Mọi nhãn đã mở: bảng mô tả, không phải kiểm định xác nhận.

## Bảng 1. Tự đánh giá (nhãn đã kiểm; gộp hai ngôn ngữ = 1612 câu, Qwen sai 0.175)

| Phương pháp | Tiếng Việt: VMMU | Tiếng Anh: EXAMS-V | Gộp hai ngôn ngữ: AUROC [KTC 95%] | Hiệu với Dò-sau | AURC | Đúng khi giữ 70% | ECE / NLL | MMMU-Pro (phụ) |
|---|---|---|---|---|---|---|---|---|
| Số token | 0.671 | 0.685 | 0.671 [0.627; 0.724] | -0.136 [-0.170; -0.094] | 0.125 | 0.884 | -- | 0.630 |
| Entropy kiểu DeepConf | 0.757 | 0.741 | 0.749 [0.715; 0.785] | -0.059 [-0.086; -0.030] | 0.093 | 0.910 | -- | 0.708 |
| Dò-trước | 0.791 | 0.731 | 0.735 [0.699; 0.765] | -0.072 [-0.112; -0.040] | 0.085 | 0.894 | -- | 0.713 |
| Chữ của lời giải | 0.800 | 0.795 | 0.802 [0.773; 0.830] | -0.006 [-0.031; +0.017] | 0.064 | 0.918 | -- | 0.757 |
| Tự chấm (P(True)) | 0.749 | 0.789 | 0.780 [0.738; 0.820] | -0.028 [-0.054; -0.000] | 0.081 | 0.910 | -- | 0.756 |
| Dò-sau | 0.805 | 0.805 | 0.808 [0.778; 0.837] | -- | 0.060 | 0.921 | -- | 0.769 |
| Tác tử, không đọc lại | 0.831 | 0.795 | 0.808 [0.777; 0.836] | +0.000 [-0.024; +0.023] | 0.066 | 0.929 | 0.033 / 0.373 | 0.763 |
| **Tác tử 1.0** | 0.829 | 0.830 | 0.832 [0.802; 0.861] | +0.025 [+0.011; +0.039] | 0.057 | 0.933 | 0.043 / 0.361 | 0.781 |

## Bảng 1 (tham chiếu ngoài, dùng Gemini)

| Phương pháp | Tiếng Việt: VMMU | Tiếng Anh: EXAMS-V | Gộp hai ngôn ngữ: AUROC [KTC 95%] | Hiệu với Dò-sau | AURC | Đúng khi giữ 70% | ECE / NLL | MMMU-Pro (phụ) |
|---|---|---|---|---|---|---|---|---|
| Gemini khác Qwen | 0.968 | 0.957 | 0.961 [0.947; 0.973] | +0.154 [+0.121; +0.185] | 0.029 | 0.987 | -- | 0.907 |
| Tác tử + Gemini, kiểm mọi câu | 0.985 | 0.976 | 0.978 [0.967; 0.987] | +0.171 [+0.142; +0.198] | 0.021 | 0.992 | 0.042 / 0.122 | 0.931 |
Lưu ý: chỉ câu Gemini đồng ý với Qwen mới được kiểm đáp án, nên nhãn đã kiểm có lợi một phần cho tín hiệu Gemini.

## Bảng 2. Tác tử chuyển câu rủi ro nhất sang Gemini: cần bao nhiêu % lượt gọi để đạt một mức đúng

Mỗi ô: % câu phải gửi Gemini (ít là tốt). Ngẫu nhiên = trung bình 200 lần. Trần = biết trước câu nào Qwen sai mà Gemini đúng.

| Bộ | Qwen / Gemini đúng | Mức cần đạt | Tác tử 1.0 | Dò-sau | Tự chấm | Entropy | Số token | Ngẫu nhiên | Trần |
|---|---|---|---|---|---|---|---|---|---|
| VMMU | 0.772 / 0.964 | 0.868 (đi 50% quãng tới Gemini) | 25% | 24% | 29% | 24% | 33% | 49% | 10% |
| VMMU | 0.772 / 0.964 | 0.916 (đi 75% quãng tới Gemini) | 39% | 44% | 45% | 42% | 58% | 74% | 14% |
| EXAMS-V | 0.844 / 0.948 | 0.896 (đi 50% quãng tới Gemini) | 12% | 18% | 14% | 15% | 14% | 50% | 5% |
| EXAMS-V | 0.844 / 0.948 | 0.922 (đi 75% quãng tới Gemini) | 26% | 28% | 30% | 32% | 40% | 75% | 8% |
| MMMU-Pro | 0.560 / 0.841 | 0.701 (đi 50% quãng tới Gemini) | 37% | 35% | 33% | 34% | 36% | 51% | 14% |
| MMMU-Pro | 0.560 / 0.841 | 0.771 (đi 75% quãng tới Gemini) | 53% | 53% | 50% | 60% | 65% | 74% | 21% |

## Bảng 3. Độ tin cậy cuối khi kiểm 30% câu bằng Gemini: hiệu NLL so với kiểm ngẫu nhiên (âm là tốt)

| Bộ | Bộ gộp đã khóa | Hiệu chỉnh lại bằng 25 nhãn | bằng 50 nhãn | Tỉ lệ thắng ngẫu nhiên (50 nhãn) |
|---|---|---|---|---|
| VMMU | -0.0417 | -0.0288 | -0.0342 | 100% |
| EXAMS-V | -0.0566 | -0.0358 | -0.0492 | 100% |
| MMMU-Pro | -0.0130 | -0.0119 | -0.0151 | 98% |

## Bảng 4. Từ chối có bảo đảm (ngưỡng Clopper–Pearson 95% từ Học + Chọn, không chấm tay): giữ / sai thực tế

| Bộ | Mức 10% | 20% | 30% |
|---|---|---|---|
| VMMU | 0.45 / 0.037 | 0.72 / 0.127 | 0.88 / 0.179 |
| EXAMS-V | 0.67 / 0.050 | 0.89 / 0.105 | 0.98 / 0.147 |
| MMMU-Pro | 0.24 / 0.076 | 0.48 / 0.208 (vượt) | 0.71 / 0.347 (vượt) |

## Bảng 5. Chuyển ngôn ngữ: học chỉ trên một ngôn ngữ, chấm trên ngôn ngữ kia (AUROC, nhãn đã kiểm)

| Học trên | Chấm trên | Dò-sau | Tác tử 1.0 | Entropy | Tự chấm |
|---|---|---|---|---|---|
| Chỉ VMMU (tiếng Việt) | EXAMS-V | 0.810 | 0.816 | 0.715 | 0.789 |
| Chỉ MMMU-Pro (tiếng Anh) | VMMU | 0.752 | 0.814 | 0.743 | 0.749 |
| Cả hai | EXAMS-V | 0.805 | 0.830 | 0.741 | 0.789 |
| Cả hai | VMMU | 0.805 | 0.829 | 0.757 | 0.749 |
## Phụ lục. Bảng 1 với đáp án gốc của bộ đề (dữ liệu học cũng dùng đáp án gốc)

| Phương pháp | Tiếng Việt: VMMU | Tiếng Anh: EXAMS-V | Gộp hai ngôn ngữ: AUROC [KTC 95%] | Hiệu với Dò-sau | AURC | Đúng khi giữ 70% | ECE / NLL | MMMU-Pro (phụ) |
|---|---|---|---|---|---|---|---|---|
| Số token | 0.662 | 0.525 | 0.557 [0.519; 0.595] | -0.190 [-0.228; -0.156] | 0.231 | 0.793 | -- | 0.630 |
| Entropy kiểu DeepConf | 0.735 | 0.584 | 0.624 [0.587; 0.661] | -0.123 [-0.162; -0.087] | 0.208 | 0.822 | -- | 0.708 |
| Dò-trước | 0.765 | 0.681 | 0.664 [0.630; 0.694] | -0.083 [-0.120; -0.052] | 0.153 | 0.810 | -- | 0.712 |
| Chữ của lời giải | 0.776 | 0.688 | 0.711 [0.679; 0.739] | -0.036 [-0.065; -0.011] | 0.139 | 0.839 | -- | 0.757 |
| Tự chấm (P(True)) | 0.730 | 0.749 | 0.745 [0.708; 0.778] | -0.002 [-0.025; +0.021] | 0.134 | 0.849 | -- | 0.756 |
| Dò-sau | 0.784 | 0.748 | 0.747 [0.717; 0.779] | -- | 0.118 | 0.844 | -- | 0.767 |
| Tác tử, không đọc lại | 0.804 | 0.666 | 0.692 [0.657; 0.725] | -0.055 [-0.088; -0.026] | 0.157 | 0.840 | 0.050 / 0.529 | 0.762 |
| **Tác tử 1.0** | 0.804 | 0.740 | 0.747 [0.717; 0.776] | -0.001 [-0.018; +0.014] | 0.124 | 0.850 | 0.055 / 0.490 | 0.779 |

