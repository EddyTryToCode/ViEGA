# Ý tưởng có cơ chế, thử trên dữ liệu đã lưu (thăm dò 01/11/2026, không phải kết quả giữ riêng)

## 1. Trọng tài khi hai mô hình khác đáp án

| Bộ đề | Câu | Qwen đúng | Gemini đúng | Khác nhau | Trong câu khác: Qwen đúng / Gemini đúng | Trọng tài chọn Qwen | Độ chính xác trọng tài | Hiệu với Gemini [KTC 95%] | Trần biết trước |
|---|---|---|---|---|---|---|---|---|---|
| MMMU-Pro | 1714 | 0.562 | 0.828 | 0.425 | 0.102 / 0.727 | 0.000 | 0.828 | +0.000 [+0.000; +0.000] | 0.865 |
| VMMU | 1128 | 0.723 | 0.931 | 0.268 | 0.076 / 0.854 | 0.000 | 0.931 | +0.000 [+0.000; +0.000] | 0.951 |

Đối chứng, xáo nhãn phần học 5 lần: hiệu trung bình +0.000.

## 2. Khi hai mô hình cùng đáp án, tín hiệu nội bộ có tìm được câu cả hai cùng sai không?

| Tín hiệu | MMMU-Pro | VMMU |
|---|---|---|
| Tỉ lệ sai trong các câu cùng đáp án | 0.096 (985 câu) | 0.041 (826 câu) |
| Dò-trước | 0.676 | 0.687 |
| Dò-sau, trung bình 8 lớp | 0.677 | 0.689 |
| Entropy và số token | 0.630 | 0.670 |
| Số token Gemini | 0.366 | 0.655 |
| Tất cả (học lại) | 0.694 | 0.661 |

## 3. Khi Qwen sai, nó có biết đáp án đúng không?

Chỉ xét câu sai. Xếp hạng các chữ cái khác đáp án đã chọn; đối chiếu với mức tần suất chữ cái.

| Nguồn | MMMU-Pro: trúng / mức tần suất | VMMU: trúng / mức tần suất |
|---|---|---|
| Lựa chọn thứ hai của chính mô hình sau khi nghĩ | 0.246 / 0.099 (719 câu) | 0.332 / 0.377 (244 câu) |
| Trạng thái sau khi nghĩ, lớp 28 | 0.189 / 0.099 (719 câu) | 0.422 / 0.377 (244 câu) |
| Trạng thái sau khi nghĩ, lớp 16 | 0.154 / 0.099 (719 câu) | 0.307 / 0.377 (244 câu) |
| Trạng thái trước khi nghĩ, lớp 28 (đối chứng) | 0.152 / 0.099 (719 câu) | 0.311 / 0.377 (244 câu) |

## 4. Trạng thái trước khi nghĩ của Qwen 4B, đoán lỗi của Qwen 8B (800 câu MMMU-Pro, không cần 4B nghĩ)

| Tín hiệu | AUROC |
|---|---|
| 4B, lớp 24 | 0.728 |
| 4B, lớp 32 | 0.727 |
| 8B Dò-trước → thêm 4B | 0.727 → 0.735, +0.008 [-0.003; +0.019] |
| 8B nội bộ → thêm 4B | 0.799 → 0.799, -0.001 [-0.006; +0.005] |

## 5. Không đọc lại: Dò-trước + entropy + chữ của lời giải

| So sánh | MMMU-Pro | VMMU | Câu mới VMMU |
|---|---|---|---|
| Dò-trước + entropy | 0.769 | 0.780 | 0.763 |
| Dò-trước + entropy + chữ | 0.782 | 0.797 | 0.784 |
| Dò-sau, lớp 20 | 0.786 | 0.807 | 0.790 |
| Tất cả | 0.795 | 0.811 | 0.797 |
| Dò-trước + entropy + chữ − Dò-sau | -0.004 [-0.019; +0.011] | -0.010 [-0.026; +0.004] | -0.006 [-0.027; +0.015] |
