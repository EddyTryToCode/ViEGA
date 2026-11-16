# Kiểm tra trước khi khóa kế hoạch 01/11 (thăm dò, chỉ dữ liệu phát triển)

## Đo trực tiếp so với đọc lại: entropy từng token

300 câu. Đoạn đầu trùng từng token giữa llama.cpp greedy và HF greedy: trung vị 15, phân vị 25 5, tỉ lệ trùng hết 256: 0.00.
Trên đoạn trùng (117 câu, ≥ 20 token), tương quan Pearson từng token, trung vị 0.996, phân vị 10 0.979.
Giữa các câu, 256 token đầu: Spearman entropy TB 0.700, entropy 10% cao 0.655.
AUROC đọc lại, 10% cao: M 0,660, H 0,561.
AUROC trực tiếp, 10% cao: M 0,662, H 0,579.

## Từng đặc trưng và các biến thể cuối (cả lời giải)

Mốc đã biết trên 1.330 câu giữ riêng (bảng đăng ký trước 09/10): Dò-trước 0,703; Dò-sau 0,756; độ dài 0,637; DeepConf nhóm thấp nhất 0,701; 10% thấp nhất 0,681; entropy TB 0,522; NLL TB 0,507.

| Đặc trưng một mình | M | H |
|---|---|---|
| xong | 0,500 | 0,500 |
| log số token | 0,680 | 0,737 |
| entropy TB | 0,511 | 0,437 |
| entropy 10% cao | 0,535 | 0,460 |
| NLL TB | 0,489 | 0,413 |
| entropy từ chuyển ý | 0,431 | 0,409 |
| tỉ lệ từ chuyển ý | 0,675 | 0,649 |
| tỉ lệ entropy > 1 | 0,536 | 0,455 |
| entropy cuối − đầu | 0,387 | 0,278 |
| đỉnh nửa đầu − nửa sau | 0,654 | 0,730 |
| NLL 10% cao | 0,470 | 0,394 |
| DeepConf conf_lowest | 0,713 | 0,733 |
| DeepConf conf_bottom10 | 0,698 | 0,704 |
| DeepConf conf_tail | 0,512 | 0,455 |

| Tín hiệu | Chi phí | M | H | Trong môn M / H | Đoán Gemini M / H | Hiệu với mốc so M [KTC] | Hiệu với mốc so H [KTC] |
|---|---|---|---|---|---|---|---|
| Dò-sau | cả lời giải + đọc lại | 0,767 | 0,788 | 0,759 / 0,785 | 0,618 / 0,586 | — | — |
| Dò-trước + F đủ 11 số | cả lời giải | 0,768 | 0,778 | 0,764 / 0,767 | 0,656 / 0,660 | +0.001 [-0.031; +0.034] | -0.010 [-0.048; +0.029] |
| Dò-trước + độ dài theo môn + F | cả lời giải | 0,777 | 0,780 | 0,765 / 0,775 | 0,648 / 0,642 | +0.011 [-0.021; +0.045] | -0.007 [-0.043; +0.029] |
| Dò-trước + 4 số (10% cao) | cả lời giải | 0,734 | 0,756 | 0,759 / 0,739 | 0,621 / 0,673 | -0.032 [-0.071; +0.007] | -0.032 [-0.076; +0.014] |
| Dò-trước + chỉ xác suất token đã sinh (NLL, số token) | cả lời giải | 0,747 | 0,751 | 0,739 / 0,737 | 0,631 / 0,663 | -0.020 [-0.058; +0.018] | -0.036 [-0.079; +0.009] |
| Dò-trước + DeepConf nhóm thấp nhất + số token | cả lời giải | 0,755 | 0,774 | 0,770 / 0,768 | 0,636 / 0,665 | -0.012 [-0.050; +0.023] | -0.014 [-0.054; +0.028] |
| Dò-trước + độ dài lệch so với đoán từ trạng thái + F | cả lời giải | 0,771 | 0,785 | 0,767 / 0,768 | 0,644 / 0,636 | +0.004 [-0.026; +0.033] | -0.004 [-0.039; +0.031] |
| Dò-trước + F + hình dạng entropy 16 đoạn | cả lời giải | 0,756 | 0,776 | 0,755 / 0,770 | 0,658 / 0,647 | -0.009 [-0.044; +0.026] | -0.010 [-0.050; +0.033] |
| Không trạng thái ẩn: F | cả lời giải | 0,755 | 0,766 | 0,772 / 0,767 | 0,619 / 0,592 | -0.012 [-0.050; +0.025] | -0.022 [-0.070; +0.026] |
| Không trạng thái ẩn: chỉ xác suất token đã sinh | cả lời giải | 0,717 | 0,727 | 0,769 / 0,739 | 0,568 / 0,582 | -0.051 [-0.094; -0.009] | -0.060 [-0.113; -0.004] |
| Dò-trước + F, cây tăng cường | cả lời giải | 0,772 | 0,756 | 0,803 / 0,744 | 0,680 / 0,638 | +0.010 [-0.028; +0.049] | -0.030 [-0.076; +0.018] |

Thành phần tập học, chấm trên M và H (Dò-trước + F):

- M + H + X: M 0,769, H 0,779.
- M + H: M 0,773, H 0,770.

## Độ rộng của hiệu AUROC ghép cặp theo cỡ mẫu

Giả sử đúng là Δ thật, xác suất khoảng tin cậy 95% nằm trên −δ, tính xấp xỉ chuẩn từ độ lệch chuẩn bootstrap trên dữ liệu phát triển.

| So sánh | Nguồn ước | n | SE hiệu | Qua δ = 0,02, Δ = 0 | δ = 0,03, Δ = 0 | δ = 0,03, Δ = −0,01 | n cần cho 80%, δ = 0,03, Δ = 0 |
|---|---|---|---|---|---|---|---|
| Dò-trước + F − Dò-sau | M | 400 | 0.0175 | 0.21 | 0.40 | 0.21 | 1062 |
| Dò-trước + F − Dò-sau | M | 1330 | 0.0096 | 0.55 | 0.88 | 0.55 | 1062 |
| Dò-trước + F − Dò-sau | H | 200 | 0.0203 | 0.16 | 0.32 | 0.16 | 717 |
| Dò-trước + F − Dò-sau | H | 400 | 0.0143 | 0.29 | 0.55 | 0.29 | 717 |
| Dò-trước + F − Dò-sau | H | 930 | 0.0094 | 0.57 | 0.89 | 0.57 | 717 |
| Không trạng thái ẩn − Dò-sau | M | 400 | 0.0183 | 0.19 | 0.37 | 0.19 | 1168 |
| Không trạng thái ẩn − Dò-sau | M | 1330 | 0.0100 | 0.51 | 0.85 | 0.51 | 1168 |
| Không trạng thái ẩn − Dò-sau | H | 200 | 0.0245 | 0.13 | 0.23 | 0.13 | 1045 |
| Không trạng thái ẩn − Dò-sau | H | 400 | 0.0173 | 0.21 | 0.41 | 0.21 | 1045 |
| Không trạng thái ẩn − Dò-sau | H | 930 | 0.0114 | 0.42 | 0.75 | 0.42 | 1045 |
| Cửa sổ 1.024 − mốc cùng chi phí | M | 400 | 0.0142 | 0.29 | 0.56 | 0.29 | 707 |
| Cửa sổ 1.024 − mốc cùng chi phí | M | 1330 | 0.0078 | 0.73 | 0.97 | 0.73 | 707 |
| Cửa sổ 1.024 − mốc cùng chi phí | H | 200 | 0.0198 | 0.17 | 0.33 | 0.17 | 683 |
| Cửa sổ 1.024 − mốc cùng chi phí | H | 400 | 0.0140 | 0.30 | 0.57 | 0.30 | 683 |
| Cửa sổ 1.024 − mốc cùng chi phí | H | 930 | 0.0092 | 0.59 | 0.90 | 0.59 | 683 |
| Entropy 1.024 − mốc cùng chi phí | M | 400 | 0.0121 | 0.38 | 0.70 | 0.38 | 512 |
| Entropy 1.024 − mốc cùng chi phí | M | 1330 | 0.0066 | 0.85 | 0.99 | 0.85 | 512 |
| Entropy 1.024 − mốc cùng chi phí | H | 200 | 0.0139 | 0.30 | 0.58 | 0.30 | 336 |
| Entropy 1.024 − mốc cùng chi phí | H | 400 | 0.0098 | 0.53 | 0.86 | 0.53 | 336 |
| Entropy 1.024 − mốc cùng chi phí | H | 930 | 0.0064 | 0.87 | 1.00 | 0.87 | 336 |

## Cấp quyết định: chuyển sang Gemini

Độ chính xác khi chuyển k% rủi ro cao nhất; token là số token suy nghĩ trung bình của Qwen. Chuyển trước khi nghĩ tốn 0, ở 1.024 tốn tối đa 1.024, sau khi nghĩ tốn cả lời giải.

**MMMU-Pro**, 400 câu; chỉ Qwen 0.555, chỉ Gemini 0.848, token cả lời giải 5038.

| Tín hiệu | k = 20% | 30% | 40% |
|---|---|---|---|
| Dò-trước | 0.642 / 3829 | 0.670 / 3090 | 0.703 / 2497 |
| Mốc 1.024 | 0.637 / 3641 | 0.675 / 2925 | 0.710 / 2461 |
| Entropy 1.024 | 0.635 / 3726 | 0.685 / 3051 | 0.725 / 2605 |
| Cửa sổ 1.024 | 0.637 / 3704 | 0.693 / 3051 | 0.725 / 2394 |
| Entropy + cửa sổ 1.024 | 0.642 / 3687 | 0.690 / 3118 | 0.728 / 2590 |
| Dò-sau | 0.657 / 5038 | 0.715 / 5038 | 0.752 / 5038 |
| Dò-trước + F | 0.652 / 5038 | 0.698 / 5038 | 0.740 / 5038 |
| Không trạng thái ẩn | 0.657 / 5038 | 0.698 / 5038 | 0.745 / 5038 |

- k = 20%: Dò-trước + F − Dò-sau -0.005 [-0.032; +0.022]; cửa sổ − entropy ở 1.024 +0.004 [-0.017; +0.025].
- k = 30%: Dò-trước + F − Dò-sau -0.015 [-0.042; +0.010]; cửa sổ − entropy ở 1.024 +0.005 [-0.017; +0.027].

**VMMU H**, 210 câu; chỉ Qwen 0.633, chỉ Gemini 0.938, token cả lời giải 4834.

| Tín hiệu | k = 20% | 30% | 40% |
|---|---|---|---|
| Dò-trước | 0.714 / 3187 | 0.757 / 2487 | 0.800 / 1877 |
| Mốc 1.024 | 0.719 / 3274 | 0.762 / 2542 | 0.810 / 1916 |
| Entropy 1.024 | 0.724 / 3286 | 0.776 / 2541 | 0.819 / 1850 |
| Cửa sổ 1.024 | 0.743 / 3180 | 0.790 / 2570 | 0.819 / 2015 |
| Entropy + cửa sổ 1.024 | 0.738 / 3204 | 0.781 / 2534 | 0.819 / 1954 |
| Dò-sau | 0.752 / 4834 | 0.805 / 4834 | 0.848 / 4834 |
| Dò-trước + F | 0.743 / 4834 | 0.795 / 4834 | 0.838 / 4834 |
| Không trạng thái ẩn | 0.757 / 4834 | 0.805 / 4834 | 0.838 / 4834 |

- k = 20%: Dò-trước + F − Dò-sau -0.006 [-0.038; +0.029]; cửa sổ − entropy ở 1.024 +0.023 [-0.005; +0.052].
- k = 30%: Dò-trước + F − Dò-sau -0.007 [-0.043; +0.024]; cửa sổ − entropy ở 1.024 +0.011 [-0.024; +0.043].

Độ dốc giữa các tín hiệu: thêm 0,01 AUROC tương ứng +0.0053 (M) và +0.0056 (H) độ chính xác ở k = 30%, cùng cách tính token.

Tầng: tổng 25% lượt gọi chia cho trước khi nghĩ, ở 1.024, sau khi nghĩ. Mỗi tầng chuyển câu rủi ro cao nhất trong các câu còn lại.

| Chia ở 3 mốc | M | H |
|---|---|---|
| 25% + 0% + 0%, entropy ở 1.024 | 0.655 / 3504 | 0.733 / 2971 |
| 0% + 25% + 0%, entropy ở 1.024 | 0.670 / 3386 | 0.748 / 2913 |
| 0% + 0% + 25%, entropy ở 1.024 | 0.680 / 5038 | 0.762 / 4834 |
| 10% + 10% + 5%, entropy ở 1.024 | 0.660 / 3793 | 0.748 / 3284 |
| 5% + 15% + 5%, entropy ở 1.024 | 0.660 / 3752 | 0.752 / 3346 |
| 10% + 15% + 0%, entropy ở 1.024 | 0.665 / 3373 | 0.733 / 2923 |
| 0% + 15% + 10%, entropy ở 1.024 | 0.670 / 4107 | 0.757 / 3643 |

