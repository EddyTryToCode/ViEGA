# Mô hình nhẹ có học trên trạng thái Qwen (thăm dò 01/11/2026, không phải kết quả giữ riêng)

Câu: MMMU-Pro 1730, VMMU tự nhiên 1130; học thêm Cạn ngân sách và lần chạy thứ hai. 5 phần theo đề hoặc câu.

## So cùng phần, cùng dữ liệu học

| Tín hiệu | MMMU-Pro | Hiệu với Dò-sau [KTC 95%] | VMMU | Hiệu với Dò-sau [KTC 95%] | Chuyển 25%: MMMU-Pro / VMMU |
|---|---|---|---|---|---|
| Dò-sau, tuyến tính (mốc) | 0.773 | +0.000 [+0.000; +0.000] | 0.808 | +0.000 [+0.000; +0.000] | 0.664 / 0.844 |
| Dò-sau, không có lần chạy thứ hai khi học | 0.771 | -0.002 [-0.007; +0.003] | 0.803 | -0.005 [-0.011; +0.001] | 0.662 / 0.843 |
| Dò-trước, tuyến tính | 0.725 | -0.047 [-0.069; -0.027] | 0.738 | -0.070 [-0.098; -0.045] | 0.644 / 0.816 |
| Dò-trước + entropy | 0.773 | +0.001 [-0.014; +0.016] | 0.780 | -0.028 [-0.045; -0.008] | 0.662 / 0.834 |
| Dò-sau + entropy | 0.777 | +0.004 [-0.001; +0.009] | 0.804 | -0.004 [-0.009; +0.004] | 0.666 / 0.846 |
| Dò-trước + Dò-sau + entropy | 0.784 | +0.011 [+0.004; +0.019] | 0.805 | -0.003 [-0.010; +0.007] | 0.666 / 0.846 |
| Chỉ entropy và số token | 0.740 | -0.033 [-0.052; -0.013] | 0.748 | -0.060 [-0.083; -0.026] | 0.667 / 0.832 |
| Chỉ số token | 0.646 | -0.127 [-0.152; -0.102] | 0.704 | -0.104 [-0.143; -0.046] | 0.673 / 0.827 |
| Ghép 8 lớp cuối, giảm 256 chiều | 0.773 | +0.001 [-0.011; +0.012] | 0.801 | -0.007 [-0.023; +0.008] | 0.666 / 0.846 |
| Mô hình nhẹ: một trạng thái | 0.771 | -0.002 [-0.012; +0.007] | 0.812 | +0.004 [-0.005; +0.014] | 0.665 / 0.844 |
| Mô hình nhẹ: chuỗi entropy theo token | 0.753 | -0.020 [-0.037; -0.003] | 0.785 | -0.023 [-0.042; -0.001] | 0.672 / 0.838 |
| Mô hình nhẹ: 40 trạng thái (5 vị trí × 8 lớp) | 0.784 | +0.011 [-0.003; +0.025] | 0.797 | -0.010 [-0.026; +0.005] | 0.673 / 0.845 |
| Mô hình nhẹ: 40 trạng thái + chuỗi | 0.780 | +0.007 [-0.006; +0.020] | 0.801 | -0.007 [-0.021; +0.006] | 0.667 / 0.850 |

## Đường học

| Số dòng học | Dò-sau MMMU-Pro / VMMU | Dò-trước MMMU-Pro / VMMU |
|---|---|---|
| 332 | 0.734 / 0.743 | 0.679 / 0.691 |
| 601 | 0.751 / 0.750 | 0.699 / 0.706 |
| 1163 | 0.759 / 0.757 | 0.712 / 0.711 |
| 2000 | 0.765 / 0.788 | 0.718 / 0.728 |
| 3628 | 0.773 / 0.808 | 0.725 / 0.738 |

Xáo nhãn phần học, Dò-sau, 10 lần: MMMU-Pro 0.513, VMMU 0.492.
Xáo nhãn, mô hình nhẹ đầy đủ, 1 lần: MMMU-Pro 0.484, VMMU 0.477.

## Cùng một câu, hai lời giải, một đúng một sai

171 cặp trong 1126 câu có hai lời giải; lời giải sai do lần tham lam ở 94 cặp. Xác suất điểm của lời giải sai cao hơn; 0,5 là không đọc được gì về lời giải cụ thể.

| Tín hiệu | P(điểm lời giải sai cao hơn) [KTC 95%] |
|---|---|
| Dò-sau, tuyến tính (mốc) | 0.632 [0.556; 0.702] |
| Dò-sau, không có lần chạy thứ hai khi học | 0.620 [0.544; 0.690] |
| Dò-trước, tuyến tính | 0.485 [0.409; 0.561] |
| Dò-trước + entropy | 0.614 [0.538; 0.684] |
| Dò-sau + entropy | 0.626 [0.550; 0.696] |
| Dò-trước + Dò-sau + entropy | 0.637 [0.561; 0.708] |
| Chỉ entropy và số token | 0.602 [0.526; 0.673] |
| Chỉ số token | 0.550 [0.474; 0.626] |
| Ghép 8 lớp cuối, giảm 256 chiều | 0.561 [0.485; 0.637] |
| Mô hình nhẹ: một trạng thái | 0.643 [0.567; 0.713] |
| Mô hình nhẹ: chuỗi entropy theo token | 0.579 [0.503; 0.655] |
| Mô hình nhẹ: 40 trạng thái (5 vị trí × 8 lớp) | 0.591 [0.515; 0.661] |
| Mô hình nhẹ: 40 trạng thái + chuỗi | 0.544 [0.468; 0.614] |

## Kiểm tra sau: đường học có phải do trộn bộ dữ liệu không

Tỉ lệ sai: MMMU-Pro 0.443, VMMU Phát triển 0.367, VMMU Kiểm tra 0.320, VMMU câu mới 0.242.

| Tập | Dò-sau, 1.163 dòng | Dò-sau, đủ | Hiệu [KTC 95%] | Trong cùng môn: 1.163 / đủ | Mô hình nhẹ một trạng thái | Mô hình nhẹ 40 trạng thái | Dò-trước + entropy | Dò-trước + Dò-sau + entropy |
|---|---|---|---|---|---|---|---|---|
| MMMU-Pro (1730) | 0.766 | 0.773 | +0.007 [-0.002; +0.016] | 0.731 / 0.738 | 0.771 | 0.784 | 0.773 | 0.784 |
| VMMU Phát triển (210) | 0.786 | 0.808 | +0.022 [-0.006; +0.051] | 0.764 / 0.790 | 0.812 | 0.786 | 0.793 | 0.813 |
| VMMU Kiểm tra (200) | 0.782 | 0.835 | +0.053 [+0.009; +0.106] | 0.750 / 0.798 | 0.819 | 0.819 | 0.794 | 0.823 |
| VMMU câu mới (720) | 0.752 | 0.795 | +0.043 [+0.010; +0.077] | 0.744 / 0.768 | 0.804 | 0.791 | 0.761 | 0.792 |

## Kiểm tra sau: câu gần trùng giữa các đề khác nhau

Độ tương đồng cosin lớn nhất của trạng thái trước khi nghĩ với câu thuộc đề hoặc câu khác:

| Tập | Trung vị | ≥ 0,90 | ≥ 0,95 | ≥ 0,98 | Nhãn trùng với câu gần nhất khi ≥ 0,95 |
|---|---|---|---|---|---|
| MMMU-Pro | 0.846 | 0.231 | 0.020 | 0.000 | 0.765 (34) |
| VMMU Phát triển | 0.928 | 0.667 | 0.276 | 0.024 | 0.759 (58) |
| VMMU Kiểm tra | 0.932 | 0.680 | 0.330 | 0.035 | 0.742 (66) |
| VMMU câu mới | 0.933 | 0.697 | 0.328 | 0.019 | 0.733 (236) |

Bỏ các câu có láng giềng ≥ 0,90 khỏi phần đo (phần học giữ nguyên):

| Tập | Dò-sau, 1.163 dòng | Dò-sau, đủ |
|---|---|---|
| MMMU-Pro (1331) | 0.753 | 0.758 |
| VMMU Phát triển (70) | 0.799 | 0.802 |
| VMMU Kiểm tra (64) | 0.811 | 0.814 |
| VMMU câu mới (218) | 0.744 | 0.762 |

## Câu mới VMMU, học thêm dữ liệu (cùng câu, không phải lần chấm đã đăng ký)

| Tín hiệu | AUROC | Chuyển 25% |
|---|---|---|
| Dò-trước, 1.163 dòng | 0.700 | 0.828 |
| Dò-trước, đủ | 0.718 | 0.836 |
| Dò-trước + entropy, đủ | 0.761 | 0.853 |
| Dò-sau, 1.163 dòng | 0.752 | 0.860 |
| Dò-sau, đủ | 0.795 | 0.860 |
| Mô hình nhẹ một trạng thái, đủ | 0.804 | 0.863 |

Dò-trước + entropy − Dò-sau, cả hai học đủ, trên câu mới: -0.034 [-0.062; -0.005].
