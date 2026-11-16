# Kết quả đăng ký trước, kế hoạch 01/11 (chấm một lần)

## Giả thuyết chính (Holm cho 2, bootstrap 2.000 lần theo câu, một phía)

| Giả thuyết | Ước lượng [KTC 95%] | p | p Holm | Kết luận |
|---|---|---|---|---|
| Không kém: Dò-trước + entropy 0.752 so với Dò-sau 0.756, biên 0.03 | -0.004 [-0.021; +0.013] | 0.0025 | 0.0050 | ĐẠT |
| Học chéo, học trên VMMU phát triển H: Dò-trước + entropy 0.714 hơn Dò-sau 0.738 | -0.024 [-0.045; -0.004] | 0.9885 | 0.9885 | KHÔNG ĐẠT |

## Chi tiết, chỉ mô tả ngoài hai giả thuyết trên

### MMMU-Pro giữ riêng: 1330 câu, Qwen đúng 0.558

| Tín hiệu | AUROC [KTC 95%] | Trong cùng môn | Đoán Gemini sai | Hiệu với Dò-sau [KTC 95%] |
|---|---|---|---|---|
| Dò-trước | 0.703 [0.675; 0.729] | 0.662 | 0.680 | -0.053 [-0.081; -0.027] |
| Dò-sau | 0.756 [0.730; 0.781] | 0.727 | 0.664 | +0.000 [+0.000; +0.000] |
| Dò-trước + entropy cả lời giải | 0.752 [0.726; 0.777] | 0.724 | 0.657 | -0.004 [-0.021; +0.013] |
| Chỉ entropy và số token | 0.725 [0.698; 0.753] | 0.705 | 0.605 | -0.031 [-0.051; -0.011] |
| Chỉ số token | 0.636 [0.606; 0.667] | 0.688 | 0.547 | -0.119 [-0.145; -0.092] |
| Dò-trước + số token ở 1.024 | 0.700 [0.672; 0.727] | 0.676 | 0.654 | -0.055 [-0.081; -0.032] |
| Dò-trước + entropy ở 1.024 | 0.729 [0.702; 0.755] | 0.697 | 0.660 | -0.027 [-0.049; -0.006] |

Chuyển 25% sang Gemini (câu trả lời đã lưu, không gọi mới), độ chính xác / tỉ lệ token so với nghĩ hết:

| Tín hiệu | Kết quả |
|---|---|
| Dò-trước, trước khi nghĩ | 0.647 / 71.5% |
| Dò-trước + entropy, ở 1.024 | 0.647 / 68.8% |
| Dò-sau, sau khi nghĩ | 0.662 / 100.0% |
| Dò-trước + entropy, sau khi nghĩ | 0.660 / 100.0% |

Chuyển ở 1.024 − chuyển trước khi nghĩ: -0.002 [-0.014; +0.011].

Chạy lại một lần (930 câu, chỉ mô tả): bất đồng 0.690; Dò-sau 0.755; Dò-sau + bất đồng 0.798; hiệu +0.043 [+0.027; +0.060].
Chạy lại 30% rủi ro cao, chỉ chuyển câu bất đồng: 0.635, gọi 15.9%, thêm 42.2% token; chuyển thẳng cùng số lượt gọi: 0.613.

### VMMU Kiểm tra: 200 câu, Qwen đúng 0.680

| Tín hiệu | AUROC [KTC 95%] | Trong cùng môn | Đoán Gemini sai | Hiệu với Dò-sau [KTC 95%] |
|---|---|---|---|---|
| Dò-trước | 0.742 [0.664; 0.816] | 0.696 | 0.681 | -0.082 [-0.148; -0.019] |
| Dò-sau | 0.824 [0.757; 0.884] | 0.796 | 0.616 | +0.000 [+0.000; +0.000] |
| Dò-trước + entropy cả lời giải | 0.787 [0.713; 0.856] | 0.782 | 0.747 | -0.037 [-0.086; +0.015] |
| Chỉ entropy và số token | 0.744 [0.665; 0.816] | 0.761 | 0.738 | -0.080 [-0.142; -0.022] |
| Chỉ số token | 0.771 [0.689; 0.843] | 0.821 | 0.756 | -0.053 [-0.125; +0.014] |
| Dò-trước + số token ở 1.024 | 0.765 [0.690; 0.835] | 0.735 | 0.720 | -0.059 [-0.118; +0.001] |
| Dò-trước + entropy ở 1.024 | 0.750 [0.674; 0.821] | 0.729 | 0.728 | -0.074 [-0.129; -0.013] |

Chuyển 25% sang Gemini (câu trả lời đã lưu, không gọi mới), độ chính xác / tỉ lệ token so với nghĩ hết:

| Tín hiệu | Kết quả |
|---|---|
| Dò-trước, trước khi nghĩ | 0.800 / 56.3% |
| Dò-trước + entropy, ở 1.024 | 0.780 / 59.3% |
| Dò-sau, sau khi nghĩ | 0.830 / 100.0% |
| Dò-trước + entropy, sau khi nghĩ | 0.820 / 100.0% |

Chuyển ở 1.024 − chuyển trước khi nghĩ: -0.017 [-0.045; +0.015].

Chạy lại một lần (196 câu, chỉ mô tả): bất đồng 0.655; Dò-sau 0.820; Dò-sau + bất đồng 0.813; hiệu -0.007 [-0.021; +0.007].
Chạy lại 30% rủi ro cao, chỉ chuyển câu bất đồng: 0.786, gọi 15.8%, thêm 51.8% token; chuyển thẳng cùng số lượt gọi: 0.776.

