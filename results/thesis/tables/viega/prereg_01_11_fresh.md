# Kiểm tra tiếng Việt trên câu mới (chấm một lần)

720 câu từ 282 đề; Qwen đúng 0.758; mỗi phần học bỏ trung bình 105 câu cùng đề.

**Không kém, biên 0.03:** Dò-trước + entropy 0.758, Dò-sau 0.763; hiệu -0.005 [-0.037; +0.027]; p = 0.0615: KHÔNG ĐẠT.

### Câu mới, học loại trừ cùng đề: 720 câu, Qwen đúng 0.758

| Tín hiệu | AUROC [KTC 95%] | Trong cùng môn | Đoán Gemini sai | Hiệu với Dò-sau [KTC 95%] |
|---|---|---|---|---|
| Dò-trước | 0.708 [0.659; 0.752] | 0.675 | 0.682 | -0.055 [-0.095; -0.018] |
| Dò-sau | 0.763 [0.721; 0.801] | 0.730 | 0.675 | +0.000 [+0.000; +0.000] |
| Dò-trước + entropy cả lời giải | 0.758 [0.715; 0.798] | 0.754 | 0.675 | -0.005 [-0.037; +0.027] |
| Chỉ entropy và số token | 0.735 [0.690; 0.776] | 0.759 | 0.638 | -0.028 [-0.069; +0.013] |
| Chỉ số token | 0.660 [0.607; 0.709] | 0.732 | 0.617 | -0.103 [-0.156; -0.052] |
| Dò-trước + số token ở 1.024 | 0.707 [0.660; 0.750] | 0.695 | 0.675 | -0.056 [-0.096; -0.019] |
| Dò-trước + entropy ở 1.024 | 0.728 [0.684; 0.768] | 0.727 | 0.677 | -0.035 [-0.073; +0.002] |

Chuyển 25% sang Gemini (câu trả lời đã lưu, không gọi mới), độ chính xác / tỉ lệ token so với nghĩ hết:

| Tín hiệu | Kết quả |
|---|---|
| Dò-trước, trước khi nghĩ | 0.840 / 58.7% |
| Dò-trước + entropy, ở 1.024 | 0.838 / 63.3% |
| Dò-sau, sau khi nghĩ | 0.851 / 100.0% |
| Dò-trước + entropy, sau khi nghĩ | 0.858 / 100.0% |

Chuyển ở 1.024 − chuyển trước khi nghĩ: +0.000 [-0.014; +0.014].

Đối chứng âm, xáo nhãn phần học: 0.582.

