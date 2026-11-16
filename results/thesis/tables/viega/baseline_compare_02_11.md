# Qwen một mình, Gemini một mình, tác tử chuyển câu, cùng các câu

Độ chính xác. Trong ngoặc: phần hơn Qwen một mình [KTC 95% theo đề]. Câu trả lời Gemini đã lưu; không học lại gì. EXAMS-V chưa có Gemini nên không có hàng. Số Test là mô tả sau khóa.

| Bộ | Câu | Qwen một mình | Gemini một mình | Chuyển 10% | Chuyển 30% | Chuyển 50% | Gemini hơn Qwen | Nửa câu tự tin nhất: Qwen / Gemini |
|---|---|---|---|---|---|---|---|---|
| Val MMMU-Pro | 300 | 0.577 | 0.780 | 0.610 (+0.033 [+0.007; +0.060]) | 0.667 (+0.090 [+0.047; +0.133]) | 0.720 (+0.143 [+0.093; +0.193]) | +0.203 [+0.147; +0.260] | 0.767 / 0.887 |
| Val VMMU | 204 | 0.716 | 0.941 | 0.775 (+0.059 [+0.022; +0.098]) | 0.882 (+0.167 [+0.104; +0.237]) | 0.931 (+0.216 [+0.138; +0.304]) | +0.225 [+0.147; +0.312] | 0.961 / 0.980 |
| Test VMMU | 417 | 0.758 | 0.950 | 0.803 (+0.046 [+0.016; +0.075]) | 0.866 (+0.108 [+0.058; +0.143]) | 0.928 (+0.170 [+0.108; +0.214]) | +0.192 [+0.125; +0.241] | 0.933 / 0.976 |
| Test MMMU-Pro (phụ, tác tử không đọc lại) | 500 | 0.556 | 0.840 | 0.590 (+0.034 [+0.016; +0.054]) | 0.682 (+0.126 [+0.094; +0.158]) | 0.756 (+0.200 [+0.160; +0.240]) | +0.284 [+0.236; +0.330] | 0.756 / 0.924 |

## Góc nhìn trên cùng các câu (Train + Val VMMU, khám phá)

| Góc nhìn | Câu | Qwen một mình | Qwen hỏi theo góc nhìn | Gemini một mình |
|---|---|---|---|---|
| Chữ do người chép + hình cắt | 97 | 0.639 | 0.732 | 0.938 |
| Mô tả thay ảnh, Gemini viết | 169 | 0.675 | 0.728 | 0.929 |
| Mô tả thay ảnh, người viết | 97 | 0.639 | 0.701 | 0.938 |
| Mô hình tự mô tả ảnh | 176 | 0.665 | 0.653 | 0.932 |

Chi phí Gemini đã ghi: trung bình 0.00186 đô mỗi câu, 1730/4278 câu có ghi.
