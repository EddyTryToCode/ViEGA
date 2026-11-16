# Tín hiệu bắt được loại lỗi nào (thăm dò, chỉ dữ liệu phát triển)

210 câu VMMU Phát triển, 41 câu có nhãn lỗi. Bắt được: rủi ro nằm trong 30% cao nhất. Học loại trừ câu cùng đề.

AUROC: Dò-trước 0.717; Dò-sau 0.789; Dò-trước + entropy 0.780; Chỉ số token 0.716.

| Nhóm | Số câu | Dò-trước | Dò-sau | Dò-trước + entropy | Chỉ số token |
|---|---|---|---|---|---|
| Đối chứng: mọi câu đúng | 133 | 0.21 | 0.16 | 0.17 | 0.16 |
| Đối chứng: mọi câu sai | 77 | 0.45 | 0.55 | 0.53 | 0.55 |
| KNOWLEDGE | 16 | 0.31 | 0.44 | 0.38 | 0.31 |
| VISUAL_EVIDENCE | 15 | 0.40 | 0.47 | 0.27 | 0.27 |
| NON_CONVERGENCE | 5 | 0.40 | 0.80 | 1.00 | 1.00 |
| REASONING | 2 | 1.00 | 0.50 | 1.00 | 0.50 |
| OTHER | 2 | 0.50 | 0.50 | 0.50 | 0.50 |
| INTEGRATION | 1 | 0.00 | 0.00 | 0.00 | 1.00 |

