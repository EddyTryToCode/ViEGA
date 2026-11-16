# Một mức AUROC nghĩa là gì cho quyết định (13/11)

Bộ chuẩn 1.0, VMMU + EXAMS-V, 1612 câu, Qwen sai 17.5% (282 câu).

| Tín hiệu | AUROC | Câu sai nằm trong 30% rủi ro nhất (được gửi kiểm) | Giữ 70% câu tự tin nhất: độ chính xác | Câu sai còn lại trong 1.000 câu được giữ |
|---|---|---|---|---|
| Ngẫu nhiên (không tự đánh giá) | 0.500 | 30% | 82.5% | 175 |
| Số token | 0.671 | 54% | 88.4% | 116 |
| Entropy kiểu DeepConf | 0.749 | 64% | 91.0% | 90 |
| Dò-sau | 0.808 | 68% | 92.1% | 79 |
| Tác tử 1.0 | 0.832 | 73% | 93.3% | 67 |
