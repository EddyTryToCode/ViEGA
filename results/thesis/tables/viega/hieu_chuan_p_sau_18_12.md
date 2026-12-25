# Xác suất đáp án của Qwen so với xác suất sai của bộ gộp (mô tả, khám phá, bổ sung 18/12/2026)

p_sau là xác suất Qwen gán cho đáp án đã chốt; xác suất sai mà nó ngầm báo là 1 − p_sau. p̂ là xác suất sai của bộ gộp năm công cụ.
ECE 15 nhóm và NLL theo src/thesis/bench.py. Không có kiểm định; chỉ đọc điểm đã lưu.

## Tổng quan

| Tập, nhãn | Câu | Câu sai | Câu sai có p_sau > 0,99 | Câu có p_sau > 0,99 | Tỉ lệ sai thật trong nhóm đó | 1 − p_sau TB trong nhóm | p̂ TB trong nhóm | ECE p_sau / p̂ | NLL p_sau / p̂ |
|---|---|---|---|---|---|---|---|---|---|
| Chấm VMMU, gốc | 417 | 101 | 91 | 400 | 0.228 | 0.0001 | 0.286 | 0.239 / 0.088 | 1.964 / 0.455 |
| Chấm EXAMS-V, gốc | 500 | 145 | 83 | 399 | 0.208 | 0.0007 | 0.179 | 0.251 / 0.100 | 1.562 / 0.560 |
| Chấm hai bộ, gốc | 917 | 246 | 174 | 799 | 0.218 | 0.0004 | 0.232 | 0.243 / 0.061 | 1.745 / 0.512 |
| Tổng hợp VMMU + EXAMS-V, nhãn đã kiểm | 1612 | 282 | 200 | 1422 | 0.141 | 0.0006 | 0.188 | 0.150 / 0.043 | 1.129 / 0.361 |

## Các câu Qwen gán trên 99%, chia theo p̂ của bộ gộp (Chấm hai bộ, đáp án gốc)

| p̂ của bộ gộp | Câu | p̂ trung bình | Tỉ lệ sai thực tế | 1 − p_sau trung bình |
|---|---|---|---|---|
| [0.0; 0.1) | 260 | 0.060 | 0.062 | 0.0003 |
| [0.1; 0.3) | 304 | 0.182 | 0.164 | 0.0005 |
| [0.3; 0.5) | 130 | 0.378 | 0.408 | 0.0004 |
| [0.5; 1.0] | 105 | 0.626 | 0.524 | 0.0008 |

Trong 799 câu này: AUROC của p_sau 0.732, của p̂ 0.768.
