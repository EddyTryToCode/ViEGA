# Chẩn đoán theo hành động (khám phá, 10/11): tác tử 1.0 trên bộ chuẩn 1.0, Qwen3-VL-8B-Thinking

Rủi ro = điểm P1 của tác tử 1.0 đã lưu (học trên Học + Chọn). Cột "30% rủi ro nhất": tỉ lệ câu của nhóm nằm trong 30% câu tác tử cho là rủi ro nhất của bộ đó.

## VMMU (417 câu)

| Nhóm | Câu | Trung vị hạng rủi ro | 30% rủi ro nhất |
|---|---|---|---|
| Mô hình đúng | 316 | 0.40 | 21% |
| Đáp án chuẩn sai (mô hình thực ra đúng) | 6 | 0.30 | 0% |
| Sai, Gemini đúng → gửi kiểm | 87 | 0.78 | 60% |
| Sai, Gemini cũng sai → từ chối | 8 | 0.91 | 100% |

- AUROC tác tử, sai mà Gemini sửa được so với đúng: 0.817 [0.745; 0.905]
- AUROC tác tử, sai mà Gemini cũng sai so với đúng: 0.953 [0.931; 0.983]
- Trong các câu đáp án gốc chấm sai (101), rủi ro THẤP nhận ra câu đáp án chuẩn sai: AUROC 0.881 [0.717; 1.000] (6 câu đáp án chuẩn sai)
- Có lời giải thứ hai cùng câu lệnh: 152 câu; trong 42 câu sai thật, 12 câu giải lại thì đúng; 30% rủi ro nhất: 67% (giải lại đúng) so với 63% (giải lại vẫn sai)

## EXAMS-V (1195 câu)

| Nhóm | Câu | Trung vị hạng rủi ro | 30% rủi ro nhất |
|---|---|---|---|
| Mô hình đúng | 905 | 0.42 | 22% |
| Đáp án chuẩn sai (mô hình thực ra đúng) | 103 | 0.53 | 22% |
| Sai, Gemini đúng → gửi kiểm | 142 | 0.87 | 80% |
| Sai, Gemini cũng sai → từ chối | 45 | 0.78 | 60% |

- AUROC tác tử, sai mà Gemini sửa được so với đúng: 0.849 [0.813; 0.882]
- AUROC tác tử, sai mà Gemini cũng sai so với đúng: 0.779 [0.710; 0.842]
- Trong các câu đáp án gốc chấm sai (290), rủi ro THẤP nhận ra câu đáp án chuẩn sai: AUROC 0.812 [0.759; 0.863] (103 câu đáp án chuẩn sai)

