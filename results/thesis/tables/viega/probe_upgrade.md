# Nâng cấp bộ dò — thăm dò (docs/probe_upgrade_plan.md)

Tập học 1160 câu; thêm 400 câu VMMU cho B5; kiểm tra 1330 câu MMMU-Pro giữ riêng.

## AUROC dự đoán câu sai

| Biến thể | CV trên tập học | AUROC kiểm tra [KTC 95%] | Chênh với B0 [KTC 95%] |
|---|---|---|---|
| B0 logistic, 1 lớp, end | 0.737 | 0.756 [0.730; 0.781] | – |
| B1 ghép 8 lớp (PCA 256) | 0.745 | 0.768 [0.743; 0.793] | +0.013 [+0.001; +0.025] |
| B2 ghép 5 vị trí (PCA 256) | 0.721 | 0.763 [0.738; 0.789] | +0.007 [-0.005; +0.020] |
| B3 MLP (PCA 256) | 0.686 | 0.700 [0.673; 0.728] | -0.055 [-0.075; -0.037] |
| B4 xếp chồng (bộ dò + p_after + DeepConf + độ dài) | 0.745 | 0.773 [0.749; 0.797] | +0.017 [+0.008; +0.026] |
| B5 B0 + 400 câu VMMU | 0.747 | 0.772 [0.747; 0.798] | +0.016 [+0.004; +0.028] |

B0: lớp chỉ số 2 (C = 0.001); bộ dò pre: lớp chỉ số 5 (C = 0.001). B6 học trên 400 câu pilot (CV 0.752).

## Độ chính xác khi chuyển k% câu rủi ro nhất sang Gemini

Qwen một mình 0.558; Gemini một mình 0.818.

| Điểm rủi ro | k = 10% | k = 20% | k = 30% |
|---|---|---|---|
| B0 logistic, 1 lớp, end | 0.595 | 0.638 | 0.677 |
| B1 ghép 8 lớp (PCA 256) | 0.597 | 0.645 | 0.689 |
| B2 ghép 5 vị trí (PCA 256) | 0.597 | 0.644 | 0.681 |
| B3 MLP (PCA 256) | 0.600 | 0.641 | 0.667 |
| B4 xếp chồng (bộ dò + p_after + DeepConf + độ dài) | 0.604 | 0.645 | 0.680 |
| B5 B0 + 400 câu VMMU | 0.595 | 0.639 | 0.689 |
| B6 nhãn định tuyến (Qwen sai và Gemini đúng) | 0.608 | 0.644 | 0.685 |
| Ngẫu nhiên (trung bình 200 lần) | 0.584 | 0.610 | 0.635 |
| Lý tưởng (biết trước) | 0.658 | 0.758 | 0.856 |
