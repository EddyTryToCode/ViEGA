# Dò-trước và Dò-sau trên trọn benchmark (kiểm định chéo 5 phần; THĂM DÒ, không đăng ký trước)

Mỗi câu được chấm bởi bộ dò học trên 4/5 còn lại của cùng benchmark. Ngoặc vuông: KTC 95% bootstrap (1.000 lần).
AUROC, APGR càng lớn càng tốt; AURC, ECE, CPT(80%) càng nhỏ càng tốt. Ngẫu nhiên: AUROC 0,5, APGR ≈ 0,55, CPT(80%) = 80%.

## Dò-trước — VMMU: 2548 câu; Qwen 66.2%, Gemini 91.2%

| Tín hiệu | AUROC | AURC (lý tưởng 0,065) | ECE | APGR | CPT(80%) | Chuyển 20%: độ chính xác |
|---|---|---|---|---|---|---|
| Dò-trước | 0,752 [0,733; 0,771] | 0,174 | 0,045 | 0,71 | 53% | 74.4% |
| Đối chứng môn + độ dài | 0,638 [0,616; 0,660] | 0,244 | 0,012 | 0,63 | 67% | 72.7% |
| Ngẫu nhiên | 0,500 | 0,338 | – | ≈0,55 | 80% | 71.2% |
| Lý tưởng | 1,000 | 0,065 | – | – | – | 86.3% |

Chuyển 20% ngay khi đọc đề: Qwen bớt 35.8% token suy nghĩ.

## Dò-trước — MMMU-Pro: 1730 câu; Qwen 55.7%, Gemini 82.5%

| Tín hiệu | AUROC | AURC (lý tưởng 0,117) | ECE | APGR | CPT(80%) | Chuyển 20%: độ chính xác |
|---|---|---|---|---|---|---|
| Dò-trước | 0,721 [0,698; 0,743] | 0,270 | 0,026 | 0,65 | 65% | 63.1% |
| Đối chứng môn + độ dài | 0,622 [0,596; 0,648] | 0,352 | 0,046 | 0,60 | 74% | 61.6% |
| Ngẫu nhiên | 0,500 | 0,443 | – | ≈0,55 | 80% | 61.1% |
| Lý tưởng | 1,000 | 0,117 | – | – | – | 75.7% |

Chuyển 20% ngay khi đọc đề: Qwen bớt 24.3% token suy nghĩ.

## Dò-sau — VMMU: 1051 câu; Qwen 48.0%, Gemini 87.8%

| Tín hiệu | AUROC | AURC (lý tưởng 0,168) | ECE | APGR | CPT(80%) | Chuyển 20%: độ chính xác |
|---|---|---|---|---|---|---|
| Dò-sau | 0,721 [0,691; 0,753] | 0,327 | 0,057 | 0,66 | 63% | 59.5% |
| Đối chứng môn + độ dài | 0,571 [0,537; 0,604] | 0,462 | 0,033 | 0,58 | 78% | 58.0% |
| Độ dài suy nghĩ | 0,688 [0,657; 0,718] | 0,379 | – | 0,65 | 68% | 59.2% |
| Ngẫu nhiên | 0,500 | 0,520 | – | ≈0,55 | 80% | 56.0% |
| Lý tưởng | 1,000 | 0,168 | – | – | – | 68.0% |

## Dò-sau — MMMU-Pro: 1730 câu; Qwen 55.7%, Gemini 82.5%

| Tín hiệu | AUROC | AURC (lý tưởng 0,117) | ECE | APGR | CPT(80%) | Chuyển 20%: độ chính xác |
|---|---|---|---|---|---|---|
| Dò-sau | 0,777 [0,756; 0,799] | 0,232 | 0,033 | 0,71 | 55% | 65.2% |
| Đối chứng môn + độ dài | 0,622 [0,596; 0,647] | 0,352 | 0,046 | 0,60 | 74% | 61.6% |
| Độ dài suy nghĩ | 0,649 [0,623; 0,675] | 0,334 | – | 0,67 | 70% | 66.0% |
| Ngẫu nhiên | 0,500 | 0,443 | – | ≈0,55 | 80% | 61.1% |
| Lý tưởng | 1,000 | 0,117 | – | – | – | 75.7% |

