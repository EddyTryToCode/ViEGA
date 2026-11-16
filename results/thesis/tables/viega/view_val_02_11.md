# Cổng trên Val: đổi góc nhìn và giám khảo khác họ (docs/view_02_11_plan.md)

## Đổi góc nhìn

### Đổi góc nhìn, 504 câu

Khác đáp án Qwen: 0.323. Sai khi trùng 0.235, sai khi khác 0.644. Một mình AUROC 0.693.

| | Tác tử | Tác tử + công cụ | Hiệu [KTC 95%] |
|---|---|---|---|
| AUROC gộp | 0.807 | 0.814 | +0.007 [-0.006; +0.020] |
| AURC gộp | 0.164 | 0.158 | -0.006 [-0.017; +0.002] |
| NLL gộp | 0.512 | 0.505 | -0.007 [-0.022; +0.008] |
| AUROC MMMU-Pro (một mình 0.658) | 0.765 | 0.772 | +0.007 [-0.010; +0.024] |
| AUROC VMMU (một mình 0.763) | 0.859 | 0.864 | +0.005 [-0.013; +0.026] |

**Tiêu chí: KHÔNG ĐẠT.** Cần AUROC gộp ≥ +0.02, KTC trên 0, mỗi bộ đề ≥ -0.01.

### Đổi góc nhìn: cùng các câu, độ chính xác

| Bộ | Câu | Qwen | Công cụ một mình | Gemini | Chuyển 30% rủi ro nhất sang công cụ | Chuyển 50% | Đổi theo công cụ khi khác đáp án và tác tử đang nghi (rủi ro > 0,5) |
|---|---|---|---|---|---|---|---|
| MMMU-Pro | 300 | 0.577 | 0.533 | 0.780 | 0.573 | 0.553 | 0.557 (đổi 0.23) |
| VMMU | 204 | 0.716 | 0.681 | 0.941 | 0.721 | 0.701 | 0.716 (đổi 0.14) |
| Gộp | 504 | 0.633 | 0.593 | 0.845 | 0.619 | 0.611 | 0.621 (đổi 0.20) |

Đối chứng trên các câu có lần chạy thứ hai:

### Chạy lại y nguyên, 243 câu

Khác đáp án Qwen: 0.284. Sai khi trùng 0.305, sai khi khác 0.739. Một mình AUROC 0.680.

| | Tác tử | Tác tử + công cụ | Hiệu [KTC 95%] |
|---|---|---|---|
| AUROC gộp | 0.793 | 0.797 | +0.004 [-0.014; +0.024] |
| AURC gộp | 0.221 | 0.219 | -0.002 [-0.011; +0.006] |
| NLL gộp | 0.546 | 0.539 | -0.006 [-0.027; +0.013] |
| AUROC MMMU-Pro (một mình 0.669) | 0.774 | 0.779 | +0.004 [-0.019; +0.026] |
| AUROC VMMU (một mình 0.771) | 0.900 | 0.887 | -0.013 [-0.048; +0.014] |

### Đổi góc nhìn, cùng các câu đối chứng, 243 câu

Khác đáp án Qwen: 0.346. Sai khi trùng 0.289, sai khi khác 0.690. Một mình AUROC 0.685.

| | Tác tử | Tác tử + công cụ | Hiệu [KTC 95%] |
|---|---|---|---|
| AUROC gộp | 0.793 | 0.798 | +0.005 [-0.016; +0.027] |
| AURC gộp | 0.221 | 0.215 | -0.006 [-0.022; +0.007] |
| NLL gộp | 0.546 | 0.541 | -0.005 [-0.027; +0.019] |
| AUROC MMMU-Pro (một mình 0.678) | 0.774 | 0.784 | +0.010 [-0.013; +0.032] |
| AUROC VMMU (một mình 0.788) | 0.900 | 0.892 | -0.009 [-0.045; +0.021] |

## Giám khảo khác họ (Gemma 4)

### Giám khảo khác họ (Gemma 4), 139 câu

Khác đáp án Qwen: 0.547. Sai khi trùng 0.048, sai khi khác 0.645. Một mình AUROC 0.816.

| | Tác tử | Tác tử + công cụ | Hiệu [KTC 95%] |
|---|---|---|---|
| AUROC gộp | 0.785 | 0.856 | +0.071 [+0.017; +0.126] |
| AURC gộp | 0.201 | 0.148 | -0.053 [-0.110; -0.002] |
| NLL gộp | 0.536 | 0.448 | -0.088 [-0.160; -0.007] |
| AUROC MMMU-Pro (một mình 0.730) | 0.782 | 0.816 | +0.034 [-0.032; +0.103] |
| AUROC VMMU (một mình 0.936) | 0.781 | 0.916 | +0.135 [+0.036; +0.249] |

**Tiêu chí: ĐẠT.** Cần AUROC gộp ≥ +0.02, KTC trên 0, mỗi bộ đề ≥ -0.01.

### Giám khảo khác họ (Gemma 4): cùng các câu, độ chính xác

| Bộ | Câu | Qwen | Công cụ một mình | Gemini | Chuyển 30% rủi ro nhất sang công cụ | Chuyển 50% | Đổi theo công cụ khi khác đáp án và tác tử đang nghi (rủi ro > 0,5) |
|---|---|---|---|---|---|---|---|
| MMMU-Pro | 85 | 0.565 | 0.435 | 0.765 | 0.588 | 0.565 | 0.565 (đổi 0.41) |
| VMMU | 54 | 0.722 | 0.722 | 0.963 | 0.685 | 0.722 | 0.704 (đổi 0.19) |
| Gộp | 139 | 0.626 | 0.547 | 0.842 | 0.633 | 0.576 | 0.619 (đổi 0.32) |

Đối chứng trên các câu có lần chạy thứ hai:

### Chạy lại y nguyên, 63 câu

Khác đáp án Qwen: 0.381. Sai khi trùng 0.308, sai khi khác 0.667. Một mình AUROC 0.671.

| | Tác tử | Tác tử + công cụ | Hiệu [KTC 95%] |
|---|---|---|---|
| AUROC gộp | 0.707 | 0.698 | -0.009 [-0.076; +0.059] |
| AURC gộp | 0.334 | 0.340 | +0.006 [-0.027; +0.041] |
| NLL gộp | 0.637 | 0.638 | +0.001 [-0.049; +0.052] |
| AUROC MMMU-Pro (một mình 0.667) | 0.720 | 0.706 | -0.014 [-0.085; +0.058] |

### Giám khảo khác họ (Gemma 4), cùng các câu đối chứng, 63 câu

Khác đáp án Qwen: 0.667. Sai khi trùng 0.048, sai khi khác 0.643. Một mình AUROC 0.768.

| | Tác tử | Tác tử + công cụ | Hiệu [KTC 95%] |
|---|---|---|---|
| AUROC gộp | 0.707 | 0.786 | +0.079 [-0.006; +0.178] |
| AURC gộp | 0.334 | 0.248 | -0.086 [-0.196; +0.024] |
| NLL gộp | 0.637 | 0.537 | -0.100 [-0.208; +0.006] |
| AUROC MMMU-Pro (một mình 0.756) | 0.720 | 0.791 | +0.070 [-0.015; +0.187] |

