# Dò-sau theo lớp trên các mô hình (mô tả, 15/11)

Cùng hàng, nhãn, 5 phần theo đề như mm_14_11.md; lớp chọn trước theo độ sâu 2/3. Lớp tốt nhất được chọn trên chính dữ liệu chấm, nên AUROC của nó lạc quan.

| Mô hình | Số lớp | Lớp chọn trước | AUROC lớp chọn | Lớp tốt nhất | AUROC lớp tốt nhất | Chênh | Phân vị 90 các lớp |
|---|---|---|---|---|---|---|---|
| Qwen3-VL-4B-Thinking | 36 | 24 | 0.848 | 28 | 0.852 | +0.005 | 0.852 |
| Qwen3-VL-8B-Instruct | 36 | 24 | 0.812 | 27 | 0.825 | +0.013 | 0.822 |
| GLM-4.6V-Flash | 40 | 27 | 0.754 | 22 | 0.761 | +0.007 | 0.758 |
| Ministral 3 8B Instruct | 34 | 23 | 0.738 | 24 | 0.739 | +0.000 | 0.736 |
