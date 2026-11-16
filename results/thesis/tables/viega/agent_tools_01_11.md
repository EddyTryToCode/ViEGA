# Tác tử chọn công cụ, phát lại trên dữ liệu đã có (thăm dò 01/11/2026, không phải kết quả giữ riêng)

1120 câu có đủ công cụ: MMMU-Pro 924, VMMU 196. Chi phí trung bình mỗi câu: đọc lại $0.0055, chạy lần hai $0.0331, Gemini $0.0045.

## Mỗi tập công cụ, dùng cho mọi câu

| Công cụ trả phí | Chi phí một câu | AUROC MMMU-Pro | AUROC VMMU | Brier |
|---|---|---|---|---|
| Không (Dò-trước + entropy) | $0.0000 | 0.758 | 0.790 | 0.1933 |
| Dò-sau | $0.0055 | 0.772 | 0.824 | 0.1853 |
| Chạy lần hai | $0.0331 | 0.800 | 0.788 | 0.1804 |
| Gemini | $0.0045 | 0.913 | 0.977 | 0.0837 |
| Dò-sau + Chạy lần hai | $0.0386 | 0.805 | 0.814 | 0.1756 |
| Dò-sau + Gemini | $0.0100 | 0.914 | 0.980 | 0.0830 |
| Chạy lần hai + Gemini | $0.0375 | 0.914 | 0.977 | 0.0835 |
| Dò-sau + Chạy lần hai + Gemini | $0.0431 | 0.915 | 0.978 | 0.0829 |

## Chọn theo từng câu, so với cùng mức chi

| λ (bit trên đô) | Chi một câu | Lần dùng Dò-sau / lần hai / Gemini | Tác tử: MMMU-Pro / VMMU | Chi ngẫu nhiên cùng mức: MMMU-Pro / VMMU | Gemini cho ngẫu nhiên cùng mức: MMMU-Pro / VMMU |
|---|---|---|---|---|---|
| 1000 | $0.0000 | 0.00 / 0.00 / 0.00 | 0.758 / 0.790 | 0.758 / 0.790 | 0.758 / 0.790 |
| 300 | $0.0001 | 0.00 / 0.00 / 0.06 | 0.784 / 0.790 | 0.758 / 0.790 | 0.765 / 0.799 |
| 100 | $0.0014 | 0.00 / 0.00 / 0.53 | 0.890 / 0.868 | 0.849 / 0.798 | 0.868 / 0.923 |
| 30 | $0.0036 | 0.01 / 0.00 / 0.92 | 0.915 / 0.944 | 0.899 / 0.965 | 0.913 / 0.981 |
| 10 | $0.0044 | 0.03 / 0.00 / 0.99 | 0.912 / 0.975 | 0.900 / 0.969 | 0.911 / 0.977 |
| 3 | $0.0046 | 0.12 / 0.01 / 0.99 | 0.913 / 0.975 | 0.899 / 0.969 | 0.913 / 0.977 |
