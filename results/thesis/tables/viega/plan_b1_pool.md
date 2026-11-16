# B1: bộ dò gộp token trước khi nghĩ (kế hoạch 30/10)

Học 1160 câu (MMMU-Pro phần thử + VMMU H + X), chấm 1330 câu MMMU-Pro giữ riêng; trạng thái đọc lại bf16 trên Modal (GPU L4, A10G hoặc L40S tùy máy trống; cổng 30 câu: tương quan 0,999 với trạng thái đã lưu).

| Đầu vào bộ dò | Chọn trên tập học | Kiểm định chéo (tập học) | AUROC giữ riêng [KTC 95%] |
|---|---|---|---|
| Token cuối (như bộ dò hiện tại) | lớp 32, C = 0.001 | 0,663 | 0,700 [0,672; 0,727] |
| Token cuối + trung bình token ảnh | lớp 24, C = 0.0001 | 0,675 | 0,706 [0,678; 0,734] |
| Trung bình token ảnh | lớp 24, C = 0.001 | 0,671 | 0,660 [0,632; 0,691] |
| Trung bình token chữ của đề | lớp 12, C = 0.001 | 0,670 | 0,644 [0,614; 0,673] |

Giả thuyết B1: (token cuối + trung bình token ảnh) − (token cuối) = +0.006 [-0.006; +0.019], p một phía 0.1560 ⇒ **KHÔNG ĐẠT**.

