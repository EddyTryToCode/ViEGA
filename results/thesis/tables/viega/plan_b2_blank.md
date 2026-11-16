# B2: Dò-trước khi thay ảnh đề bằng ảnh trắng (kế hoạch 30/10, mô tả)

Bộ dò Dò-trước đóng băng. Nhãn: Qwen sai ở lần giải với ảnh thật. 'Ảnh thật' = trạng thái đã lưu (đọc bf16/fp16 trước đây).

| Tập | Số câu | AUROC, ảnh thật [KTC 95%] | AUROC, ảnh trắng [KTC 95%] | Hiệu [KTC 95%] |
|---|---|---|---|---|
| MMMU-Pro giữ riêng | 1330 | 0,703 [0,675; 0,729] | 0,508 [0,478; 0,538] | +0.194 [+0.153; +0.234] |
| VMMU kiểm tra (T) | 200 | 0,742 [0,660; 0,817] | 0,482 [0,393; 0,569] | +0.260 [+0.148; +0.371] |

Đối chứng chỉ dùng câu hỏi (môn + độ dài đề) đã chấm trước đây: 0,589 (MMMU-Pro giữ riêng).

Lưu ý khi đọc (thêm sau khi chấm, không đổi số): cả MMMU-Pro (bản `vision`) lẫn VMMU đều in **toàn bộ đề trong ảnh**, nên ảnh trắng
xóa cả câu hỏi chứ không chỉ phần hình. Kết quả chỉ cho thấy bộ dò đọc **nội dung trang đề** (không lợi dụng kích thước ảnh hay câu
lệnh chung), chưa tách được phần chữ với phần hình. Bộ dò đóng băng trên trạng thái lệch phân phối, nên cũng không đo được "học lại
trên ảnh trắng thì còn bao nhiêu".
