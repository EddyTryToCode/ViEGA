# Gán nhãn v2 — hướng dẫn nhanh

**Codebook:** `docs/annotation_codebook_v2.md` (đọc kỹ một lần trước khi bắt đầu, ~15 phút).

## Mở công cụ
Mở `annotator.html` bằng Chrome/Edge. Ảnh và dữ liệu (`images/`, `items.js`) phải nằm cùng thư mục. Không cần server, không cần mạng.

## Quy trình
1. Gõ tên vào ô **Người gán** (vd `quyen`). Nhãn được lưu trong trình duyệt **theo từng tên**.
2. Chọn bộ:
   - **Tất cả (100):** người gán chính.
   - **Bộ annotator 2 (30):** gửi cho bạn cùng lớp. Bạn ấy chỉ gán 30 ca này, dùng tên riêng.
   - **Bộ gán lại (30):** người gán chính gán lại **sau ít nhất 3 ngày**, dùng tên khác (vd `quyen_r2`) để không ghi đè nhãn cũ.
3. Mỗi ca làm theo 5 bước của codebook. **Ctrl+S** để lưu.
4. **Xuất CSV** sau mỗi buổi làm, để phòng trình duyệt xoá dữ liệu. Lưu file vào `diagnosis/annotations_v2/exports/`.

## Mục tiêu tiến độ
~35 ca/ngày (02–04/10), mỗi ca 4–6 phút. Với ca reasoning dài: bấm **Đến kết luận ↓**, rồi dùng ô tìm kiếm để dò các con số/từ khoá của từng dữ kiện.

## Quy tắc gán mù
- **Không** mở `results/thesis/labels/` (nhãn LLM).
- **Không** xem kết quả các thí nghiệm C1–C5.
- **Không** trao đổi nhãn với annotator 2 trước khi cả hai xong.

## Sau khi xong
```bash
python scripts/annotation_agreement.py v2   diagnosis/annotations_v2/exports/<file_quyen>.csv     # người–LLM
python scripts/annotation_agreement.py pair <file_quyen>.csv <file_ban>.csv                       # liên người gán
python scripts/annotation_agreement.py pair <file_quyen>.csv <file_quyen_r2>.csv                  # nội người gán
```
