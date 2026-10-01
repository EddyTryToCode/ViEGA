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

## Quy trình mới (01/10): Claude gán trước, người duyệt
Bộ nhãn trước của Claude được tách làm hai phần:
- **80 ca có nhãn trước** — `claude/prelabels_for_review.csv`.
- **20 ca mù** (số thứ tự trong `claude/blind_holdout_numbers.json`) — nhãn của Claude **niêm phong** trong `claude/SEALED_*`. **Không mở** cho đến khi bạn gán xong 20 ca này.

### Các bước
1. **Duyệt 80 ca có nhãn trước:**
   - đặt tên người gán `quyen_review`;
   - bấm **Nhập CSV** → chọn `claude/prelabels_for_review.csv`;
   - duyệt từng ca, sửa nếu không đồng ý, rồi **Ctrl+S**;
   - xong thì **Xuất CSV** vào `exports/`.
2. **Gán mù 20 ca:**
   - đặt tên `quyen`, **không** nhập CSV;
   - tự gán các ca có số trong `blind_holdout_numbers.json`, rồi **Xuất CSV**.
3. **Ca `PENDING_TRACE` (71 ca):**
   - baseline cũ không lưu chuỗi suy luận nên chưa gán được lỗi chính;
   - khi duyệt, bạn chỉ kiểm tra *tính hợp lệ của câu, đáp án tham chiếu, dữ kiện cần thiết*;
   - lỗi chính sẽ được gán sau lần chạy lại C0′ (05/10).
4. **Ưu tiên kiểm tra kỹ** các ca có ghi chú "cần người am hiểu luật" (Lái xe) và mọi ca `QUESTIONABLE_GT`.

### Tính độ đồng thuận
```bash
python scripts/annotation_agreement.py pair exports/<quyen_blind20>.csv diagnosis/annotations_v2/claude/SEALED_blind20_do_not_open.csv
```
