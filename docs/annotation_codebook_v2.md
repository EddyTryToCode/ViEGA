# Codebook gán nhãn lỗi v2 — ViEGA

**Phiên bản:** v2.0 (2026-10-01) · **Thay thế:** giao thức H1–H5 của bộ 224 ca (v1)
**Dùng cho:** người gán (Quyền, bạn cùng lớp) và LLM-judge — **cùng một quy trình**.

**Vì sao cần v2:** ở v1, 73% ca lỗi thật bị gán UNCERTAIN, và 223/224 ca ghi tin cậy HIGH kể cả khi UNCERTAIN. v2 thay cách "đọc rồi phán" bằng **danh sách bằng chứng** (evidence checklist): giải đề trước, liệt kê từng dữ kiện cần thiết, rồi dò xem model sai ở **dữ kiện/bước đầu tiên** nào.

---

## 0. Bạn được xem gì / không được xem gì

| Được xem | Không được xem |
|---|---|
| Ảnh đề gốc, đáp án đúng (GT), đáp án của model, toàn bộ reasoning của model | Nhãn tự động (họ lỗi phản thực tế), output các điều kiện C1–C5, câu trả lời của Gemini |
| Với ca thuộc tập H: mô tả hình do VMMU viết (bằng chứng tham khảo) | Nhãn của người gán khác |
| Số token output và cờ cạn thinking budget 12k | |

## 1. Quy trình 5 bước cho mỗi ca

### Bước 1 — Kiểm tra tính hợp lệ của câu hỏi (`item_validity`)

| Giá trị | Khi nào |
|---|---|
| `VALID` | Đề đọc được, GT đúng theo hiểu biết của bạn |
| `QUESTIONABLE_GT` | Bạn tin GT sai, **ghi lý do cụ thể** trong `notes` (vd: "tính lại được 3/2, GT ghi D = ln 2/3") |
| `AMBIGUOUS_ITEM` | Đề thiếu dữ kiện / ảnh mờ / có nhiều đáp án hợp lý |

Nếu khác `VALID` → **dừng**, không gán lỗi model (`primary_failure = NOT_A_MODEL_FAILURE`).

### Bước 2 — Tự giải và liệt kê dữ kiện cần thiết (`required_evidence`)

Ghi **2–6 dữ kiện nguyên tử** cần để ra đáp án, mỗi dòng một ý, ghi nguồn:
```
[T] Đề hỏi khoảng đồng biến của y = f(x)
[V] Bảng biến thiên: f' > 0 trên (-∞; -2)
[K] Kiến thức: f' > 0 ⇒ f đồng biến
```
`[T]` = chữ trong đề/phương án · `[V]` = dữ kiện thị giác (số, nhãn, ký hiệu, vị trí, giá trị bảng/biểu đồ) · `[K]` = kiến thức môn học/luật.

### Bước 3 — Dò reasoning của model theo từng dữ kiện (`evidence_check`)

Với mỗi dữ kiện ở Bước 2, đánh dấu **một** trạng thái:

| Mã | Ý nghĩa |
|---|---|
| `OK` | Model nêu đúng |
| `MISREAD` | Model nêu sai giá trị/ký hiệu (vd đọc 3 thành 8; đọc sai chữ trong đề) |
| `MISSED` | Model không nhắc tới dù cần thiết |
| `MISINTERP` | Đọc đúng nhưng hiểu sai ý nghĩa/quan hệ (vd nhầm trục, nhầm chiều mũi tên, nhầm loại biển báo) |
| `WRONG_KNOWLEDGE` | Áp dụng sai/thiếu kiến thức `[K]` |
| `UNCLEAR` | Không xác định được từ reasoning |

Mẹo cho reasoning dài (> 8k token): đọc **đoạn kết luận cuối** trước, rồi tìm (Ctrl+F) các con số/từ khoá của dữ kiện `[V]`.

### Bước 4 — Chọn lỗi chính (`primary_failure`) theo cây quyết định

Lỗi chính = **nút thắt sớm nhất** trên chuỗi đọc đề → tìm bằng chứng → hiểu → suy luận → chốt đáp án.

```
Model đã có kết luận đúng trong reasoning nhưng ghi sai chữ cái?  → E6 Answer mapping
Có dữ kiện [T] bị MISREAD/MISSED?                              → E1-T Perception (text)
Có dữ kiện [V] bị MISREAD?                                     → E1-V Perception (visual)
Có dữ kiện [V] bị MISSED, hoặc model dùng sai vùng/dữ kiện?     → E2/E3 Localization / Evidence selection
Có dữ kiện bị MISINTERP?                                       → E4 Evidence interpretation
Có [K] bị WRONG_KNOWLEDGE?                                     → EK Knowledge
Mọi dữ kiện OK nhưng tính toán/logic sai?                      → E5 Reasoning
Reasoning lặp vòng / dao động / bị cắt ở trần 12k mà không có kết luận được chứng minh,
và không có lỗi nào ở trên xuất hiện trước đó?                 → E8 Non-convergence
Không xác định được                                            → UNCERTAIN (bắt buộc ghi uncertain_reason)
```

`uncertain_reason`: `U1` reasoning quá dài/rối · `U2` bản thân không giải được · `U3` nhiều lỗi khả dĩ ngang nhau.

**Thay đổi so với taxonomy E1–E7 của v1:**
- **E1 tách thành E1-T và E1-V.** Mục đích là phân biệt lỗi đọc chữ trong đề với lỗi đọc hình.
- **Thêm EK (Knowledge).** MMMU coi thiếu kiến thức là một nhóm lỗi riêng.
- **Thêm E8 (Non-convergence).** Lý do: 46,6% lỗi cạn thinking budget 12k (bị ép dừng suy luận).
- **E7 (Verification) chỉ dùng làm lỗi phụ:** model thấy mâu thuẫn mà vẫn chốt.

### Bước 5 — Can thiệp tối thiểu (`minimal_intervention`) và mức tin cậy (`confidence`)

`minimal_intervention` = thứ **ít nhất** mà model cần để làm đúng (chọn 1):

| Mã | Nghĩa | Họ phản thực tế tương ứng |
|---|---|---|
| `TEXT_OCR` | Cho chữ của đề dạng text | INTEGRATION |
| `ZOOM_CROP` | Phóng to / tách vùng hình | VISUAL_EVIDENCE |
| `DESCRIPTION` | Mô tả hình bằng lời | VISUAL_EVIDENCE |
| `REASONING_SCAFFOLD` | Gợi khung suy luận / bước giải | REASONING |
| `MORE_BUDGET` | Cho thêm thời gian suy nghĩ | NON_CONVERGENCE |
| `KNOWLEDGE_HINT` | Nhắc kiến thức/luật | KNOWLEDGE |
| `NONE_POSSIBLE` | Không can thiệp nào trong danh sách giúp được | — |

`confidence` — **định nghĩa vận hành**:
- `HIGH`: chỉ ra được **câu cụ thể** trong reasoning chứa lỗi đầu tiên (chép đoạn đó vào `evidence_quote`).
- `MEDIUM`: lỗi suy ra từ reasoning nhưng không có một câu duy nhất rõ ràng.
- `LOW`: phỏng đoán.

---

## 2. Ánh xạ sang họ lỗi phản thực tế (để tính κ người–máy)

| Nhãn người | Họ |
|---|---|
| E1-T, E2/E3 (khi lỗi nằm ở phần chữ/bố cục đề) | INTEGRATION |
| E1-V, E2/E3 (phần hình), E4 | VISUAL_EVIDENCE |
| E5 | REASONING |
| EK | KNOWLEDGE |
| E8 | NON_CONVERGENCE |
| E6, E7 | OTHER |
| UNCERTAIN, NOT_A_MODEL_FAILURE | loại khỏi κ (báo cáo riêng) |

Họ tự động REASONING_CAPACITY và REASONING_OR_KNOWLEDGE được gộp với REASONING/KNOWLEDGE khi so sánh. Bảng gộp được đăng ký trong prereg.

## 3. Các cột cần điền (file CSV xuất từ viewer)

`annotator, sample_id, item_validity, required_evidence, evidence_check, primary_failure, e2e3_scope (TEXT|VISUAL|-), secondary_failure, uncertain_reason, minimal_intervention, confidence, evidence_quote, notes, minutes_spent`

## 4. Ví dụ ngắn

- **E1-V (HIGH):** Biểu đồ cột ghi 2015 = 3,8 triệu tấn. Model viết *"năm 2015 khoảng 8,3 triệu tấn"* → `[V] MISREAD`. `evidence_quote` = đúng câu đó. Can thiệp tối thiểu: `ZOOM_CROP`.
- **E4 (MEDIUM):** Biểu đồ kết hợp cột + đường, hai trục tung. Model đọc đúng các số nhưng gán giá trị của đường (trục phải, %) cho cột (trục trái, nghìn tấn) → `MISINTERP` → E4. Can thiệp: `DESCRIPTION`.
- **EK (HIGH):** Biển báo P.123a (cấm rẽ trái). Model mô tả đúng hình biển ("mũi tên rẽ trái bị gạch chéo") nhưng nói đó là "cấm quay đầu" → biết đúng hình, sai **luật/ý nghĩa** → `WRONG_KNOWLEDGE` → EK. Can thiệp: `KNOWLEDGE_HINT`.
- **Ranh giới E4/EK:** E4 = hiểu sai **quan hệ trong chính bằng chứng** (trục, chú thích, chiều, đơn vị). EK = thiếu **kiến thức ngoài ảnh** (luật, công thức, định nghĩa).
- **E8 (HIGH):** 12.005 token, model thử ba quy luật dãy số, lặp lại, rồi chốt `{B}` không có chứng minh. Mọi dữ kiện `[V]` đã đọc đúng ở đầu → E8, can thiệp `MORE_BUDGET` hoặc `REASONING_SCAFFOLD`.
