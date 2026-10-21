# Việc cần làm để hoàn thiện khóa luận (cập nhật 19/10/2026)

Mở tệp này trong VS Code: bấm vào đường dẫn để mở đúng tệp (có số dòng thì nhảy thẳng tới dòng đó).
Sau khi sửa tệp `.tex`, biên dịch lại bằng lệnh ở cuối tệp.

## A. Bắt buộc trước khi nộp

| # | Việc | Mở tệp này | Làm gì | Thời gian |
|---|---|---|---|---|
| 1 | Viết lời cảm ơn | [content/loi_cam_on.tex](content/loi_cam_on.tex#L8) | Xóa dòng `\todo{...}`, tự viết lời cảm ơn TS. Nguyễn Việt Hà, ThS. Nguyễn Thị Thùy Linh, Khoa/Viện, gia đình, bạn gán nhãn. **Không dùng AI.** | 20 phút |
| 2 | Điền tổng chi phí | [content/chuong5.tex](content/chuong5.tex#L15) | Thay `\todo{...}` bằng tổng USD. Gemini: **$9,54** theo [spend_ledger.jsonl](../results/thesis/spend_ledger.jsonl). Cộng thêm tiền thuê GPU: xem trang Billing trên vast.ai. | 10 phút |
| 3 | Khai báo mức độ dùng AI | [content/phu_luc.tex](content/phu_luc.tex#L16) | Viết trung thực: chương nào bạn tự viết lại, chương nào chỉ sửa nhẹ, bạn đã kiểm tra những gì. | 30 phút |
| 4 | Viết lại theo giọng văn của bạn | [chuong1.tex](content/chuong1.tex) · [chuong2.tex](content/chuong2.tex) · [chuong6.tex](content/chuong6.tex) | Đọc từng đoạn, diễn đạt lại bằng lời của mình. Giữ nguyên số liệu và `\cite`. | 1–2 ngày |
| 5 | Kiểm tra bìa | [content/cover.tex](content/cover.tex#L31) · [content/cover2.tex](content/cover2.tex#L31) | Kiểm tra ngành ("Trí tuệ nhân tạo"). Nếu trường yêu cầu mã sinh viên: tài liệu handoff ghi **23020421**, xác nhận rồi báo mình điền. | 5 phút |
| 6 | Hỏi Khoa về quy định dùng AI | [GHI_CHU_BAN_NHAP.md](GHI_CHU_BAN_NHAP.md) (mục "Đạo văn và sử dụng AI") | Hỏi Khoa hoặc giảng viên hướng dẫn về quy định dùng AI và ngưỡng kiểm tra trùng lặp. | 1 email |
| 7 | Đọc lại toàn bộ bản PDF | [main.pdf](main.pdf) · [slides/slides.pdf](slides/slides.pdf) | Đánh dấu chỗ sai hoặc khó hiểu, gửi mình số trang. | 2–3 giờ |
| 8 | Rút gọn slide để bảo vệ | [slides/slides.tex](slides/slides.tex) | Báo mình thời lượng trình bày (ví dụ 15 phút). Mình sẽ chọn khoảng 20 slide chính, phần còn lại chuyển vào phụ lục. | báo mình |

## B. Gán nhãn (nên làm, xóa được hạn chế lớn nhất của khóa luận)

| # | Việc | Mở tệp này | Làm gì | Thời gian |
|---|---|---|---|---|
| 9 | Gửi gói gán nhãn cho bạn cùng lớp | [handoff/for_classmate_annotation.zip](../../handoff/for_classmate_annotation.zip) · hướng dẫn: [HUONG_DAN.md](../../handoff/classmate/HUONG_DAN.md) | Gửi zip cho một bạn **chưa xem nhãn của mình**. Bạn ấy gán 30 câu độc lập rồi gửi lại tệp CSV. | bạn ấy mất 2–3 giờ |
| 10 | Nhận CSV và tính κ | Lưu CSV vào [diagnosis/annotations_v2/exports/](../diagnosis/annotations_v2/exports/) | Báo mình. Mình sẽ tính κ và điền vào [chuong3.tex](content/chuong3.tex#L112) cùng Chương 6. | 10 phút |
| 11 | (Tùy chọn) Gán lại 30 câu để đo độ ổn định | [annotator.html](../diagnosis/annotations_v2/annotator.html) · danh sách câu: [manifest.csv](../diagnosis/annotations_v2/manifest.csv) (cột `reannotation`) | Dùng tên người gán `quyen_r2`, xuất CSV vào `exports/`. Lưu ý: bạn đã thấy nhãn đề xuất, nên đây chỉ đo độ ổn định của chính bạn. | 1,5 giờ |

## C. Tùy chọn

| # | Việc | Mở tệp này | Làm gì | Thời gian |
|---|---|---|---|---|
| 12 | Đường dẫn GitHub | [content/phu_luc.tex](content/phu_luc.tex#L24) | Nếu công khai mã: điền URL. Trước khi công khai, báo mình quét khóa bí mật. | 5 phút |
| 13 | Tên ViEGA | [content/thuat_ngu.tex](content/thuat_ngu.tex) · [content/chuong4.tex](content/chuong4.tex) | Giữ ViEGA như tên dự án, hay đổi nghĩa viết tắt (vì tác tử không còn "tìm bằng chứng")? Báo mình quyết định. | quyết định |
| 14 | Hội nghị của bài BlindTest | [refs.bib](refs.bib) (mục `rahmanzadehgervi2024vision`) | Đang ghi là bản arXiv vì chưa xác nhận được hội nghị. Nếu biết bài đã đăng ở đâu, sửa lại. | 5 phút |
| 15 | ~~Chạy bổ sung 3 can thiệp chưa chạy~~ **Đã xong 19/10** | Kết quả: [interventions_i134.md](../results/thesis/tables/viega/interventions_i134.md) · đã cập nhật Chương 3, 5, 6, tóm tắt, slide | Không còn việc. | – |
| 16 | Commit lên git | thư mục [ViEGA/](../) | Báo "commit" là mình làm. Chưa đẩy lên GitHub nếu bạn chưa yêu cầu. | 1 phút |

## Đã xong (để tham khảo)

- Tên cán bộ hướng dẫn và đồng hướng dẫn: bìa phụ, lời cam đoan, slide.
- Bỏ mã chữ cái; tên gọi chuẩn ở [content/ky_hieu.tex](content/ky_hieu.tex).
- Ảnh ví dụ cho mọi slide có ví dụ; slide ý định ban đầu, chỗ thất bại, lý do đổi tên đề tài.
- Phần cấu tạo bộ dò (Mục 4.4) và các kết luận có dẫn chứng (39 tài liệu, đều đã đối chiếu trên arXiv).
- Chạy bổ sung Nhắc chốt đáp án, Tự đọc chữ, Tự phóng to (Kaggle, 19/10); kiểm định giả thuyết "khớp nhóm lỗi": không đạt.
- Đo gián tiếp tần suất kiến thức: [scripts/knowledge_freq_proxy.py](../scripts/knowledge_freq_proxy.py) → [knowledge_frequency_proxy.md](../results/thesis/tables/knowledge_frequency_proxy.md).

## Lệnh biên dịch

```bash
export PATH=~/.TinyTeX/bin/x86_64-linux:$PATH
cd /home/host/vmmu-thesis/ViEGA/thesis && latexmk -pdf main
cd slides && pdflatex slides.tex && pdflatex slides.tex
```
