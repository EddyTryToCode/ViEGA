# Kế hoạch đổi góc nhìn và giám khảo khác họ (02/11/2026)

Viết trước khi có câu trả lời nào của hai công cụ. Theo `docs/benchmark_02_11.md`: cùng bộ chia, cùng thước đo. Test đã chấm một lần cho hai giả thuyết cũ (`benchmark_02_11_lock.md`). Hai công cụ dưới đây chưa từng chạy trên Test, nhưng tổng hợp nhãn Test đã được xem, nên kết quả Test ở đây báo là **đăng ký mới sau khi đã mở Test**.

## Hai công cụ, không gọi mô hình thương mại
1. **Đổi góc nhìn.** PaddleOCR-VL (khác họ với Qwen) đọc ảnh đề. Qwen giải lại với văn bản OCR đặt trước câu lệnh, vẫn có ảnh, lấy mẫu như lần sinh lời giải Test. Tín hiệu: đáp án có đổi không.
2. **Giám khảo khác họ.** Gemma 4 12B giải độc lập cùng ảnh, cùng câu lệnh. Tín hiệu: đáp án có khác Qwen không.

Đối chứng: chạy lại y nguyên trên các câu Val đã có lần chạy thứ hai.

## Cổng OCR, không dùng nhãn
Trên 97 câu Train + Val có chữ do người chép: chọn bản PaddleOCR-VL có độ phủ số và ký tự cao hơn. Dừng hướng đổi góc nhìn nếu độ phủ số trung vị dưới 0,70.

## Tiêu chí trên Val (506 câu, MMMU-Pro 300, VMMU 206), chốt trước
Bộ gộp hồi quy logistic trên logit tác tử một lượt đọc (học trên Train) và tín hiệu, 5 phần theo đề trong Val.
- **Giữ công cụ nếu:** AUROC gộp tăng ít nhất +0,02, KTC 95% trên 0, lấy mẫu lại theo đề, và hiệu ở mỗi bộ đề không dưới −0,01.
- Không đạt thì không chạy công cụ đó trên Test.
- Báo kèm: AURC, NLL, độ chính xác nếu chuyển câu sang công cụ, Qwen một mình, Gemma một mình, Gemini một mình trên cùng các câu.

## Trên Test, chỉ cho công cụ đạt
- Bộ gộp học trên toàn bộ Val, khóa bằng sha256 trước khi chạy Test.
- Thứ tự chạy: câu bất định nhất theo điểm tác tử đã lưu, để nếu hết tiền thì phần đã chạy chính là chính sách ngân sách. Câu chưa chạy giữ điểm tác tử.
- **Chính:** AURC của tác tử có công cụ thấp hơn tác tử một lượt đọc, gộp VMMU và EXAMS-V, p một phía 4000 lần lấy mẫu lại theo đề, Holm theo số công cụ đạt.
- **Phụ:** AUROC từng bộ đề; độ chính xác khi chuyển 30, 50% câu sang công cụ; bảng Qwen, Gemma, Gemini (Gemini chỉ có trên VMMU).

## Tài nguyên
Vast trước vì rẻ nhất, Modal khi Vast không đủ, Kaggle cho phần chạy được miễn phí. Khóa Gemini và các khóa khác không đưa lên máy thuê. Gemini không được gọi trong kế hoạch này.
