# Bộ chuẩn của khóa luận (02/11/2026)

Tên đề tài: *Nghiên cứu chẩn đoán lỗi và xây dựng tác tử tự đánh giá độ tin cậy cho mô hình suy luận đa phương thức trên đề thi tiếng Việt và tiếng Anh.*

Từ thời điểm này, mọi phương pháp chỉ được so sánh theo đúng tài liệu này. Số từ các thăm dò trước (mỗi lần một nhóm câu khác nhau) không dùng để kết luận. Tài liệu thay các thí nghiệm 4, 5 của `plan_02_11.md`; thí nghiệm 1–3 vẫn cung cấp dữ liệu.

## 1. Chia dữ liệu
Bảng cố định: `results/thesis/sets/bench_02_11.json`, mã chia: `src/thesis/bench.py`. Một đề VMMU hoặc một câu MMMU-Pro không bao giờ nằm ở hai phần.

| Phần | Tiếng Anh | Tiếng Việt | Dùng để |
|---|---|---|---|
| **Train** | MMMU-Pro 930 câu | VMMU 436 câu | Học bộ dò, học bộ gộp |
| **Val** | MMMU-Pro 300 câu | VMMU 206 câu | Chọn lớp, chọn công cụ, hiệu chỉnh, chọn ngân sách |
| **Test** | EXAMS-V 500 câu, chưa từng dùng; MMMU-Pro 500 câu (phụ, xem dưới) | VMMU 417 câu, chưa từng có lời giải | Chấm một lần, sau khi khóa mọi thứ |

- **VMMU:** chia theo đề: 40% số đề vào Test, 24% vào Val, 36% vào Train. 1.038 câu đã dùng nhưng thuộc đề của Test bị bỏ, không học cũng không báo. Bộ Cạn ngân sách chỉ học, vì đã chọn lọc theo lỗi. Bộ Câu sai không dùng.
- **MMMU-Pro Test là phụ:** các câu này đã từng tham gia thăm dò trước đây, nên không phải tập sạch. Nó giữ để so với các chương trước. Kết luận chính dựa trên hai tập sạch: VMMU và EXAMS-V.
- **EXAMS-V:** đề thi thật, câu hỏi in trong ảnh như VMMU. Lấy mọi câu `image_text` (175) rồi câu `text` đều theo môn, đến 500 câu: Hóa 180, Lý 169, Khoa học 104, Sinh 47. Không phần nào của EXAMS-V từng được dùng.
- **Câu lệnh:** giống hệt nhau trên mọi bộ đề, cùng tiếng Việt, giống các lần trước.
- **Lời giải:** Test sinh bằng cùng llama.cpp, mô hình và tham số lấy mẫu với lần trước. Train và Val có cả lời giải tham lam và lấy mẫu; điều này được ghi rõ khi so.

## 2. Thước đo, cùng một bảng cho mọi phương pháp
Nhãn là "Qwen trả lời sai". Điểm rủi ro càng cao càng dễ sai.

| Thước đo | Ý nghĩa |
|---|---|
| AUROC | Phân biệt câu sai với câu đúng |
| AURC | Rủi ro trung bình khi trả lời lần lượt từ câu tự tin nhất; càng thấp càng tốt |
| Độ chính xác khi giữ 50, 70, 90% câu | Ý nghĩa thực tế của độ tự tin |
| ECE, NLL, Brier | Xác suất có đúng thực tế không (khi phương pháp trả ra xác suất) |
| Chi phí mỗi câu | Token, lượt đọc lại, lượt gọi ngoài |

Khoảng tin cậy 95% lấy mẫu lại theo đề (hoặc theo câu với bộ không có đề). Mọi so sánh trên đúng cùng các câu.

## 3. Phương pháp trên bảng chuẩn
- **Mốc từ các công bố:** số token; entropy kiểu DeepConf; tự chấm P(True) kèm lời giải; đồng thuận với lần chạy thứ hai (chỉ trên phần có sẵn, ghi rõ).
- **Bộ dò của khóa luận:** Dò-trước, Dò-sau, ở lớp đã chọn trên Train.
- **Công cụ mới:** chữ của lời giải; giám khảo độc lập; người gác cổng nhẹ.
- **Tác tử:** bản nội bộ (chỉ công cụ không gọi ngoài) và bản có khiên Gemini ở ngân sách 10, 30, 50%.

## 4. Quy trình
1. Học mọi bộ dò và bộ gộp trên Train; phần xếp chồng dùng dự đoán chéo theo đề bên trong Train.
2. Trên Val: chọn lớp, giữ hoặc bỏ từng công cụ, hiệu chỉnh xác suất của tác tử, chọn ngưỡng.
3. Khóa bằng sha256 (`docs/benchmark_02_11_lock.md`). Học lại trên Train + Val.
4. Chấm Test một lần: `score_benchmark_02_11.py --test`.

**Tiêu chí giữ công cụ, trên Val:** bộ gộp có công cụ tốt hơn bộ gộp không có công cụ ở NLL hoặc AURC, khoảng tin cậy không chứa 0, không kém rõ ở ngôn ngữ nào. Công cụ có chi phí phải đáng chi phí đó.

**Giả thuyết chính trên Test**, Holm cho 2:
1. **Tác tử nội bộ hơn công cụ đơn tốt nhất trên Val**, theo AURC, gộp hai tập sạch.
2. **Tác tử chọn câu kiểm theo độ bất định hơn chọn ngẫu nhiên cùng ngân sách**, theo NLL, trên VMMU (Gemini đã lưu).
