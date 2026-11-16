# Khóa trước khi chấm Test (02/11/2026)

Ghi trước khi đọc nhãn Test bằng mã chấm. Theo `docs/benchmark_02_11.md`. Mọi lựa chọn dưới đây lấy từ Train và Val.

## Trước khi khóa đã nhìn gì ở Test
Không tính độ chính xác hay điểm nào trên Test. Chỉ kiểm tra toàn vẹn: số câu, số lời giải cắt cụt, phân bố chữ đáp án chuẩn và đáp án mô hình, và đếm 2 chiều chênh giữa bộ chấm với phép so chuỗi không phân biệt hoa thường (0 và 1 câu). Bộ chấm giữ nguyên, kể cả câu lệch đó.

## Lựa chọn
- **Lớp:** Dò-trước lớp 24, Dò-sau lớp 24. Theo luật định trước, tính trên Train. Lớp 16 đã đăng ký báo cùng bảng để so.
- **Tác tử nội bộ, không đọc lại:** Dò-trước, entropy, chữ của lời giải.
- **Tác tử nội bộ, một lượt đọc (bản chính):** thêm Dò-sau và tự chấm kèm lời giải (mã "1 = đúng").
- **Bộ gộp:** hồi quy logistic C=1, học trên điểm dự đoán chéo theo đề của Train + Val. Không thêm bước hiệu chỉnh; bộ gộp cho xác suất trực tiếp.
- **Bộ dò:** hồi quy logistic C=0,001 trên 4096 chiều, học trên Train + Val, thêm Cạn ngân sách và lần chạy thứ hai ở phần Train như lúc chọn trên Val.
- **Khiên:** Gemini đã lưu, có trên VMMU và MMMU-Pro. EXAMS-V chưa có câu trả lời Gemini, nên không có khiên trên bộ đó.

## Đã bỏ dựa trên Val
- Giám khảo Granite: thêm +0,001 AUROC.
- Người gác cổng 2B, 4B: cận dưới −0,069 và −0,044 trên MMMU-Pro, dưới mức −0,03.
- Hệ số theo bộ đề, cây quyết định: không hơn.
- Trung bình token lời giải, bộ dò chú ý: thêm vào tác tử không hơn trên 147 câu Val VMMU (AUROC +0,003 và +0,001). Chỉ có Val VMMU nên không kết luận cho tiếng Anh.

## Giả thuyết chính (Holm cho 2, mức 0,05, p một phía lấy mẫu lại theo đề, 4000 lần)
1. AURC của tác tử một lượt đọc thấp hơn Dò-sau lớp 24, gộp VMMU và EXAMS-V.
2. Ở ngân sách 30%, chọn câu kiểm theo độ bất định có NLL thấp hơn chọn ngẫu nhiên cùng ngân sách, trên VMMU.

## Phụ, báo cáo không điều chỉnh
Từng bộ đề; MMMU-Pro (không sạch, chỉ có các công cụ không cần tự chấm); ngân sách 10, 50%; chuyển câu sang Gemini; tác tử theo bước đọc lại 30, 50%; bảo đảm mức sai 10, 15, 20, 30% với ngưỡng Clopper-Pearson từ điểm chéo trên dữ liệu phát triển.

## Giới hạn đã biết trước khi chấm
- Train và Val có cả lời giải tham lam và lấy mẫu; Test chỉ lấy mẫu.
- Mã hóa điểm Val của giả thuyết 1 đã không đạt (p Holm 0,083), nên giả thuyết 1 có thể không đạt trên Test.
- Không đổi lựa chọn nào sau khi xem kết quả. Mọi phân tích thêm sau đó ghi là khám phá.
