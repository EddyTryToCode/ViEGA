# Phụ lục kế hoạch đổi góc nhìn (02/11/2026, 08:20)

Ghi khi chưa tính bất kỳ tín hiệu hoặc độ chính xác nào của công cụ; mới chỉ xem số token.

1. **Trần token 8.192 cho lượt đổi góc nhìn**, thay vì 16.384 của lần sinh lời giải gốc, để đủ ngân sách phủ Val và Test. Trung bình 4.800 token do một đuôi rất dài (trung vị khoảng 2.000), và độ dài này giống hệt lần chạy gốc trên cùng câu, không phải do văn bản OCR. Câu đã chạy trước khi đặt trần được xử lý như nhau: `completion_tokens` > 8.192 hoặc không có đáp án thì **tính là khác đáp án**, vì mô hình không chốt được trong ngân sách.
2. **OCR:** PaddleOCR-VL-1.6 bản GGUF. Trên 97 câu có chữ của người: số trung vị 1,000, từ 0,968, ký tự 0,915, đạt cổng 0,70. Làm sạch một luật cho mọi ảnh: bỏ dòng lặp, cắt ở 4.000 ký tự.
3. **Chạy lại đề tiếng Việt và câu lệnh giữ nguyên** như lần sinh lời giải; đầu văn bản dùng đúng câu dẫn của lượt "Tự đọc chữ" trước đây.
