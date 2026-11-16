# Khóa giám khảo khác họ trước khi chạy Test (02/11/2026)

Theo `docs/view_02_11_plan.md`. **Đổi góc nhìn không đạt** (+0,007 [−0,006; +0,020], 504 câu Val) nên không chạy Test.

**Giám khảo khác họ (Gemma 4 12B Q4_K_M) đạt tiêu chí nhưng trên mẫu nhỏ hơn dự định:** hết credit Vast ở 139/506 câu Val theo thứ tự xáo ngẫu nhiên (MMMU-Pro 85, VMMU 54). Tác tử 0,785 lên 0,856, hiệu +0,071 [+0,017; +0,126]; MMMU-Pro +0,034; VMMU +0,135. Vì mẫu nhỏ, số Val này không dùng để kết luận. Tiền còn lại dùng cho Test thay vì Val.

Đã kiểm tra rò rỉ đáp án: không có. 48/139 câu Gemma không chốt được trong 8.192 token.

## Cố định
- Đáp án: chạy với temperature 0,6, top_p 0,95, trần 8.192 token, cùng ảnh và câu lệnh, thứ tự câu bất định nhất trước theo điểm tác tử đã lưu. Hết ngân sách thì dừng.
- Tín hiệu: 1 nếu Gemma khác đáp án Qwen hoặc không chốt được, 0 nếu trùng.
- Bộ gộp: hồi quy logistic C=1 trên logit tác tử và tín hiệu, học trên các câu Val đã có. Câu Test chưa chạy giữ xác suất tác tử.

## Giả thuyết chính (một, mức 0,05)
AURC của tác tử có giám khảo thấp hơn tác tử một lượt đọc, gộp VMMU và EXAMS-V, trên mọi câu của hai bộ, p một phía, 4000 lần lấy mẫu lại theo đề.

## Phụ
AUROC từng bộ đề; trên các câu đã chạy: độ chính xác của Qwen, của Gemma, của Gemini (chỉ VMMU), và của luật cố định "đổi sang đáp án Gemma khi Gemma chốt được và khác Qwen"; tỉ lệ không chốt được.

## Giới hạn đã biết
Nhãn Test đã mở ở mức tổng hợp cho hai giả thuyết cũ. Đây là đăng ký mới. Bộ gộp học trên ít câu. Phần đã chạy là nhóm bất định, nên số trên "các câu đã chạy" không đại diện cho cả bộ.

## Phụ lục, trước khi chấm
Dừng ở 200 câu theo yêu cầu của tác giả. Lấy đúng 200 câu đầu theo thứ tự cố định, không lấy câu xong sớm hơn ngoài thứ tự, để không thiên về câu ngắn. Do đó phần phụ chỉ nói về nhóm 200 câu bất định nhất.
