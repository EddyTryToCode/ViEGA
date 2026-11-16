# Chi phí thời gian mỗi câu: tác tử so với self-consistency (12/11)

Cùng phần cứng Kaggle 2×T4, tập Dự trữ, Qwen3-VL-8B-Thinking: sinh 697 lời giải trong 9.78 giờ (llama.cpp Q4_K_M, 2 khe song song) = 50.5 giây/câu; đọc lại trạng thái 690 câu trong 148 phút (transformers fp16) = 12.9 giây/câu, tức 26% một lần giải.

| Cách | Giây/câu (2×T4) | So với một lời giải |
|---|---|---|
| Một lời giải (không tự đánh giá) | 50 | ×1.00 |
| Tác tử 1.0: một lời giải + một lượt đọc | 63 | ×1.26 |
| Self-consistency, 2 lời giải | 101 | ×2.00 |
| Self-consistency, 3 lời giải | 151 | ×3.00 |
| Self-consistency, 5 lời giải | 252 | ×5.00 |

Tham chiếu: lời giải phần Chấm trên Modal L4 (4 khe) = 31.3 giây/câu cho mỗi GPU.
