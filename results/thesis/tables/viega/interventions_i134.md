# Can thiệp I1, I3, I4 trên tập Phát triển (chạy 19/10, Kaggle 2×T4, cùng cấu hình E2)

Câu sai của lần chạy gốc: 65; loại do đáp án chuẩn sai/mơ hồ/không hợp lệ: 5.

## Hồi phục trên câu sai, so với chạy lại (McNemar chính xác)

| Can thiệp | n | Đúng sau can thiệp | Chạy lại | +/− so với chạy lại | p |
|---|---|---|---|---|---|
| I1 | 65 | 11 (16,9%) | 10 (15,4%) | +6/−5 | 1.00 |
| I2 | 65 | 17 (26,2%) | 10 (15,4%) | +12/−5 | 0.14 |
| I3 | 65 | 20 (30,8%) | 10 (15,4%) | +15/−5 | 0.04 |
| I4 | 65 | 19 (29,2%) | 10 (15,4%) | +14/−5 | 0.06 |
| I5 | 65 | 19 (29,2%) | 10 (15,4%) | +16/−7 | 0.09 |

## Gây hại trên câu vốn đúng (40 câu, cùng mẫu cố định)

| Can thiệp | n | Còn đúng | Chạy lại còn đúng |
|---|---|---|---|
| I3 | 40 | 36 (90,0%) | 34/40 (85,0%) |
| I4 | 40 | 34 (85,0%) | 34/40 (85,0%) |
| I5 | 145 | 112 (77,2%) | 123/145 (84,8%) |

## Họ lỗi của 65 câu sai (quy tắc đăng ký trước)

| Họ | n |
|---|---|
| REASONING_OR_KNOWLEDGE | 25 |
| INTEGRATION | 15 |
| VISUAL_EVIDENCE | 15 |
| UNSTABLE | 10 |

## H2: can thiệp khớp họ lỗi

| Phân tích | Câu | Hồi phục khớp | Hồi phục không khớp | Δ [95% CI] | Đạt? |
|---|---|---|---|---|---|
| Chính (loại GT sai), {I2,I3,I4,I5} | 30 | 11/30 (36,7%) | 29/90 (32,2%) | +0.044 [-0.100; +0.200] | không |
| Độ nhạy: mọi câu | 30 | 11/30 (36,7%) | 29/90 (32,2%) | +0.044 [-0.100; +0.200] | không |
| Độ nhạy: không có I5 | 30 | 11/30 (36,7%) | 18/60 (30,0%) | +0.067 [-0.117; +0.250] | không |

## H2b: Khung lập luận (I2) so với chạy lại (I0) và nhắc chốt đáp án (I1)

| So sánh | n | I2 | Đối chứng | +/− | p | p Holm |
|---|---|---|---|---|---|---|
| I2_vs_I0 (chính) | 60 | 28,3% | 16,7% | +12/−5 | 0.14 | 0.29 |
| I2_vs_I1 (chính) | 60 | 28,3% | 18,3% | +9/−3 | 0.15 | 0.29 |
| I2_vs_I0 (mọi câu) | 65 | 26,2% | 15,4% | +12/−5 | 0.14 | 0.29 |
| I2_vs_I1 (mọi câu) | 65 | 26,2% | 16,9% | +9/−3 | 0.15 | 0.29 |
