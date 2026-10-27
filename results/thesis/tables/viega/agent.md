# Tác tử ViEGA (bản cuối) — phát lại có kiểm soát trên lời giải lấy mẫu (khám phá)

Mỗi tập thử: bộ nhớ chỉ gồm các lời giải lấy mẫu **khác** (không có câu nào của tập thử), giá (V, R) hiệu chỉnh lại chỉ trên bộ nhớ đó bằng cùng luật (bỏ-một-ra, 25% ± 2 điểm lượt gọi, không kém hạn token, ít token nhất). Đối chứng chọn ngưỡng trên chính tập thử (có lợi cho đối chứng). Token tính theo phần trăm token của nghĩ hết; KTC 95% bootstrap 2.000 lần theo câu.

| Tập thử | Chính sách | Độ chính xác | Token | Lượt gọi Gemini |
|---|---|---|---|---|
| MMMU-Pro (930) | Nghĩ hết | 0.581 | 100% | 0% |
| MMMU-Pro (930) | Gemini mọi câu | 0.819 | 0% | 100% |
| MMMU-Pro (930) | Hạn token cùng lượt gọi (X' = 6474) | 0.658 | 75.3% | 21.8% |
| MMMU-Pro (930) | ViEGA-Kết hợp(6.000) | 0.665 | 57.9% | 25.3% |
| MMMU-Pro (930) | ViEGA-Kết hợp cùng lượt gọi (X = 7539) | 0.658 | 63.5% | 21.8% |
| MMMU-Pro (930) | **Tác tử ViEGA** (V = 16000, R = 12000) | 0.654 | 63.0% | 21.8% |
| MMMU-Pro (930) | Hiệu tác tử − hạn token cùng lượt gọi | -0.004 [-0.014; +0.006] | -12.3% [-16.1%; -7.6%] | |

MMMU-Pro (930): ở 41 cặp giá cho số lượt gọi trong (0; 100%), tác tử dùng ít token hơn hạn token cùng lượt gọi ở 32 cặp; độ chính xác chênh từ -0.006 đến +0.024. Kết hợp cùng lượt gọi: token chênh từ -25.1% đến -0.3%; tác tử ít token hơn Kết hợp ở 23/41 cặp.

Ngân sách tác tử chọn: 0: 70, 1000: 1, 2000: 62, 6000: 50, 7000: 77, 8000: 3, 9000: 5, 10000: 1, 11000: 35, 12000: 626.

| VMMU Kiểm tra (196) | Nghĩ hết | 0.638 | 100% | 0% |
| VMMU Kiểm tra (196) | Gemini mọi câu | 0.934 | 0% | 100% |
| VMMU Kiểm tra (196) | Hạn token cùng lượt gọi (X' = 5032) | 0.806 | 60.1% | 34.7% |
| VMMU Kiểm tra (196) | ViEGA-Kết hợp(6.000) | 0.811 | 54.1% | 31.6% |
| VMMU Kiểm tra (196) | ViEGA-Kết hợp cùng lượt gọi (X = 5153) | 0.806 | 49.9% | 34.7% |
| VMMU Kiểm tra (196) | **Tác tử ViEGA** (V = 32000, R = 16000) | 0.837 | 36.8% | 34.7% |
| VMMU Kiểm tra (196) | Hiệu tác tử − hạn token cùng lượt gọi | +0.031 [-0.005; +0.056] | -23.3% [-31.0%; -15.9%] | |

VMMU Kiểm tra (196): ở 42 cặp giá cho số lượt gọi trong (0; 100%), tác tử dùng ít token hơn hạn token cùng lượt gọi ở 34 cặp; độ chính xác chênh từ -0.010 đến +0.041. Kết hợp cùng lượt gọi: token chênh từ -24.1% đến -0.4%; tác tử ít token hơn Kết hợp ở 33/42 cặp.

Ngân sách tác tử chọn: 0: 55, 1000: 1, 3000: 1, 4000: 6, 5000: 34, 6000: 2, 8000: 23, 9000: 32, 11000: 13, 12000: 29.

## Tác tử tự dự báo kết quả của mình (bộ nhớ đầy đủ, bỏ-một-ra, giá đã đóng băng)

| Nguồn | Câu | Dự báo độ chính xác | Thực tế | Dự báo token/câu | Thực tế | Dự báo lượt gọi | Thực tế |
|---|---|---|---|---|---|---|---|
| E9 | 130 | 0.676 | 0.669 | 1952 | 1909 | 20.9% | 20.0% |
| E10 | 240 | 0.679 | 0.683 | 1994 | 2109 | 23.7% | 23.8% |
| E11-MMMU | 930 | 0.687 | 0.666 | 1858 | 1789 | 26.0% | 25.8% |
| E11-VMMU | 196 | 0.717 | 0.832 | 1808 | 1386 | 40.7% | 37.2% |

