# Khoảng chênh độ chính xác chạy thật lần 2 − phát lại: phân rã (KHÁM PHÁ, không đăng ký trước)

Tổng: chạy thật 0.669, phát lại 0.693, hiệu -0.024. Đóng góp = (số câu nhóm / 1.126) × hiệu trong nhóm; KTC 95% bootstrap ghép cặp theo câu.

| Nhóm câu | Số câu | Chạy thật | Phát lại | Hiệu trong nhóm [KTC 95%] | p | Đóng góp vào tổng |
|---|---|---|---|---|---|---|
| Cả hai giữ Qwen: lời giải mới (L4, seed 3411) vs lời giải E11 cắt cùng ngân sách | 785 | 0.638 | 0.669 | -0.031 [-0.055; -0.008] | 0.014 | -0.021 |
| Cả hai gọi Gemini: Gemini thật vs câu trả lời đã lưu | 277 | 0.736 | 0.762 | -0.025 [-0.061; +0.007] | 0.188 | -0.006 |
| Quyết định khác nhau (tự kiểm sau khi trả lời phụ thuộc lời giải) | 64 | 0.750 | 0.688 | +0.062 [-0.079; +0.204] | 0.442 | +0.004 |

Gemini, 277 câu cả hai gọi: trùng đáp án đã lưu 84.5%; thật đúng/đã lưu sai 9, thật sai/đã lưu đúng 16.

## Lời giải mới so với lời giải E11 (mọi câu tác tử có nghĩ, cùng ngân sách b)

916 câu có nghĩ (ngân sách b > 0, phát lại có cùng b vì kế hoạch lập trước khi nghĩ). Không chọn lọc theo kết quả.

| | Chạy thật lần 2 | E11 cắt ở b | Hiệu [KTC 95%] | p |
|---|---|---|---|---|
| Xong trong ngân sách b | 0.910 | 0.906 | +0.004 [-0.011; +0.021] | 0.645 |
| Xong và đúng | 0.576 | 0.593 | -0.016 [-0.040; +0.008] | 0.205 |
| Token khi cả hai xong (803 câu) | 1824 | 1794 | +30 [-66; +128] | 0.547 |
| Đúng khi cả hai xong | 0.631 | 0.660 | -0.029 [-0.054; -0.006] | 0.013 |

## Đối chiếu giữa các lần lấy mẫu (câu chung với lần 1)

284 câu mà cả hai lần chạy thật đều nghĩ; mỗi lời giải chấm 'xong trong m token và đúng', m = ngân sách nhỏ hơn của hai lần.

| So sánh | Lần A | Lần B | Hiệu [KTC 95%] | p |
|---|---|---|---|---|
| Lần 1 (T4, seed 3410) − E11 (T4, seed 3408) | 0.662 | 0.662 | +0.000 [-0.042; +0.046] | 1.000 |
| Lần 2 (L4, seed 3411) − E11 | 0.641 | 0.662 | -0.021 [-0.063; +0.021] | 0.379 |
| Lần 2 − lần 1 | 0.641 | 0.662 | -0.021 [-0.056; +0.018] | 0.291 |
