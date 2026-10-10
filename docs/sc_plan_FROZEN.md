# Tự nhất quán 5 lời giải trên MMMU-Pro (ĐĂNG KÝ TRƯỚC, 10/10/2026)

Đóng băng bằng commit chứa file này và `scripts/analyze_sc.py`, trước khi chạy.
Chấm một lần: `python scripts/analyze_sc.py` → `results/thesis/tables/viega/sc.md`.

## Thiết kế
- **Model:** Qwen3-VL-8B-Thinking Q4_K_M (cùng file với run chính), llama.cpp b11053, Kaggle T4×2.
- **Lấy mẫu:** 4 lời giải ngẫu nhiên SC1–SC4 (T = 0,6, top_p = 0,95, seed 3407 + k, cùng `SC_OVERRIDES` như E6), cộng lời giải greedy
  đã có (E4/thinking/C0) → 5 đáp án mỗi câu.
- **Câu hỏi:** các câu đầu tiên của tập `LM` (400 câu ngẫu nhiên thuộc tập giữ lại), theo khối 40 câu (SC_K1, SC_K2, …).
  Mỗi khối chạy đủ SC1–SC4 rồi mới sang khối sau. Chỉ khối có **đủ 4 mẫu cho mọi câu** mới được chấm.
  Dự kiến khoảng 120–160 câu (giới hạn quota Kaggle).
- **Điểm rủi ro của tự nhất quán:**
  - 1 − (số phiếu cho đáp án đa số / 5);
  - entropy của phân phối 5 đáp án (Kuhn et al. 2023 rút gọn cho trắc nghiệm).
  Bỏ phiếu: đa số trong 5; nếu hòa thì lấy đáp án greedy.

## Giả thuyết (Holm trên H3, H4)
| | Đạt nếu |
|---|---|
| **H3** (không thua) | max(AUROC probe@end, AUROC p_after) − AUROC(đồng thuận 5 lời giải): cận dưới CI 95 % bootstrap > −0,03 |
| **H4** | độ chính xác bỏ phiếu 5 > greedy, McNemar chính xác một phía p < 0,05 |

- probe@end và p_after lấy đúng điểm đã chấm ngày 09/10 (bộ dò tập học chính, `p_after` đóng băng), không học lại.
- **Mô tả:** entropy đáp án; chi phí token (×5); bỏ phiếu chỉ trên câu rủi ro cao theo bộ dò.

**Công suất:** n ≈ 120–160. H4 cần khoảng ≥ 10 điểm chênh mới có ý nghĩa ở cỡ mẫu này.
Trượt sẽ báo cáo là "không xác nhận được ở n này".
