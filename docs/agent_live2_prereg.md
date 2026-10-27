# Tác tử ViEGA chạy thật lần 2 — ĐĂNG KÝ TRƯỚC (26/10/2026)

Viết trước khi đọc trạng thái gốc và trước khi chạy. Chấm **một lần** bằng `scripts/analyze_agent_live2.py` →
`results/thesis/tables/viega/agent_live2.md`. Sửa đổi ghi thành phụ lục có ngày.

## Động cơ: gỡ ba hạn chế ghi sẵn của lần 1 (`agent_live_prereg.md`)
1. **Cảm biến riêng**: lần 1 đọc trạng thái bằng một bản NF4 riêng trên GPU 1 rồi hiệu chỉnh về thang fp16. Lần 2 đọc trạng thái
   từ **chính llama-server đang nghĩ** (bản vá `patches/llama-b11053-viega-hidden.patch`: máy chủ trả trạng thái các lớp
   6–32 của token cuối của đề, cùng lần prefill). Bộ dò học lại trên trạng thái gốc này (cùng công thức `build_agent.py`), nên
   không còn bước hiệu chỉnh cảm biến và không cần mô hình thứ hai.
   Đã kiểm trước (Qwen3-VL-2B f32, CPU): cos với trạng thái Hugging Face ≥ 0,999999 (chữ), 0,9991–0,9999 (ảnh); hai yêu cầu song
   song, tiền tố đã lưu đệm, không luồng đều đúng.
2. **Gemini đã lưu**: lần 2 gọi **Gemini 3.8 Flash thật** (cùng cấu hình `gemini_flash`, cùng đề C0 như `E4/gemini_flash`) từ máy
   cục bộ; khóa API không rời máy. Trần chi cứng 1,5 USD (xem ghi chú cuối) (`CostTracker`, sổ `gemini_spend.jsonl`).
3. **Câu đã dùng**: bộ nhớ và giá của lần 1 được chọn trên bộ nhớ có chứa lời giải cũ của chính các câu thi (câu đang thi bị loại
   khỏi bộ nhớ, nhưng giá thì không). Lần 2 **chia đôi chéo**: 1.126 câu E11 chia hai nhóm (seed 2031, trong từng bộ đề). Câu
   nhóm 0 do tác tử `fold0` trả lời: bộ nhớ của nó không có lời giải nào của câu nhóm 0, giá chọn trên bộ nhớ đó (và ngược lại).
   Bộ dò chỉ học trên 1.251 câu tập học (không có câu E11 nào). Số câu tăng từ 400 lên 1.126 (toàn bộ E11).
   Câu hỏi vẫn là câu E11 (lời giải mới, seed khác) — câu thật sự mới chỉ có vài chục (đề THPT 2026), không đủ cho kiểm định.

## Quy trình (thứ tự cố định)
1. **Đọc trạng thái gốc** (`scripts/extract_native.py`): mọi câu có trạng thái trước-khi-nghĩ đã lưu (2.747 câu cần: 1.251 câu
   học + 1.496 lời giải bộ nhớ), một yêu cầu prefill 1 token mỗi câu tới máy chủ đã vá.
2. **Dựng tác tử** (`scripts/build_agent_native.py`, viết và chạy khô 26/10 trên trạng thái fp16 thay thế: tái tạo đúng V = 4.000,
   R = 8.000 của bản đóng băng): bộ dò, lớp chọn bằng CV 5 phần trên 7 lớp; ba tác tử `fold0`, `fold1`, `full` (mô tả).
   **Luật giá** = luật của lần 1 (bỏ-một-ra; lượt gọi 25% ± 2 điểm; độ chính xác ≥ hạn token cùng lượt gọi; ít token nhất).
   **Dự phòng** (thêm vì phép thử khám phá 26/10 cho thấy luật chặt có thể không tìm được cặp nào trên bộ nhớ thu nhỏ):
   (b2) nới ±4 điểm, độ chính xác ≥ hạn token − 0,005, ít token nhất; (b3) trong ±4 điểm, cặp có (độ chính xác − hạn token)
   lớn nhất. Ghi bước đã dùng. Kết quả bước 2 đóng băng tại `results/thesis/viega/agent_native/` trước bước 3.
3. **Chạy thật** (`scripts/run_agent_live.py --sense server --cross-fit --gemini live`): Modal, 2 máy chủ (mỗi máy 1 GPU L4, 2 slot,
   cùng llama.cpp b11053, Q4_K_M + mmproj F16, KV f16, 18.432 token mỗi slot); điều phối, bộ dò và Gemini chạy trên máy cục bộ.
   Mỗi câu: (a) prefill 1 token → trạng thái → r_loop, r_wrong; (b) lập kế hoạch; (c) nghĩ với max_tokens = b (yêu cầu thứ hai
   dùng lại prefill từ bộ đệm của slot; ghi `timings.cache_n`); (d) tự kiểm; (e) Gemini thật nếu cần.
   Lấy mẫu nhiệt độ 0,6, top_p 0,95, top_k 40, **seed 3411**, ngân sách 12.000. Hàng đợi: cả 1.126 câu E11, trộn seed 2032.
   Không có hạn giờ cứng; dừng tay chỉ khi chi Modal vượt 20 USD (ghi lại nếu xảy ra; phân tích dùng mọi câu đã xong).

## Kiểm tra cảm biến (bước 2, trước khi chạy, mô tả + cổng mềm)
- **S1**: AUROC của bộ dò gốc trên 1.496 lời giải bộ nhớ không thấp hơn bộ dò fp16 quá 0,03 (cả r_loop và r_wrong). Không đạt
  → vẫn chạy, ghi là hạn chế.

## Đối chứng (như lần 1, trên lời giải E11 seed 3408 của cùng các câu đã xong)
- **Hạn token cùng lượt gọi**: m = số lượt gọi của tác tử chạy thật; X' = giá trị token lớn thứ m+1; câu có token > X' → Gemini
  (đúng/sai theo câu trả lời Gemini đã lưu). X' chọn trên chính dữ liệu kiểm tra, tính lại trong mỗi lần bootstrap.
- **Tác tử phát lại**: tác tử của đúng nhóm, cùng điểm tự đánh giá đọc lúc chạy thật, trên lời giải E11, Gemini đã lưu.

## Kiểm định (Holm cho 3; bootstrap 2.000 lần theo câu; gộp hai bộ đề)
- **H1**: token suy nghĩ trung bình mỗi câu của tác tử chạy thật **thấp hơn** Hạn token cùng lượt gọi (một phía, p Holm < 0,05)
  **và** độ chính xác (câu được chuyển chấm bằng câu trả lời Gemini **thật** lúc chạy) không kém quá 5 điểm (cận dưới KTC 95%
  của hiệu > −0,05).
- **H2**: tỉ số token chạy thật / phát lại trong [0,85; 1,15] (TOST, KTC 90%).
- **H3**: hiệu độ chính xác chạy thật − phát lại trong ±0,05 (TOST, KTC 90%).

## Mô tả
Theo bộ đề và theo nhóm: độ chính xác, token/câu, lượt gọi (chạy thật, phát lại, hạn token, nghĩ hết, Gemini mọi câu). Gemini thật
so với đã lưu trên các câu được chuyển (tỉ lệ đúng, tỉ lệ trùng đáp án), chi phí thật. AUROC của điểm tự đánh giá chạy thật với
kết quả lời giải chạy thật (câu có nghĩ). Tỉ lệ prefill dùng lại từ bộ đệm. Dự báo của tác tử so với thực tế. Thời gian mỗi câu.
Số câu lỗi. So với lần 1 trên 400 câu chung.

## Hạn chế ghi sẵn
Câu hỏi không mới (lời giải mới). GPU khác lần 1 (L4 thay T4; KV hợp nhất do bản vá) — lời giải là mẫu ngẫu nhiên nên điều này
không ảnh hưởng đến tính không chệch của đối chứng, nhưng số giây không so trực tiếp được với lần 1. Gemini thật có thể khác
câu trả lời đã lưu; đối chứng dùng câu đã lưu (cùng nguồn với bộ nhớ). Độ chính xác so với đối chứng có biên rộng vì lời giải độc lập.

## Ghi chú trước khi chạy (26/10, trước bước 2 và 3)
- Máy chủ Modal (L4, us-east) khởi động với bản vá: `kv_unified = true`, 2 slot dùng chung 36.864 token (lần 1: 18.432 mỗi slot;
  đề ~1–4 nghìn token + tối đa 16.384 token sinh nên không câu nào bị cắt khác đi). Truy cập chỉ bằng mã ngẫu nhiên (`--api-key`;
  không mã → 401).
- Kiểm tra bản vá trên chính mô hình 8B (6 câu VMMU, trước khi đọc toàn bộ): cos giữa trạng thái gốc llama.cpp Q4_K_M và trạng
  thái fp16 Hugging Face đã lưu = 0,996–0,997 (lớp 6), 0,990–0,992 (lớp 24), 0,971–0,974 (lớp 32).
- Chi phí Gemini thật đo trên 2 lượt gọi thử (không thuộc dữ liệu): ≈ 0,003 USD/lượt (cao hơn ước lượng 0,00034 trước đó) →
  trần 0,5 USD không đủ cho ~300 lượt gọi. **Người dùng duyệt trần cứng 1,5 USD (26/10)**; chạy với `--gemini-cap 1.5`.
- Bước 1 xong (2.781/2.781 câu, 0 lỗi, 96,5 phút). Bước 2 (`results/thesis/tables/viega/agent_native.md`): **S1 ĐẠT** — AUROC
  gốc/fp16: r_loop 0,904/0,905, r_wrong 0,697/0,716. Lớp chọn: r_loop 24, r_wrong 28. Giá theo luật chặt (bước 1) ở cả hai nhóm:
  fold0 V = 4.000, R = 8.000; fold1 V = 32.000, R = 16.000. Đóng băng: `results/thesis/agent_live2/agent_native.sha256`.
- (Trong lúc chạy, 26/10) 5 lượt gọi đầu tốn ≈ 0,0057 USD/lượt, có nguy cơ chạm trần 1,5 USD. Người dùng nâng trần (tài khoản Google AI
  Studio còn ≈ 200.000 đ) → **trần mới 5 USD**. Tiến trình điều phối được dừng sau 29 câu và khởi động lại với `--gemini-cap 5` (bộ chạy
  bỏ qua câu đã xong; các câu đang dở được chạy lại từ đầu, bản ghi cảm nhận/Gemini trùng lặp lấy bản cuối). Không thay đổi gì khác.

## Ghi chú sau khi chạy (27/10, viết sau khi chấm — không sửa phần trên)
Chạy xong 1.126/1.126 câu, 0 lỗi, 362 phút (không chạm trần; giám sát qua đêm không phải nâng trần). Gemini thật: 305 lượt,
2,64 USD. Chấm một lần bằng `scripts/analyze_agent_live2.py` (→ `results/thesis/tables/viega/agent_live2.md`, nhật ký
`results/thesis/agent_live2/score_once.log`); mã băm tác tử khớp bản đóng băng.
H1 ĐẠT (1.948 so với 2.608 token/câu, hiệu −660 [−850; −439]; độ chính xác 0,669 so với 0,694, hiệu −0,026 [−0,045; −0,003]:
cận dưới trên biên −0,05 nhưng KTC không chứa 0, tức tác tử chạy thật **kém hơn có ý nghĩa** khoảng 2,6 điểm). H2 ĐẠT (tỉ số
0,998 [0,961; 1,037]). H3 ĐẠT (−0,024, KTC 90% [−0,042; −0,006]: tương đương trong ±0,05 nhưng cũng thấp hơn phát lại).
Phân tích khám phá (không đăng ký trước): trên 821 câu Qwen giữ đáp án, lời giải chạy thật đúng 0,637 so với 0,661 của lời giải
E11 cùng câu; trên 305 câu chuyển, Gemini thật đúng 0,754 so với 0,770 của câu trả lời đã lưu. Khoảng chênh độ chính xác đến từ
lời giải mới và Gemini thật, không từ quyết định của tác tử (token và lượt gọi khớp phát lại gần như tuyệt đối).
Phân rã có khoảng tin cậy (27/10, thăm dò, `scripts/explore_agent_live2_gap.py` → `results/thesis/tables/viega/agent_live2_gap.md`):
785 câu cả hai giữ Qwen −0,031 [−0,055; −0,008] (đóng góp −2,1 điểm); 277 câu cả hai gọi Gemini −0,025 [−0,061; +0,007]
(−0,6 điểm). Trên mọi câu có nghĩ (916, không chọn lọc theo kết quả): tỉ lệ xong trong ngân sách 0,910 so với 0,906, "xong và đúng"
−0,016 [−0,040; +0,008]. 284 câu chung với lần 1: lần 1 − E11 = 0,000, lần 2 − E11 = −0,021 [−0,063; +0,021]. Không chạy thêm GPU.
