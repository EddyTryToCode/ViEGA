# Chạy thí nghiệm trên Kaggle (2× T4, miễn phí) — hướng dẫn từng bước

**Mục tiêu:** chạy Qwen3-VL-8B-Thinking (GGUF Q4_K_M qua llama.cpp — cùng backend với baseline 66,25%) cho các khối P1–P4 và I7 của kế hoạch.

**Hai file cần dùng** (đã có sẵn trong repo):
- `ViEGA/kaggle_bundle.zip` (~413 MB) — dữ liệu + code. Dựng lại bằng `python scripts/export_kaggle_bundle.py --zip`.
- `ViEGA/notebooks/Thesis_Kaggle_Runner.ipynb` — notebook. Dựng lại bằng `python scripts/make_kaggle_notebook.py`.

---

## Bước 0 — Tài khoản (làm một lần, ~5 phút)
1. Đăng nhập kaggle.com.
2. **Settings → Phone Verification**. Bắt buộc: chưa xác minh thì không bật được GPU và Internet.
3. Xem quota GPU: **Settings → Quotas**. Mặc định khoảng 30 giờ/tuần.

## Bước 1 — Upload bundle thành Dataset (~5–10 phút)
1. kaggle.com → **Datasets → + New Dataset**.
2. Kéo thả file **`kaggle_bundle.zip`**. Kaggle tự giải nén; giữ nguyên, không cần giải nén trước.
3. **Title:** `vmmu-thesis-bundle` · **Visibility:** *Private* → **Create**.
4. Đợi trạng thái chuyển sang "ready".

> Bundle không chứa API key, `.env` hay nhãn LLM. Notebook tự tìm bundle ở bất kỳ đâu trong `/kaggle/input`, nên tên thư mục sau khi giải nén không quan trọng.

## Bước 2 — Tạo notebook (~3 phút)
1. **Code → + New Notebook**.
2. **File → Import Notebook** → chọn `Thesis_Kaggle_Runner.ipynb`.
3. Panel bên phải (**Session options / Settings**):
   - **Accelerator:** `GPU T4 x2` (**không** chọn P100 hay T4 ×1).
   - **Internet:** `On` (để tải llama.cpp và model ~6 GB).
   - **Persistence:** `Files only` nếu có tuỳ chọn này.
4. **+ Add Input → Datasets → Your Datasets →** `vmmu-thesis-bundle`.

## Bước 3 — Chạy thử tương tác (~20–40 phút)
Chạy lần lượt từng cell (Shift+Enter) đến hết cell **Smoke**:

| Cell | Việc | Kỳ vọng |
|---|---|---|
| Config | giữ mặc định `QUEUE_NAME='P1'`, `PARALLEL=2` | — |
| Tìm bundle | in `bundle: /kaggle/input/...`, 2 dòng GPU Tesla T4 | nếu báo không tìm thấy → kiểm tra lại Add Input |
| Gộp kết quả cũ | `records merged ... 0` (lần đầu) | — |
| llama.cpp | in `llama-server: ...`. Nếu bản dựng sẵn lỗi, notebook tự build từ source (thêm ~20 phút) | dòng version có "CUDA" |
| Tải model | 2 đường dẫn `.gguf` | ~3–5 phút |
| Khởi động server | `server 8080 ready`, `server 8081 ready`, mỗi GPU dùng khoảng 10–13 GB | nếu hết VRAM → xem *Sự cố* |
| **Smoke** | 6 câu, in **token/s tổng**, `parsed` khác None, `reasoning chars` > 0 | **gửi 3 con số này cho Claude** |

> **Quan trọng:** `reasoning chars > 0` xác nhận chuỗi suy luận được lưu. Đây là thứ baseline cũ bị thiếu và việc gán nhãn đang cần.

Dữ liệu chạy ở chế độ tương tác **không được lưu** khi tắt phiên (trừ khi bạn tải `thesis_runs.zip` trong tab Output về). Vì vậy chỉ smoke ở đây, rồi chuyển sang Bước 4.

## Bước 4 — Chạy nền dài (Commit, tối đa ~11,3 giờ)
1. Đặt `QUEUE_NAME` trong cell Config (lần đầu: `'P1'`).
2. **Save Version** (góc trên phải) → **Save & Run All (Commit)** → **Save**.
3. Bấm **Stop session** ở phiên tương tác để không tốn quota cùng lúc.
4. Theo dõi ở **View Active Events**; có thể tắt trình duyệt, Kaggle vẫn chạy.
5. Notebook tự dừng nhận job mới sau 11,3 giờ. Mỗi câu đã xong được ghi ngay, nên dừng giữa chừng không mất dữ liệu.

Ước tính: P1 có 1.050 lượt, ~5M token output; ở ~80–120 token/s là **~12–17 giờ → 2 lần commit**.

## Bước 5 — Lấy kết quả và chạy tiếp
1. Khi version chạy xong: mở version đó → tab **Output** → tải **`thesis_runs.zip`**.
2. Gộp vào repo ở máy:
   ```bash
   cd /home/host/vmmu-thesis/ViEGA
   python scripts/merge_runs.py ~/Downloads/thesis_runs.zip
   python -m src.thesis.cli status
   ```
3. **Chạy tiếp phiên sau:**
   - mở notebook → **+ Add Input → Notebook Output Files** → chọn chính notebook này (version vừa xong);
   - notebook tự gộp kết quả cũ và chỉ chạy phần còn thiếu;
   - giữ `QUEUE_NAME` cũ nếu queue chưa xong, hoặc đổi sang queue tiếp theo → **Save & Run All (Commit)**.

**Thứ tự queue:** `P1` → `P2` → `I7` → `P3` → `P4`. Notebook tự đổi cấu hình server cho I7 (2 slot × 28k context).

## Sự cố thường gặp

| Triệu chứng | Cách xử lý |
|---|---|
| Server không lên, log có `out of memory` | Config: `PARALLEL = 1`; hoặc giữ 2 và đặt `KV_TYPE = 'q8_0'` (ghi lại là deviation trong prereg) |
| Bản dựng sẵn báo lỗi `libcudart` hoặc driver | Không cần làm gì, notebook tự build từ source |
| `huggingface_hub` tải chậm hoặc lỗi | Chạy lại cell tải model; file đã tải sẽ không tải lại |
| Smoke có `parsed None` hoặc `finish length` | `length` = chạm trần output 16.384 (rất hiếm: 1/210 ở C0′); runner tự thử lại với thinking budget 15k như baseline. Khác với **cạn thinking budget 12k** (`finish = stop`, suy luận bị ép dừng rồi đưa đáp án) — hiện tượng bình thường ở câu khó |
| Hết quota tuần | Đợi reset; hoặc báo Claude để chuyển phần còn lại sang Modal / Vast.ai |
| Muốn dừng sớm | Stop phiên; dữ liệu đến thời điểm đó vẫn có trong Output (nếu là commit) |

## Ghi chú cho thesis
- **Backend:** llama.cpp `b11053` (hoặc bản build từ cùng tag); model `Qwen3VL-8B-Thinking-Q4_K_M.gguf` + `mmproj-…-F16.gguf`.
- **Sampling:** temp 0, top_k 40, seed 3407, thinking budget 12.000 (fallback 15.000), giống `results/w3_qwen3vl_baseline_thinking/run_config.yaml`.
- **Khác biệt phần cứng** so với baseline: T4 thay vì RTX 3090, nhiều slot song song. Kết quả ở nhiệt độ 0 có thể khác nhẹ do thứ tự tính toán. Đây là lý do chạy C0′ làm mốc ghép cặp, và cũng là một số liệu báo cáo (độ ổn định khi chạy lại).

---
## Cứu và chạy tiếp từ một phiên đang chạy hoặc vừa dừng (cập nhật 02/10)
1. **Tải dữ liệu hiện có:** panel phải → **Output** (`/kaggle/working`):
   - **`thesis_runs.zip`** — notebook mới tự lưu mỗi 10 phút; notebook cũ chỉ lưu sau mỗi job;
   - hoặc từng file đang ghi dở: `vmmu/results/thesis/runs/E1/thinking/<C0|C1__human|…>/predictions.jsonl` (⋮ → Download).
2. **Gộp vào repo:**
   ```bash
   python scripts/merge_runs.py ~/Downloads/thesis_runs.zip
   python scripts/merge_runs.py --file ~/Downloads/predictions.jsonl --into E1/thinking/C0   # với từng file lẻ
   python -m src.thesis.cli status
   ```
3. **Đóng gói để Kaggle không chạy lại các câu đã xong:**
   - chạy `python scripts/export_runs_for_kaggle.py` → `ViEGA/thesis_runs.zip`;
   - upload thành Dataset `vmmu-thesis-runs`. Lần sau dùng **New Version** của chính dataset này.
4. **Trên notebook:**
   - **Add Input:** `vmmu-thesis-runs` (cùng với bundle);
   - cell "Gộp kết quả" phải in `records merged … > 0`;
   - Commit với cùng `QUEUE_NAME`.
5. **Không đổi cấu hình server giữa chừng một thí nghiệm** (mặc định f16 × 2 slot, giống lần chạy đầu). Mỗi bản ghi có `server_tag` để kiểm tra.

## Kiểm tra tính toàn vẹn của kết quả (chống "kết quả ảo")
Chạy tự động trong `fetch_kaggle_output.py`, hoặc chạy tay `python scripts/validate_runs.py`.

**FAIL** (kết quả không được dùng cho tới khi điều tra xong):
- bản ghi mock hoặc rỗng không có dấu hiệu sinh thật;
- trùng `sample_id`;
- chấm lại bằng scorer gốc cho kết quả khác;
- GT khác VMMU;
- số ảnh sai so với điều kiện (C3/C4 phải 0 ảnh);
- output chứa ID lộ đáp án;
- thiếu token hoặc latency.

**WARN** (cần lưu ý, không chặn):
- phân bố đáp án suy biến;
- chuỗi suy luận giống hệt nhau giữa các điều kiện;
- thiếu chuỗi suy luận;
- trộn cấu hình server trong cùng một thí nghiệm;
- truncation thật.
