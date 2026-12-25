# Chạy lại mô hình: cần gì, và vì sao demo không làm việc này

Mọi bước trong `DEMO/` chạy trên CPU và chỉ đọc kết quả đã lưu. Tài liệu này giải thích phần nằm ngoài demo. Đó là chạy lại Qwen3-VL-8B-Thinking để sinh lời giải và đọc trạng thái ẩn. Các lệnh dưới đây là lệnh đã dùng cho khóa luận. Chúng **không được chạy thử trên máy dùng để viết DEMO**, vì máy đó không đủ cấu hình.

## Vì sao không chạy lại trên máy cá nhân

| Việc | Cần | Thời gian ước lượng |
|---|---|---|
| Sinh lời giải bằng llama.cpp, bản 4-bit Q4_K_M | trọng số 5,0 GB + phần đọc ảnh 1,2 GB, GPU khoảng 8 GB trở lên | mỗi câu từ vài giây đến vài phút, vì lời giải dài tới 12.000 token |
| Đọc trạng thái ẩn bằng transformers, bf16 | khoảng 17 GB bộ nhớ GPU, phải chia cho hai GPU 15 GB | vài giây mỗi câu |
| Cùng các việc trên chỉ bằng CPU | 16 GB RAM trở lên | nhiều phút mỗi câu, vài trăm câu mất hàng ngày |

Trạng thái ẩn đã đọc chiếm khoảng 19 GB nên không nằm trong kho. Kho chỉ giữ điểm của từng câu do các đầu dò tính ra. Đó là các tệp `results/thesis/viega/*.npz` mà demo đọc.

## Những gì vẫn kiểm tra được mà không cần GPU

- Bước 2 và 3 tính lại các con số và bảng của khóa luận từ điểm đã lưu.
- Bước 7 chạy lại tác tử Kế hoạch. Nó chọn đúng ngân sách đã chọn khi chạy thật ở 1.126/1.126 câu.
- Bước 10 chạy mã thật của tác tử trọn vòng lặp với một máy chủ giả. Máy chủ giả phát lại từng token lời giải đã lưu và dừng đúng ở giới hạn token như llama-server.
- Bước 1 kiểm tra mã nguồn. Có 24 kiểm thử, trong đó một kiểm thử đảm bảo câu lệnh gửi cho mô hình giống từng byte câu lệnh gốc của VMMU.

## Tác tử chạy thật trên vài câu: notebook Kaggle

`DEMO/kaggle/viega-chay-mo-hinh.ipynb`, sinh bởi `scripts/make_kaggle_chay_mo_hinh.py`, cho tám câu của mục 2.5a đi qua `ViEGAAgent.solve` trên GPU T4 của Kaggle. Notebook nhúng nguyên văn mã dự án và bộ nhớ tác tử, in mã băm từng tệp. Qwen3-VL-8B-Thinking nghĩ thật; r_cạn, r_sai và câu trả lời Gemini đọc từ nhật ký.

Lần chạy ngày 11/12/2026 trên GPU T4, máy chủ sẵn sàng sau 42 giây, tám câu chạy hết không lỗi:

| Câu | Ngân sách | Đường đi | Token lần này, nhật ký | Đáp án cuối | Bước 6: chi phí, k = 30%, α = 20% |
|---|---|---|---|---|---|
| Finance_13 | 12.000 | nghĩ, tự kiểm 0,84 ≥ 0,41, giữ | 2.987, 2.132 | H của Qwen, đúng | giữ, giữ, giữ |
| Electronics_141 | 0 | chuyển lên ngay | 0, 0 | D của Gemini, đúng | giữ, giữ, giữ |
| Architecture_395 | 8.000 | hết ngân sách, chuyển lên | 8.000, 8.000 | H của Gemini, sai | chuyển lên, chuyển lên, từ chối |
| Clinical_Medicine_283 | 9.000 | nghĩ xong, tự kiểm 0,15 < 0,27, chuyển lên | 3.006, 2.151 | I của Gemini, sai | chuyển lên, chuyển lên, từ chối |
| Geography_492 | 0 | chuyển lên ngay | 0, 0 | A của Gemini, sai | chuyển lên, giữ, từ chối |
| Mechanical_Eng_209 | 0 | chuyển lên ngay | 0, 0 | B của Gemini, sai | chuyển lên, chuyển lên, từ chối |
| Art_111 | 12.000 | nghĩ, tự kiểm 0,69 ≥ 0,32, giữ | 858, 645 | D của Qwen, đúng | chuyển lên, giữ, từ chối |
| Literature_93 | 7.000 | nghĩ, tự kiểm 0,84 ≥ 0,40, giữ | 218, 215 | A của Qwen, đúng | giữ, giữ, giữ |

Bước 1 và 2 trùng nhật ký ở 8/8 câu, kể cả 13/13 lợi ích kỳ vọng mỗi câu. Cả hai lần dùng cùng hạt giống 3411, nhưng lần chạy thật chạy trên GPU L4, máy chủ đã vá, hai câu song song, còn ở đây là T4, một câu một lúc, nên lời giải và số token khác nhật ký. Chạy lại trên Kaggle hai lần, bản 2 và bản 3, ra trùng từng token; đường đi trùng nhật ký ở 8/8 câu và đáp án cuối trùng ở 8/8 câu. Bước 6 trùng notebook trên laptop ở 24/24 quyết định.

    python scripts/make_kaggle_chay_mo_hinh.py   # viết DEMO/kaggle/
    kaggle kernels push -p DEMO/kaggle           # Kaggle chạy một lần trên GPU T4

## Nếu có GPU: các đường chạy lại đã dùng

1. **Sinh lời giải**, qua llama.cpp với bản vá đọc trạng thái ẩn `patches/llama-b11053-viega-hidden.patch`:
   - `scripts/modal_llama.py` dựng `llama-server` đã vá trên một GPU thuê, mặc định L4 24 GB. Lần chạy thật thứ hai của tác tử dùng cách này; lần thứ nhất chạy trên hai GPU T4.
   - `scripts/make_kaggle_*.py` tạo notebook chạy trên hai GPU T4. Phần lớn các lần sinh lời giải của khóa luận dùng cách này.
   - Trọng số: kho Hugging Face `Qwen/Qwen3-VL-8B-Thinking-GGUF`, tệp `Qwen3VL-8B-Thinking-Q4_K_M.gguf` và `mmproj-Qwen3VL-8B-Thinking-F16.gguf`.
2. **Đọc trạng thái ẩn cho đầu dò**: `scripts/extract_states.py <jobs.jsonl> <out_dir> <shard> <n_shards> --device auto`. Lệnh đọc lại lời giải đã sinh một lần và lưu trạng thái ở token cuối của đề và ở dấu `{` của đáp án.
3. **Chạy tác tử trực tiếp**: `scripts/run_agent_live.py`. Đầu tệp có lệnh đầy đủ. Tùy chọn `--sense server` đọc tự đánh giá từ chính máy chủ đã vá. Tùy chọn `--gemini live` gọi Gemini thật và cần `GEMINI_API_KEY` trong `.env`. Không bao giờ đưa tệp `.env` lên git.

Kết quả chấm của tập Chấm và tập Dự trữ chỉ được tính **một lần**. Các script chấm `score_test_02_11.py --test` và `score_reserve_07_11.py --run` từ chối ghi đè kết quả đã có. Muốn chạy lại thì phải ghi ra thư mục khác và so sánh như một lần chạy mới.
