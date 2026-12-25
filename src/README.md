# Mã nguồn

Muốn xem bản đồ này được kiểm tự động và tác tử chạy thật trên CPU: `python DEMO/12_kien_truc_tac_tu.py`.

## Các gói

| Gói | Vai trò |
|---|---|
| `src/thesis/` | Hệ thống của khóa luận: tác tử, bộ dò, bộ chuẩn đánh giá, chạy thí nghiệm |
| `src/evaluation/` | Trích đáp án và chấm đúng sai theo cách của VMMU, `scorer.py`; trình chạy lần đánh giá đủ bộ đề |
| `src/models/` | Gọi mô hình: Qwen3-VL qua llama.cpp, Gemini qua API |
| `src/benchmark/` | Đọc đề VMMU mà không đưa đáp án vào câu lệnh |
| `src/data/` | Đọc các tệp dữ liệu VMMU, kiểm dữ liệu, chia mẫu phân tầng |
| `src/utils/` | Đọc tệp `.env` |
| `src/analysis/`, `src/notebook_generators/` | Giai đoạn đầu: sinh notebook và bảng phân tích ban đầu. Khóa luận không gọi tới, giữ lại để truy nguồn |

Lần chạy đủ 2.548 câu VMMU của Qwen và lần chạy Gemini trên VMMU được sinh bằng `src/evaluation/` và `src/models/`. Kết quả nằm ở `results/w3_qwen3vl_baseline_thinking/` và `results/frontier/gemini-3.8-flash/`. Trình chạy đủ bộ đề, trình chạy thí nghiệm `src/thesis/runner.py` và tác tử đều dùng hàm trích và chấm đáp án của `src/evaluation/scorer.py`, nên mọi lần chạy chấm theo cùng một cách.

## Ba tầng của Hình 3.2 trong mã

| Tầng | Khối | Nơi cài |
|---|---|---|
| Giải bài | Đọc đề: ảnh trang đề và lời dặn trả lời | `src/thesis/data.py`: `Item`, `load_items`; `src/thesis/prompts.py`: `build_condition` |
| Giải bài | Suy nghĩ tối đa b* token, nhận luồng token | `src/thesis/agent_live.py`: `think_payload`, `stream_chat`, `LiveTools.think` |
| Giải bài | Máy chủ mô hình trả thêm trạng thái ẩn | `patches/llama-b11053-viega-hidden.patch`; `agent_live.py`: `hidden_payload` |
| Giám sát | Hai bộ dò trước khi nghĩ, dùng khi chạy thật | `src/thesis/agent.py`: `LinearProbe`, `SensorCalibration`; `agent_live.py`: `ServerSense` |
| Giám sát | Học năm công cụ và bộ gộp p̂ | `scripts/score_reserve_07_11.py`: `fit_tools`, `head`; trích trạng thái bằng `scripts/extract_states.py` |
| Điều khiển | Bộ nhớ các câu đã chấm | `agent.py`: `Memory` |
| Điều khiển | Cấp ngân sách b*, Công thức 3.5 và 3.6, Thuật toán 3.1 | `agent.py`: `Planner.plan` |
| Điều khiển | Tự kiểm sau khi trả lời | `agent.py`: `PostCheck`, `Planner.keep` |
| Điều khiển | Chọn giá V và R chỉ từ bộ nhớ | `agent.py`: `calibrate` |
| Điều khiển | Vòng lặp một câu | `agent.py`: `ViEGAAgent.solve` |
| Điều khiển | Chuyển lên Gemini | `agent_live.py`: `GeminiLive.ask` |
| Điều khiển | Thuật toán 3.2: chế độ chi phí, ngân sách k%, mức sai α | `scripts/agent_vs_rules_21_11.py`: `binfit`; `scripts/final_bench_v1_0.py`; `scripts/score_reserve_07_11.py`: `cp_threshold` |

Tầng giám sát được học bằng script trong `scripts/`, vì việc học chạy một lần trên dữ liệu đã lưu. Còn `src/thesis/agent.py` là phần chạy cho từng câu.

## Một câu đi qua `ViEGAAgent.solve`

1. `tools.sense`: mô hình đọc đề một lượt. `ServerSense` lấy trạng thái ẩn ở token cuối của đề, hai `LinearProbe` cho r_cạn và r_sai.
2. `Planner.plan`: `Memory.neighbours` tìm k = 200 câu cũ gần nhất theo cặp logit của hai điểm, đã chuẩn hóa. Với mỗi ngân sách trong lưới 0, 1.000, …, 12.000 token, tác tử tính lợi ích kỳ vọng trên các câu đó theo Công thức 3.5. Ngân sách có lợi ích lớn nhất là b*; nếu bằng nhau, tác tử chọn ngân sách nhỏ hơn.
3. Nếu b* = 0, tác tử chuyển lên Gemini ngay. Nếu không, `tools.think` cho Qwen nghĩ, máy chủ dừng đúng ở b* token.
4. Nếu Qwen chốt đáp án trong ngân sách, `Planner.keep` tính xác suất đúng q̂ bằng `PostCheck`. `PostCheck` là hồi quy logistic trên log số token đã dùng và logit của r_cạn, r_sai. Tác tử giữ đáp án khi q̂ ≥ ḡ − R/V, trong đó ḡ là tỉ lệ Gemini đúng ở các câu gần nhất. Nếu không, tác tử chuyển lên.
5. Mỗi bước được ghi vào `Episode.steps`. Đây chính là nhật ký trong `results/thesis/agent_live2/episodes.jsonl`.

Không có ngưỡng token nào đặt tay. Giá V và R được `calibrate` chọn chỉ từ bộ nhớ, theo một luật viết trước khi chạy thật. Luật này giữ tỉ lệ chuyển lên trong khoảng 25% ± 2 điểm, để so với Hạn token ở cùng số câu chuyển lên. Trong các cặp đạt điều kiện, nó lấy cặp không kém Hạn token và tốn ít token nhất. Các hằng số còn lại là trần 12.000 token mà các lời giải trong bộ nhớ đã được sinh, lưới 13 mức ngân sách và k = 200 câu gần nhất.

## Các mô-đun khác trong `src/thesis/`

| Mô-đun | Vai trò |
|---|---|
| `bench.py` | Chia dữ liệu cố định theo đề thành Học, Chọn, Chấm; một đề không bao giờ nằm ở hai phần |
| `paths.py` | Đường dẫn chuẩn của mọi đầu vào và đầu ra |
| `client.py` | Một đường gọi chung cho llama-server và Gemini, có thử lại và giới hạn chi phí |
| `runner.py`, `cli.py` | Chạy một điều kiện hay một cách sửa trên một tập câu, ghi kết quả từng câu kèm cấu hình |
| `stats.py` | Khoảng tin cậy, kiểm định ghép cặp, bootstrap theo cụm |
| `attribution.py`, `analysis.py`, `variants_gen.py`, `labeling.py` | Khảo sát lỗi ban đầu ở Mục 4.2: biến thể đầu vào, năm cách sửa, gán nhãn loại lỗi |
| `probe_api.py` | Bộ dò xuất ra ở giai đoạn thử nghiệm, có ngưỡng cố định; tác tử hiện tại dùng `LinearProbe` trong `agent.py` |
| `viega.py`, `routing.py` | Thiết kế bộ định tuyến đầu tiên, giữ hoặc chuyển lên theo tín hiệu bên ngoài; đã được thay bằng bộ gộp và Thuật toán 3.2, giữ lại vì các thí nghiệm đầu và kiểm thử còn dùng |

## Kiểm thử

`bash DEMO/01_kiem_thu.sh` chạy 24 kiểm thử. `tests/thesis/test_agent_cap.py` kiểm rằng lưới ngân sách và nhãn "không hội tụ" đi theo trần token.
