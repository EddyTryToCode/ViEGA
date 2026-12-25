# DEMO: kiểm tra khóa luận ViEGA trên một máy tính thường

Thư mục này gom các bước để người chấm tự chạy và kiểm tra kết quả của khóa luận từ terminal. Mọi bước chạy trên CPU. Không bước nào cần GPU, khóa API hay mạng, trừ bước tải dữ liệu tùy chọn. Toàn bộ chạy xong trong khoảng 3 phút.

Chạy lại mô hình Qwen3-VL-8B-Thinking cần GPU và nhiều giờ, nên demo không làm việc đó. Thay vào đó, demo dùng kết quả đã lưu cho từng câu để tính lại mọi con số, và chạy mã thật của tác tử trên những kết quả đó. Lý do và cách chạy lại khi có GPU nằm trong [CHAY_LAI_MO_HINH.md](CHAY_LAI_MO_HINH.md).

## Cài đặt, một lần

```bash
git clone https://github.com/EddyTryToCode/ViEGA.git && cd ViEGA
conda create -n vmmu-thesis python=3.10 -y && conda activate vmmu-thesis
pip install -r requirements.txt
python DEMO/00_kiem_tra_moi_truong.py      # in những gì đã có và những gì còn thiếu
```

## Chạy tất cả

```bash
bash DEMO/chay_tat_ca.sh            # khoảng 3 phút; nhật ký lưu ở DEMO/ket_qua/nhat_ky_chay_tat_ca.txt
bash DEMO/chay_tat_ca.sh --nhanh    # bỏ bảng chạy lâu nhất và bước 13, khoảng 1 phút
```

Script dừng ngay khi một bước lỗi. Cuối cùng nó kiểm tra rằng không tệp kết quả nào trong `results/` bị thay đổi.

## Năm phần đã cài đặt: xem ở đâu, tái lập đến đâu

Mức tái lập dùng bốn mức, giải thích ở mục sau.

| Phần đã cài đặt | Mã chính | Bước demo | Mức tái lập |
|---|---|---|---|
| 1. Qwen3-VL giải đề thi trong ảnh, chạy tại chỗ | `src/thesis/data.py`, `prompts.py`, `agent_live.py`; bản vá `patches/llama-b11053-viega-hidden.patch` | 9: ảnh đề và câu lệnh thật; 10: vòng lặp với máy chủ giả; 4: lời giải đã lưu | Mức 3 |
| 2. Chẩn đoán lỗi của mô hình và của đáp án chuẩn | `scripts/analyze_i134.py`, `diag_action_10_11.py`; nhãn trong `results/thesis/labels/`, `label_audit_v1_0.json`, `thesis/kiem_dap_an_chuyen_gia/` | 11: 51 con số và 3 tệp bảng | Mức 1 cho phép đếm và kiểm định; mức 4 cho nhãn |
| 3. Bộ dò trạng thái ẩn và bộ gộp năm công cụ | `scripts/extract_states.py`; `scripts/score_reserve_07_11.py`: `fit_tools`, `head`; `src/thesis/agent.py`: `LinearProbe` | 13: học lại từ trạng thái ẩn; 2 và 4: từ điểm đã lưu | Mức 1 từ điểm; mức 2 từ trạng thái ẩn; mức 3 từ mô hình |
| 4. Tác tử cấp ngân sách suy nghĩ, giữ, chuyển lên hoặc từ chối; chạy thật trên 1.126 câu | `src/thesis/agent.py`: `Memory`, `Planner`, `ViEGAAgent`; `src/thesis/agent_live.py`; `scripts/run_agent_live.py` | 12: kiến trúc và vòng lặp; 4 đến 8, 10 | Mức 1 |
| 5. Bộ demo kiểm chứng | `DEMO/` | `chay_tat_ca.sh` | |

## Tái lập đến đâu

Mức 1, tính lại đúng trên mọi máy từ dữ liệu từng câu có trong kho. Gồm các con số và bảng mà bước 2, 3 và 11 kiểm, và mọi quyết định của tác tử ở lần chạy thật thứ hai mà bước 7 và 12 kiểm. Bước 12 chạy chính lớp `ViEGAAgent` và trùng nhật ký chạy thật ở cả 1.126 câu: ngân sách, lợi ích kỳ vọng của 13 hành động, xác suất đúng khi tự kiểm, giữ hay chuyển lên, câu trả lời cuối.

Mức 2, tính lại đúng trên máy có bộ đệm trạng thái ẩn 168 MB, `results/thesis/viega/explore_reserve_cache.pkl`. Tệp này quá lớn để đưa lên git. Bước 13 học lại năm công cụ và hai bộ gộp từ bộ đệm trong khoảng 40 giây, ra đúng điểm đã lưu với sai khác cỡ 1e-11, và ra đúng tám giá trị AUROC của Bảng 4.6.

Mức 3, chạy lại được trên GPU nhưng không ra cùng kết quả. Lời giải của Qwen thay đổi giữa hai lần chạy cùng cấu hình ở nhiệt độ 0: bước 11, dòng A3, cho thấy 32 trong 210 câu đổi kết quả. Câu trả lời của Gemini đến từ dịch vụ bên ngoài. Vì vậy mọi lời giải và câu trả lời được lưu lại, mọi so sánh dùng kiểm định ghép cặp, và tập Chấm chỉ được chấm một lần. Bước 10 cho thấy mã của tác tử chạy trọn vòng lặp với một máy chủ giả phát lại lời giải đã lưu.

Mức 4, ghi chép của người, được lưu nguyên. Gồm nhãn loại lỗi do một mô hình ngôn ngữ đề xuất rồi được tác giả duyệt, kết luận kiểm đáp án chuẩn do trợ lý AI giải khi chưa thấy đáp án, và phiếu của chuyên gia Hóa. Demo đếm lại và làm lại kiểm định trên các ghi chép này, nhưng không tạo lại chúng.

## Xem kiến trúc tác tử

`python DEMO/12_kien_truc_tac_tu.py` in ba tầng của Hình 3.2: giải bài, giám sát, điều khiển. Mỗi khối kèm tệp, tên hàm và số dòng. Vị trí được tìm bằng cây cú pháp của tệp nguồn, nên nếu mã đổi mà bản đồ không đổi thì bước này báo lỗi. Sau đó script chạy lớp `ViEGAAgent` trên 1.126 câu của lần chạy thật thứ hai và in từng bước của bốn câu, mỗi câu một đường đi:

- chuyển lên ngay, không nghĩ;
- nghĩ, chốt đáp án và giữ;
- nghĩ xong nhưng bước tự kiểm chuyển lên;
- hết ngân sách mà chưa chốt nên chuyển lên.

Muốn xem một câu khác: `python DEMO/12_kien_truc_tac_tu.py --cau <mã câu>`, với mã câu lấy trong `results/thesis/agent_live2/episodes.jsonl`.

Bước 12 cũng ghi rõ phần nào đã chạy cùng nhau thật và phần nào được đánh giá riêng. Vòng lặp đọc đề, dò trước khi nghĩ, cấp ngân sách, tự kiểm và chuyển lên đã chạy thật. Bộ gộp năm công cụ, ba chế độ của Thuật toán 3.2 và bước giải lại tại chỗ được đánh giá trên lời giải đã lưu, như khóa luận ghi ở cuối Mục 3.5.

## Các bước

| Bước | Lệnh | Làm gì | Khớp với | Thời gian |
|---|---|---|---|---|
| 0 | `python DEMO/00_kiem_tra_moi_truong.py` | Kiểm tra thư viện, tệp kết quả, commit, GPU, bộ đệm cho bước 13 | | 2 s |
| 1 | `bash DEMO/01_kiem_thu.sh` | 24 kiểm thử của mã nguồn; bỏ qua 5 nếu chưa tải ảnh đề | | 2 s |
| 2 | `python DEMO/02_tinh_lai_so_lieu.py` | Tính lại 25 con số từ điểm từng câu; mong đợi 25/25 khớp | Bảng 4.6, Hình 4.5, Hình 4.8 | 2 s |
| 3 | `python DEMO/03_dung_lai_bang.py` | Chạy lại 5 script sinh bảng, so từng byte với bảng trong kho | Hình 4.5, 4.9, 4.10, Bảng 4.6, 4.10 | 1 phút |
| 4 | `python DEMO/04_mot_cau_tu_dau_den_cuoi.py` | Một câu: lời giải của Qwen, điểm năm công cụ, quyết định theo ba chế độ | Thuật toán 3.2 | 1 s |
| 5 | `python DEMO/05_chuyen_len_gemini.py` | Độ chính xác cuối khi chuyển k% câu rủi ro nhất lên Gemini, so với chọn ngẫu nhiên; lưu hình | Hình 4.7, 4.8 | 1 s |
| 6 | `python DEMO/06_tu_choi_bao_dam.py` | Đặt ngưỡng từ chối trên một nửa, đo mức sai thực tế trên nửa kia và khi đổi bộ đề | Mục 3.5.2, Bảng 4.9 | 1 s |
| 7 | `python DEMO/07_lap_ke_hoach_ngan_sach.py --phat-lai` | Gọi trực tiếp tác tử Kế hoạch; tái tạo 1.126/1.126 ngân sách của lần chạy thật | Thuật toán 3.1, Hình 4.9 | 5 s |
| 8 | `bash DEMO/08_phat_lai_chay_that.sh` | In từng bước tác tử đã làm khi chạy thật, kèm thời điểm | Hình 4.9 | 1 s |
| 9 | `python DEMO/09_xem_cau_hoi.py` | Lưu ảnh đề gốc và in câu lệnh gửi cho mô hình. Cần tải dữ liệu | Hình 4.1 | 3 s |
| 10 | `bash DEMO/10_tac_tu_chay_vong_lap.sh` | Mã thật của tác tử chạy trọn vòng lặp với một máy chủ mô hình giả. Cần tải dữ liệu | Hình 3.5 | 10 s |
| 11 | `python DEMO/11_chan_doan_loi.py` | Chẩn đoán lỗi: 51 con số và 3 tệp bảng dựng lại trùng từng byte | Mục 4.2, Hình 4.3, Bảng 4.4, 4.5 | 20 s |
| 12 | `python DEMO/12_kien_truc_tac_tu.py` | Bản đồ ba tầng sang mã; chạy lớp tác tử trên 1.126 câu, trùng nhật ký chạy thật | Hình 3.2, 3.5, Thuật toán 3.1, Mục 4.4.3 | 2 s |
| 13 | `python DEMO/13_hoc_lai_bo_do.py` | Học lại năm công cụ và hai bộ gộp từ trạng thái ẩn, ra đúng điểm đã lưu. Cần bộ đệm 168 MB | Bảng 4.6 | 40 s |
| | `bash DEMO/tai_du_lieu_vmmu.sh` | Tải ảnh đề VMMU từ Hugging Face, khoảng 1,4 GB | | vài phút |
| | `python -m notebook DEMO/kiem_tra_chuong_trinh.ipynb` | Notebook kiểm tra theo mục của biên bản test, Phần 1 chẩn đoán lỗi và Phần 2.1 đến 2.5 tác tử: in mã thật kèm đường dẫn, chạy lại, so từng con số với khóa luận, tự vẽ bảng và hình từ dữ liệu từng câu và ghi số bảng, số hình để đối chiếu. Mục 2.5a cho một câu đi trọn vòng lặp ba tầng, chọn được một trong ba chế độ | Mục 3, 4 | 1,5 phút |
| | `DEMO/kaggle/viega-chay-mo-hinh.ipynb` | Tác tử chạy thật trên GPU T4 của Kaggle: tám câu đi qua `ViEGAAgent.solve` với Qwen nghĩ thật, rồi ba chế độ giữ, chuyển lên, từ chối; đặt cạnh nhật ký lần chạy thật. Sinh bởi `scripts/make_kaggle_chay_mo_hinh.py`, đẩy lên bằng `kaggle kernels push -p DEMO/kaggle` | Mục 4.4.3 | 15 phút, cần GPU |
| | `python -m notebook DEMO/demo.ipynb` | Bước 2, 4, 5, 6, 7, 11, 12 trong một notebook, đã chạy sẵn nên xem được ngay trên GitHub | | |

Mỗi script có phần chú thích dài ở đầu tệp. Phần này giải thích ý nghĩa của bước, dữ liệu được đọc, và những chỗ demo khác lần chấm chính thức.

## Gợi ý trình bày trong 5 phút

1. `python DEMO/12_kien_truc_tac_tu.py` cho thấy kiến trúc ba tầng nằm ở đâu trong mã, và lớp tác tử chạy lại trùng lần chạy thật ở cả 1.126 câu.
2. `python DEMO/04_mot_cau_tu_dau_den_cuoi.py` cho thấy tác tử làm gì với từng câu. Bốn câu ví dụ gồm câu Qwen đúng và được giữ, câu Qwen sai và được chuyển lên, một lỗi bị bỏ sót, và một câu có đáp án chuẩn sai.
3. `python DEMO/02_tinh_lai_so_lieu.py` và `python DEMO/11_chan_doan_loi.py` cho thấy các con số của Chương 4 tính lại được từ dữ liệu từng câu.
4. `python DEMO/07_lap_ke_hoach_ngan_sach.py --R 4000` cho thấy kế hoạch đổi theo giá mà không phải đặt lại ngưỡng nào.

Muốn xem một câu bất kỳ: `python DEMO/04_mot_cau_tu_dau_den_cuoi.py --sid <mã câu>` hoặc `--ngau-nhien`. Các mã câu nằm trong cột `sid` của `results/thesis/viega/final_bench_v1_0_scores.npz`.

## Dữ liệu mà demo đọc

| Tệp | Nội dung |
|---|---|
| `results/thesis/viega/final_bench_v1_0_scores.npz` | Bộ chuẩn tổng hợp, 2.112 câu: 417 VMMU, 1.195 EXAMS-V, 500 MMMU-Pro. Có điểm của từng công cụ, xác suất sai của bộ gộp, nhãn đã kiểm, và việc Gemini đúng hay sai |
| `results/thesis/viega/final_v1_scores.npz` | Cùng các câu, nhãn theo đáp án gốc |
| `results/thesis/viega/test_02_11/p0.jsonl`, `p1.jsonl` | Lời giải đầy đủ của Qwen trên 917 câu phần Chấm |
| `results/w3_qwen3vl_baseline_thinking/predictions.jsonl` | Lần chạy đủ 2.548 câu VMMU, dùng ở bước 11 |
| `results/thesis/runs/*/predictions.jsonl` | Lời giải và câu trả lời của từng mô hình ở các lần chạy khác |
| `results/thesis/labels/annotation_final_v2.csv` | Nhãn loại lỗi của 100 câu sai |
| `results/thesis/viega/label_audit_v1_0.json`, `label_audit_mmmu_12_11.json` | Kết quả kiểm tra độc lập các câu nghi đáp án chuẩn sai |
| `thesis/kiem_dap_an_chuyen_gia/` | Phiếu chuyên gia Hóa: đáp án niêm phong và đáp án chuyên gia ghi |
| `results/thesis/viega/agent_native/` | Tác tử Kế hoạch: bộ nhớ, giá, hai đầu dò; bản đầy đủ và hai bản học trên từng nửa dữ liệu |
| `results/thesis/agent_live*/` | Nhật ký từng bước, lời giải và câu trả lời Gemini của hai lần chạy thật; mã băm các tệp tác tử đã dùng |
| `results/thesis/tables/viega/*.md` | Các bảng kết quả do script sinh ra, nguồn của mọi con số trong khóa luận |
| `results/thesis/viega/explore_reserve_cache.pkl` | Bộ đệm trạng thái ẩn ở vị trí đọc cho bước 13; không có trên git |

## Những điều cần biết khi đọc kết quả

- Ở bước 4, ĝ và ngưỡng τ_α được ước lượng trên các câu khác cùng bộ đề, vì tệp điểm không có điểm của phần dữ liệu học. Quyết định có thể lệch nhẹ so với lần chấm chính thức.
- Ở bước 5 với `--nhan goc`, số có thể lệch vài phần mười điểm phần trăm so với Hình 4.7. Hình đó dùng bộ gộp học trên phần Học, còn tệp điểm dùng bộ gộp học trên phần Học và Chọn.
- Bước 6 là minh họa bằng cách chia đôi ngẫu nhiên, không phải số chính thức của Bảng 4.9.
- Ở bước 12, ba công cụ của tác tử trả lại kết quả máy chủ và Gemini đã trả khi chạy thật. Công cụ suy nghĩ chỉ trả lời giải nếu ngân sách tác tử vừa chọn trùng ngân sách lời giải đó đã được sinh; nếu khác, bước này báo lỗi chứ không đoán.
- Tập Chấm và tập Dự trữ chỉ được chấm một lần. Demo không chấm lại mà chỉ đọc kết quả đã lưu.
