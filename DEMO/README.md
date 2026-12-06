# DEMO: kiểm tra khóa luận ViEGA trên một máy tính thường

Thư mục này gom các bước để người chấm tự chạy và kiểm tra kết quả của khóa luận từ terminal. Mọi bước chạy trên CPU. Không bước nào cần GPU, khóa API hay mạng, trừ bước tải dữ liệu tùy chọn. Toàn bộ chạy xong trong khoảng 1–2 phút.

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
bash DEMO/chay_tat_ca.sh            # khoảng 1-2 phút; nhật ký lưu ở DEMO/ket_qua/nhat_ky_chay_tat_ca.txt
bash DEMO/chay_tat_ca.sh --nhanh    # bỏ bảng chạy lâu nhất, khoảng 30 giây
```

Script dừng ngay khi một bước lỗi. Cuối cùng nó kiểm tra rằng không tệp kết quả nào trong `results/` bị thay đổi.

## Các bước

| Bước | Lệnh | Làm gì | Khớp với | Thời gian |
|---|---|---|---|---|
| 0 | `python DEMO/00_kiem_tra_moi_truong.py` | Kiểm tra thư viện, tệp kết quả, commit, GPU | | 2 s |
| 1 | `bash DEMO/01_kiem_thu.sh` | 24 kiểm thử của mã nguồn; bỏ qua 5 nếu chưa tải ảnh đề | | 2 s |
| 2 | `python DEMO/02_tinh_lai_so_lieu.py` | Tính lại 25 con số từ điểm từng câu; mong đợi 25/25 khớp | Bảng 4.6, Hình 4.5, Hình 4.8 | 2 s |
| 3 | `python DEMO/03_dung_lai_bang.py` | Chạy lại 5 script sinh bảng, so từng byte với bảng trong kho | Hình 4.5, 4.9, 4.10, Bảng 4.6, 4.10 | 1 phút |
| 4 | `python DEMO/04_mot_cau_tu_dau_den_cuoi.py` | Một câu: lời giải của Qwen, điểm năm công cụ, quyết định theo ba chế độ | Thuật toán 3.2 | 1 s |
| 5 | `python DEMO/05_chuyen_len_gemini.py` | Độ chính xác cuối khi chuyển k% câu rủi ro nhất lên Gemini, so với chọn ngẫu nhiên; lưu hình | Hình 4.7, 4.8 | 1 s |
| 6 | `python DEMO/06_tu_choi_bao_dam.py` | Đặt ngưỡng từ chối trên một nửa, đo mức sai thực tế trên nửa kia và khi đổi bộ đề | Mục 3.5.2, Bảng 4.8 | 1 s |
| 7 | `python DEMO/07_lap_ke_hoach_ngan_sach.py --phat-lai` | Gọi trực tiếp tác tử Kế hoạch; tái tạo 1.126/1.126 quyết định của lần chạy thật | Thuật toán 3.1, Hình 4.9 | 5 s |
| 8 | `bash DEMO/08_phat_lai_chay_that.sh` | In từng bước tác tử đã làm khi chạy thật, kèm thời điểm | Hình 4.9 | 1 s |
| 9 | `python DEMO/09_xem_cau_hoi.py` | Lưu ảnh đề gốc và in câu lệnh gửi cho mô hình. Cần tải dữ liệu | Hình 4.1 | 3 s |
| 10 | `bash DEMO/10_tac_tu_chay_vong_lap.sh` | Mã thật của tác tử chạy trọn vòng lặp với một máy chủ mô hình giả. Cần tải dữ liệu | Hình 3.5 | 10 s |
| | `bash DEMO/tai_du_lieu_vmmu.sh` | Tải ảnh đề VMMU từ Hugging Face, khoảng 1,4 GB | | vài phút |
| | `jupyter notebook DEMO/demo.ipynb` | Bước 2, 4, 5, 6, 7 trong một notebook, đã chạy sẵn nên xem được ngay trên GitHub | | |

Mỗi script có phần chú thích dài ở đầu tệp. Phần này giải thích ý nghĩa của bước, dữ liệu được đọc, và những chỗ demo khác lần chấm chính thức.

## Gợi ý trình bày trong 5 phút

1. `bash DEMO/01_kiem_thu.sh` và `python DEMO/02_tinh_lai_so_lieu.py` cho thấy mã chạy được và các con số trong khóa luận tính lại được.
2. `python DEMO/04_mot_cau_tu_dau_den_cuoi.py` cho thấy tác tử làm gì với từng câu. Bốn câu ví dụ gồm câu Qwen đúng và được giữ, câu Qwen sai và được chuyển lên, một lỗi bị bỏ sót, và một câu có đáp án chuẩn sai.
3. `python DEMO/05_chuyen_len_gemini.py` cho thấy lợi ích của việc chọn đúng câu so với chọn ngẫu nhiên.
4. `python DEMO/07_lap_ke_hoach_ngan_sach.py --R 4000` cho thấy kế hoạch đổi theo giá mà không phải đặt lại ngưỡng nào.

Muốn xem một câu bất kỳ: `python DEMO/04_mot_cau_tu_dau_den_cuoi.py --sid <mã câu>` hoặc `--ngau-nhien`. Các mã câu nằm trong cột `sid` của `results/thesis/viega/final_bench_v1_0_scores.npz`.

## Dữ liệu mà demo đọc

| Tệp | Nội dung |
|---|---|
| `results/thesis/viega/final_bench_v1_0_scores.npz` | Bộ chuẩn tổng hợp, 2.112 câu: 417 VMMU, 1.195 EXAMS-V, 500 MMMU-Pro. Có điểm của từng công cụ, xác suất sai của bộ gộp, nhãn đã kiểm, và việc Gemini đúng hay sai |
| `results/thesis/viega/final_v1_scores.npz` | Cùng các câu, nhãn theo đáp án gốc |
| `results/thesis/viega/test_02_11/p0.jsonl`, `p1.jsonl` | Lời giải đầy đủ của Qwen trên 917 câu phần Chấm |
| `results/thesis/runs/*/predictions.jsonl` | Lời giải và câu trả lời của từng mô hình ở các lần chạy khác |
| `results/thesis/viega/label_audit_v1_0.json` | Kết quả kiểm tra độc lập các câu nghi đáp án chuẩn sai |
| `results/thesis/viega/agent_native/` | Tác tử Kế hoạch: bộ nhớ, giá, hai đầu dò; bản đầy đủ và hai bản học trên từng nửa dữ liệu |
| `results/thesis/agent_live*/episodes.jsonl` | Nhật ký từng bước của hai lần chạy thật |
| `results/thesis/tables/viega/*.md` | Các bảng kết quả do script sinh ra, nguồn của mọi con số trong khóa luận |

## Những điều cần biết khi đọc kết quả

- Ở bước 4, ĝ và ngưỡng τ_α được ước lượng trên các câu khác cùng bộ đề, vì tệp điểm không có điểm của phần dữ liệu học. Quyết định có thể lệch nhẹ so với lần chấm chính thức.
- Ở bước 5 với `--nhan goc`, số có thể lệch vài phần mười điểm phần trăm so với Hình 4.7. Hình đó dùng bộ gộp học trên phần Học, còn tệp điểm dùng bộ gộp học trên phần Học và Chọn.
- Bước 6 là minh họa bằng cách chia đôi ngẫu nhiên, không phải số chính thức của Bảng 4.8.
- Tập Chấm và tập Dự trữ chỉ được chấm một lần. Demo không chấm lại mà chỉ đọc kết quả đã lưu.
