# Hướng dẫn buổi test chương trình KLTN

Dùng khi cán bộ test kiểm tra chương trình và ghi biên bản. Mọi lệnh chạy trên laptop, chỉ dùng CPU, không cần mạng, không cần khóa API. Mọi mục dưới đây đi theo đúng thứ tự mục "Những phần đã cài đặt được" của biên bản, cũng là thứ tự của notebook. Biên bản có hai dòng lớn, đúng hai phần trong tên khóa luận:

1. Chẩn đoán lỗi của mô hình và của bộ đề.
2. Tác tử tự đánh giá độ tin cậy, gồm ba tầng ghép thành một vòng lặp:
   - 2.1. Tầng giải bài: đưa ảnh đề vào Qwen3-VL-8B-Thinking để giải và chấm.
   - 2.2. Tầng giám sát: bộ dò trạng thái ẩn, năm công cụ, bộ gộp ra xác suất sai.
   - 2.3. Tầng điều khiển trước khi nghĩ: cấp ngân sách suy nghĩ cho từng câu.
   - 2.4. Tầng điều khiển sau khi trả lời: giữ, chuyển lên Gemini hoặc từ chối.
   - 2.5. Vòng lặp tác tử: khớp nhật ký chạy thật, chạy thật trên GPU.

Cách đọc: dòng 1 là chẩn đoán, cho biết mô hình sai ở đâu. Dòng 2 là tác tử, chia theo ba tầng ở Hình 3.2. Ba chế độ ở 2.4 không phải ba tác tử, mà là ba cách đặt ngưỡng cho cùng một quyết định sau khi trả lời. Mục 2.5 ghép các tầng, so với nhật ký, rồi cho chạy với mô hình thật.

## 1. Trước buổi test, khoảng 1 phút

- `cd ~/vmmu-thesis/ViEGA`
- `conda activate vmmu-thesis`
- `python DEMO/00_kiem_tra_moi_truong.py`

Mong đợi: đủ thư viện và tệp kết quả, có bộ đệm 168 MB cho mục 2.2, không có GPU. Mở sẵn `thesis/main.pdf` và thư mục `DEMO/ket_qua/`.

## 2. Demo chính: notebook, theo thứ tự biên bản

Mở: `python -m notebook DEMO/kiem_tra_chuong_trinh.ipynb`, sau khi `conda activate vmmu-thesis`. Notebook đã chạy sẵn, mở ra là thấy đủ bảng và hình. Muốn cán bộ test thấy nó chạy thật: Kernel, Restart Kernel and Run All Cells, khoảng 1,5 phút. Bản xem không cần Jupyter: tệp kiem_tra_chuong_trinh.html trong thư mục này.

Mỗi phần có: khóa luận viết gì, mã thật in ra kèm đường dẫn bấm được, bảng in con số vừa tính cạnh con số in trong khóa luận, ghi khớp hoặc KHÁC, kèm số bảng, số hình để mở khóa luận ra đối chiếu. Mọi hình do code vẽ từ dữ liệu từng câu; không có ảnh cắt từ khóa luận.

Ngay sau ô cài đặt là mục Dữ liệu: bảng đếm lại từ tệp ba tập câu. Bộ chuẩn có 2.112 câu, có p̂ 2.108 câu. Tập thử của tác tử có 1.126 câu, gồm 196 câu VMMU và 930 câu MMMU-Pro. Bộ nhớ của mỗi tác tử có 933 câu, chia chéo nên không chứa nửa tập thử mà nó giải. Phần chung có p̂ là 342 câu MMMU-Pro.

1. Phần 1, chẩn đoán lỗi của mô hình và của bộ đề: 51/51 con số khớp, 3/3 bảng trùng từng byte. Hình `phan_1_chan_doan_loi.png`, đối chiếu Hình 4.3.
2. Phần 2, tác tử tự đánh giá độ tin cậy. Ô đầu Phần 2 tóm tắt ba tầng, rồi đi lần lượt:
   - 2.1. Tầng giải bài: ảnh đề gốc, yêu cầu gửi cho mô hình tạo bằng `think_payload`, lời giải đã lưu. Mô hình chạy thật ở 2.5c.
   - 2.2. Tầng giám sát, gồm bộ dò, năm công cụ và bộ gộp: học lại từ trạng thái ẩn trong khoảng 40 giây, ra đúng 8 AUROC của Bảng 4.6 và 3 con số của Hình 4.5. Hình `phan_2_bo_do_bo_gop.png`.
   - 2.3. Tầng điều khiển trước khi nghĩ, tức Tác tử Kế hoạch: chọn lại đúng ngân sách của lần chạy thật ở 1.126/1.126 câu. Có thể đổi V, R để xem bản đồ quyết định thay đổi. Hình `phan_3_tac_tu_ke_hoach.png`.
   - 2.4. Tầng điều khiển sau khi trả lời, với ba chế độ: 25/25 con số kiểm nhanh khớp. Một ô cho đổi câu hoặc tham số c_g, k, α rồi chạy lại. Hình `phan_4_chuyen_len.png` và `phan_4_tu_choi.png`.
   - 2.5a. Một câu đi trọn vòng lặp. Nên dừng lâu nhất ở đây nếu chỉ có 15 phút. Ô in lần lượt r_cạn, r_sai, lợi ích kỳ vọng của 13 hành động, ngân sách, nghĩ, tự kiểm, năm công cụ, p̂, rồi quyết định theo chế độ đã chọn. Đổi `HAT_GIONG` hoặc `SID`, `CHE_DO` và `THAM_SO` ở ba dòng đầu rồi chạy lại riêng ô đó, khoảng 5 giây. Ô tự ghi rõ: con số do GPU tính được đọc từ nhật ký, phép tính ra quyết định thì chạy lại bằng mã thật; bước 4 và 5 chấm lời giải của bộ chuẩn cho cùng câu, vì tầng điều khiển được đánh giá riêng như cuối Mục 3.5. Cuối ô có sơ đồ luồng tác tử. Hình `phan_5a_mot_cau.png`.
   - 2.5a, tiếp theo, tám trường hợp điển hình: nghĩ rồi giữ; chuyển lên Gemini ngay khi đọc đề; hết ngân sách nên chuyển lên; nghĩ xong nhưng tự kiểm nên chuyển lên; chế độ chi phí chuyển lên; chế độ k% chuyển lên; chế độ α = 20% từ chối trả lời; chế độ α giữ. Câu rút bằng hạt cố định trong nhóm có cùng đường đi, không chọn theo đúng sai. Cả 8 trùng nhật ký. Với MMMU-Pro, α = 10% không có ngưỡng nào đạt nên dùng 20%. Hình `phan_5a_truong_hop_1.png` đến `_8.png`.
   - 2.5b. Cả tập thử 1.126 câu. Lớp `ViEGAAgent` chạy lại trùng nhật ký chạy thật ở 1.126/1.126 câu, trên cả sáu trường, ra 27,1%, 1.948 token và 66,9% của Mục 4.4.3. Hình `phan_5_vong_lap.png`.
   - 2.5c. Kết quả notebook Kaggle, xem mục 3 dưới đây.

Ô cuối là bảng tổng kết 10 dòng: kiểm rò rỉ của mục Dữ liệu, rồi theo đúng thứ tự trên: 1, 2.1, 2.2, 2.3, 2.4, 2.5a một câu, 2.5a tám trường hợp, 2.5b và thư mục results/ không bị đổi. Lần chạy thử: cả 10 dòng đạt.

## 3. Mục 2.5c, tác tử chạy thật: notebook Kaggle

- Notebook `viega-chay-mo-hinh`, riêng tư, mở khi đã đăng nhập Kaggle trên laptop: https://www.kaggle.com/code/hongminhquyn/viega-chay-mo-hinh
- Mỗi câu đi qua đúng `ViEGAAgent.solve`: tự đánh giá, lập kế hoạch, Qwen3-VL-8B-Thinking nghĩ thật trên GPU, tự kiểm, chuyển lên Gemini nếu cần, rồi bước 6 là ba chế độ giữ, chuyển lên, từ chối. Mỗi câu có ảnh đề, bảng 13 lợi ích kỳ vọng, đầu và cuối lời giải, và sơ đồ đường đi tô màu.
- Đọc từ nhật ký, ghi rõ trong notebook: r_cạn và r_sai, vì cần trạng thái ẩn mà máy chủ bản thường không trả; câu trả lời Gemini, vì không có khóa API; p̂ của bước 6, tính trên lời giải của bộ chuẩn.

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

- Khi show: cuộn tới câu Clinical_Medicine_283 cho đường tự kiểm chuyển lên, và câu Art_111 cho đường từ chối ở chế độ α.
- Muốn chạy lại: Edit, bật GPU T4 và Internet, Run All, khoảng 15 phút. Đổi `SIDS` ở ô 1 để chạy câu khác trong 1.126 câu.
- Mã nguồn: `DEMO/kaggle/viega-chay-mo-hinh.ipynb`, sinh bởi `scripts/make_kaggle_chay_mo_hinh.py`.

## 4. Dự phòng: lệnh terminal, cùng thứ tự

1. Chẩn đoán lỗi của mô hình và của bộ đề: `python DEMO/11_chan_doan_loi.py`. Thấy 51/51 con số chẩn đoán khớp khóa luận, 3 bảng dựng lại trùng từng byte.
2. Tác tử tự đánh giá độ tin cậy:
   - 2.1. Tầng giải bài: `python DEMO/09_xem_cau_hoi.py`. Thấy ảnh đề gốc được lưu, ảnh và lời dẫn gửi cho mô hình và lời giải đã lưu.
   - 2.2. Tầng giám sát: `python DEMO/13_hoc_lai_bo_do.py`. Thấy học lại từ trạng thái ẩn trong khoảng 40 giây, ra đúng 8 AUROC của Bảng 4.6.
   - 2.3. Tầng điều khiển trước khi nghĩ: `python DEMO/07_lap_ke_hoach_ngan_sach.py --phat-lai`. Thấy lợi ích kỳ vọng của 13 mức ngân sách, chọn lại đúng 1.126/1.126 câu. Đổi tín hiệu đầu vào: `--r-loop 0.5 --r-wrong 0.5`.
   - 2.4. Tầng điều khiển sau khi trả lời: `python DEMO/04_mot_cau_tu_dau_den_cuoi.py --sid DrivingTest_0211_test_002_question_405_page_79_key_2_vqa.png`. Thấy p̂ = 0,389: chế độ chi phí chuyển lên, k = 30% giữ, α = 10% từ chối. Câu ngẫu nhiên: `--ngau-nhien --cg 0.3 --k 0.2 --alpha 0.05`. Thêm `python DEMO/05_chuyen_len_gemini.py` và `python DEMO/06_tu_choi_bao_dam.py --alpha 0.05`.
   - 2.5. Vòng lặp tác tử: `python DEMO/12_kien_truc_tac_tu.py`. Thấy bản đồ ba tầng sang mã, chạy lại trùng nhật ký 1.126 câu. Một câu cụ thể: `--cau <mã câu>`. Thêm `bash DEMO/10_tac_tu_chay_vong_lap.sh`: vòng lặp chạy với máy chủ mô hình giả.

Nếu người test hỏi về độ tin cậy của mã: `bash DEMO/01_kiem_thu.sh` chạy 24 kiểm thử, `python DEMO/02_tinh_lai_so_lieu.py` tính lại 25 con số chính. Muốn xem tất cả: `bash DEMO/chay_tat_ca.sh --nhanh`, khoảng 1 phút.

## 5. Kết quả trực quan hóa, cùng thứ tự

Mọi hình nằm trong `DEMO/ket_qua/`, do code vẽ, ghi ở đầu hình cần đối chiếu với hình nào của khóa luận. Tên tệp giữ như cũ.

1. `phan_1_chan_doan_loi.png`: loại lỗi, cách sửa, độ dài lời giải.
2. Tác tử:
   - 2.1. `DrivingTest_0134_...png`: ảnh một đề gốc mà mô hình đọc.
   - 2.2. `phan_2_bo_do_bo_gop.png`: AUROC, đường ROC, đường rủi ro theo tỉ lệ giữ.
   - 2.3. `phan_3_tac_tu_ke_hoach.png`: lợi ích kỳ vọng và bản đồ quyết định.
   - 2.4. `phan_4_chuyen_len.png`, `phan_4_tu_choi.png`, `chuyen_len_gemini_da_kiem.png`, `chuyen_len_gemini_goc.png`: chuyển lên theo k% và từ chối theo α.
   - 2.5. `phan_5a_mot_cau.png`, `phan_5a_truong_hop_1.png` đến `_8.png`, `phan_5_vong_lap.png`; thư mục `vong_lap_tac_tu/`: nhật ký vòng lặp với máy chủ giả.

## 6. Đã kiểm sẵn

Lần chạy thử toàn bộ `bash DEMO/chay_tat_ca.sh`: 14 bước xong sau khoảng 150 giây, không lỗi, 24/24 kiểm thử mã nguồn đạt, 25/25 con số và 5 bảng trùng từng byte, thư mục `results/` không bị thay đổi. Notebook chạy lại toàn bộ: 9/9 dòng tổng kết đạt.

## 7. Câu hỏi có thể gặp khi test

Hỏi: Sao không chạy mô hình ngay tại đây?

Đáp: Qwen3-VL-8B-Thinking cần GPU và mất nhiều giờ cho một bộ đề. Ngay cả trên GPU, lời giải cũng thay đổi giữa hai lần chạy cùng cấu hình: Phần 1 của notebook cho thấy 32 trên 210 câu đổi kết quả. Vì vậy mọi lời giải đã được lưu lại. Demo chạy mã thật của tác tử trên các lời giải đó và tính lại mọi con số. Để thấy tác tử chạy thật, notebook Kaggle ở mục 3 đã cho tám câu đi trọn vòng lặp với Qwen nghĩ trên GPU T4 sáng 11/12. Cách chạy lại toàn bộ trên GPU nằm trong `DEMO/CHAY_LAI_MO_HINH.md`.

Hỏi: 1.126 câu là gì, sao lại là con số này?

Đáp: Đó là tập thử của tác tử ở Mục 4.4.3, gồm 196 câu VMMU và 930 câu MMMU-Pro. 196 câu VMMU là các câu có đủ lời giải trong tập kiểm tra giữ riêng 200 câu. 930 câu MMMU-Pro là các câu chưa từng được chạy. Tác tử chạy thật hai lần: lần 1 trên 400 câu, lần 2 trên cả 1.126 câu. Mục Dữ liệu ở đầu notebook đếm lại từ tệp.

Hỏi: Bộ nhớ của tác tử có chứa câu đang thi không?

Đáp: Không chứa chính câu đang giải. Ở lần chạy thật thứ hai, tập thử được chia chéo thành hai nửa 563 câu theo bản đăng ký trước. Tác tử giải nửa 0 tra bộ nhớ gồm lời giải cũ của nửa 1 và 370 câu ngoài tập thử, và ngược lại. Mục Dữ liệu in ra số câu trùng với nửa mình là 0.

Hỏi: Làm sao biết dữ liệu học của tác tử không vi phạm quy tắc chấm?

Đáp: Mở ô Kiểm rò rỉ ngay dưới mục Dữ liệu của notebook. Ô in luật chia trong `bench.assign`: phần Chấm VMMU chỉ nhận câu chưa từng có lời giải, câu đã dùng bị gạt ra. Sau đó ô đếm trùng từ tệp: câu học bộ dò, bộ nhớ 1.496 lời giải và tập thử 1.126 câu đều trùng 0 câu với phần Chấm chính 917 câu và tập Dự trữ. Chỉ phần Chấm MMMU-Pro có trùng, 488 câu với bộ nhớ, và vì thế khóa luận để MMMU-Pro làm cột phụ.

Hỏi: Có giao diện không?

Đáp: Khóa luận là nghiên cứu, chưa đóng gói thành sản phẩm hoàn chỉnh. Không làm giao diện web. Phần để xem là notebook `DEMO/kiem_tra_chuong_trinh.ipynb`: nối từng kết luận của khóa luận với đúng đoạn mã, chạy lại và so từng con số.

Hỏi: Phần nào chưa chạy trọn?

Đáp: Vòng lặp đọc đề, dò trước khi nghĩ, cấp ngân sách, tự kiểm rồi chuyển lên đã chạy thật trên 1.126 câu. Bộ gộp năm công cụ, ba chế độ quyết định và bước giải lại được đánh giá trên lời giải đã lưu. Khóa luận ghi rõ điều này ở cuối Mục 3.5; mục 2.5a của notebook và bước 12 cũng in ra.
