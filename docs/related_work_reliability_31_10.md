# Đọc tài liệu: dự đoán độ tin cậy của VLM (31/10/2026)

Cách đọc: bài có dấu ✔ đã đọc phần lớn bản HTML qua công cụ tóm tắt; bài có dấu ○ mới đọc tóm tắt hoặc đoạn trích tìm kiếm.
**Trước khi trích số vào khóa luận phải mở bản gốc đối chiếu lại**: mọi con số dưới đây đi qua công cụ tóm tắt, chưa được kiểm tra với PDF.

## Bài gần khóa luận nhất

| Bài | Làm gì | Số chính | Hệ quả |
|---|---|---|---|
| ✔ **DualRead** (arXiv:2609.06419) | Giữ nguyên mô hình, phát lại lời giải có ép, đọc **hai** trạng thái: trước khi trả lời (MLP token cuối đề) và sau khi trả lời (đầu tuyến tính + phần gộp token ảnh khớp đáp án); gộp log-odds | Qwen3-VL-2B, VQA y khoa ngắn: AUROC 0,952; riêng đọc sau 0,947; lấy mẫu 8 lần chỉ 0,831 | **Trùng ý tưởng Dò-trước + Dò-sau.** Cần trích. Khác biệt của khóa luận: suy nghĩ dài, chọn ngân sách, đề in trong ảnh, chạy thật |
| ✔ **BICR** (arXiv:2605.10893) | Học MLP trên token cuối đề, có **điều chuẩn xếp hạng**: câu đúng phải tự tin hơn khi thay ảnh bằng ảnh đen. Ảnh đen chỉ dùng lúc học; lúc chạy một lượt | Có Qwen3-VL-8B và kiểm trên MMMU-Pro. Trung bình 5 mô hình AUROC 78,63; P(I Know) 76,57; P(True) 55,66. Bỏ điều chuẩn mất 3,32 điểm. Học 20.000 câu GQA, nhãn do gpt-5-mini chấm | Thử ngay được. Rủi ro: đề của ta in trong ảnh nên ảnh đen xóa cả câu hỏi. Chưa đọc được bảng riêng Qwen3-VL-8B trên MMMU-Pro |
| ✔ **ReLope** (arXiv:2603.24787) | Đã ghi trong `related_work_reread_29_10.md` | | |

## Nhiễu đầu vào (không cần nhãn, tốn nhiều lượt)

| Bài | Làm gì | Số chính | Hệ quả |
|---|---|---|---|
| ✔ **VSE** (arXiv:2606.31407) | Chỉ nhiễu ảnh (Gauss σ = 20), 10 mẫu ở T = 1, đo độ phân tán giữa các cụm câu trả lời | A-OKVQA, Qwen3-VL: 0,798; VL-Uncertainty 0,706 | Nhiễu mạnh hơn không tốt hơn. Không xét trắc nghiệm, không có suy nghĩ |
| ○ **VL-Uncertainty** (arXiv:2411.11919) | Nhiễu cả ảnh và chữ, lấy entropy theo cụm nghĩa | Chỉ đọc tóm tắt, chưa có số | VSE phê phán phần nhiễu chữ |
| ✔ **VL-Calibration** (arXiv:2604.09529) | Học tăng cường để tách độ tin cậy thị giác và suy luận. Độ chắc thị giác = log(KL giữa ảnh thật và ảnh che 80%) − log(entropy) | Qwen3-VL-8B ECE về 0,071 (bài ghi 0,401 ở bảng, 0,204 ở lời; không khớp). Cần ≈450 giờ H200 cho 8B | Không chạy được phần học. Mượn được công thức độ chắc thị giác, nhưng che 80% sẽ xóa đề của ta |
| ○ **Dropout Decoding** (arXiv:2412.06474) | Bỏ token ảnh bất định, bầu đa số trên 3 lượt | Giảm ảo giác đối tượng, không nhắm đoán đúng/sai | Không phù hợp trực tiếp |

## Độ tin cậy mô hình tự nói

| Bài | Phát hiện | Hệ quả |
|---|---|---|
| ✔ **The Mirage of Calibrated Confidence** (arXiv:2609.18453) | Độ tin cậy tự nói gần như không đổi khi thay nội dung lời giải, kể cả sau khi hiệu chỉnh | Củng cố việc khóa luận không dùng độ tin cậy tự nói (kho đã đo: 0,608) |
| ✔ **Evidence-Order Calibration** (arXiv:2609.09184) | Đầu đọc học sau trên trạng thái ẩn không rõ hơn độ tin cậy gốc khi xếp hạng rủi ro; 176 quỹ đạo, Qwen2.5-VL-3B | Cỡ mẫu nhỏ; đọc thận trọng |

## Nhãn mới cho bộ dò

| Bài | Làm gì | Số chính | Hệ quả |
|---|---|---|---|
| ✔ **Semantic Entropy Probes** (arXiv:2406.15927) | Hồi quy logistic đoán **độ bất đồng giữa các mẫu** thay vì đúng/sai; nhãn cần 10 mẫu mỗi câu | Cùng bộ đề: chênh −2,0 đến +2,8 điểm so với bộ dò đúng/sai. **Sang bộ đề khác: hơn 2,2 đến 10,5 điểm** | Khớp câu hỏi chuyển ngôn ngữ. Với suy nghĩ dài thì nhãn rất đắt |
| ✔ **Semantic Self-Distillation** (arXiv:2602.04577) | Mạng nhỏ đoán phân phối câu trả lời, 32 mẫu mỗi câu học | Không hơn bộ dò chuyên biệt ở tác vụ đơn lẻ | Không ưu tiên |
| ✔ **Predictive Scheduling** (arXiv:2602.01237) | Đoán cần bao nhiêu token từ trạng thái trước khi sinh; 7.450 câu, chỉ chữ | Lớp giữa tốt nhất, r = 0,742; chỉ đọc chữ của đề r = 0,444 | Bằng chứng trạng thái ẩn hơn đọc chữ đề; khác nhãn |

## Tín hiệu một lượt trên trạng thái

| Bài | Làm gì | Số chính | Hệ quả |
|---|---|---|---|
| ✔ **GLU** (arXiv:2606.09875) | Entropy token × độ phức tạp hình học của quỹ đạo trạng thái; không cần học | Trung bình AUROC 0,676; bộ dò có giám sát có khi hơn hẳn (0,794 so với 0,616) | Chỉ chữ; tốn lưu quỹ đạo |
| ○ **PoP** (alphaXiv 2608.27165) | Khoảng cách cos giữa các lớp kề + MLP | Tự báo 75,5% trên TruthfulQA, hơn bộ dò một lớp 9,4 điểm; chỉ đặc trưng chuyển lớp 70,1% | Tác giả tự chạy, chưa ai kiểm lại. Kiểm thử của ta trên 8 lớp cho kết quả đáng chú ý |
| ○ **TriLens** (arXiv:2606.01033), **Semantic logit trajectories** (ANLP 2026) | Soi logit từng lớp | Chưa có số | Cân nhắc sau |

## Dừng sớm trong lúc nghĩ

| Bài | Phát hiện | Hệ quả |
|---|---|---|
| ✔ **LearnStop** (arXiv:2606.30852) | Học cách dừng hơn tín hiệu đơn ở toán tự luận; **trên trắc nghiệm và câu rất khó không hơn đáng kể**. Chi phí ép trả lời có thể xóa hết phần tiết kiệm | Không ưu tiên cho đề trắc nghiệm |
| ✔ **Certainty-Guided Reasoning** (arXiv:2509.07820) | Ép trả lời mỗi 1.000 token, dừng khi xác suất ≥ 0,99; AIME 30 bài | Cỡ mẫu rất nhỏ; khóa luận đã có dừng sớm riêng |
| ○ **ES-CoT** (arXiv:2509.14004) | Đo độ dài chuỗi đáp án lặp lại | Như trên |

## Quyết định có bảo đảm

| Bài | Làm gì | Hệ quả |
|---|---|---|
| ✔ **IntroConformal** (arXiv:2609.01375) | Kiểm soát rủi ro trên VLM, không cần học; 400 câu hiệu chỉnh; có Qwen3-VL-8B | Mẫu cho ngưỡng có bảo đảm; cỡ hiệu chỉnh 50–400 |
| ✔ **Gate routing** (arXiv:2603.14623) | Chọn ngưỡng cổng bằng cận Clopper–Pearson; bảo đảm tỉ lệ vi phạm ≤ α **khi cùng phân phối** | Dùng trực tiếp cho chuyển Gemini; phải hiệu chỉnh lại khi đổi bộ đề (đúng lỗi đã thấy trên VMMU) |

## Đợt đọc thứ hai (31/10): VLM có suy nghĩ, nguồn Trung Quốc, câu hỏi "lớp nào"

### Gần khóa luận nhất
| Bài | Đơn vị (nếu đọc được) | Làm gì | Số chính | Hệ quả |
|---|---|---|---|---|
| ✔ **CA-TTS / CDRL**, *Linking Perception, Confidence and Accuracy in MLLMs* (arXiv:2603.12149, CVPR 2026) | Chiết Giang, Alibaba, CityU HK, Michigan | Học tăng cường cho độ tin cậy nhạy với nhiễu; lúc chạy dùng độ tin cậy để phối hợp bỏ phiếu 8 mẫu, Gemini phê bình, tự kiểm bằng giải mã đối chiếu ảnh gốc/ảnh nhiễu | MMMU val 48,8 → 66,3 (Qwen2.5-VL-7B, không suy nghĩ dài). AUC độ tin cậy chỉ 54,81 → 59,42 trên Math-Vision. Thứ tự mô-đun do Gemini lập, không có ngưỡng; không báo chi phí token. Có phụ lục Qwen3-VL-2B-Thinking | **Ý tưởng gần tác tử nhất: độ tin cậy → phân bổ tính toán.** Phải trích. Khác biệt: khóa luận chọn ngân sách suy nghĩ từng câu, báo chi phí, có đối chứng Limit token, chạy thật |
| ✔ **RTWI**, *Reliable Thinking with Images* (arXiv:2602.12916) | Đại học Tứ Xuyên | Entropy top-k token theo từng giai đoạn của lời giải; loại lời giải kém, bỏ phiếu có trọng số; tới 32 lời giải | Qwen3-VL-8B-Thinking; LogicVista 44,3 → 61,7, tiết kiệm 50,5% token | Cùng đúng mô hình. Tốn nhiều lời giải |
| ✔ **Does Reasoning Improve Seeing?** (PMLR v306, ICML 2026) | Tác giả Jing Bi và cs. | Token cuối, lớp cuối, trước khi sinh; bộ dò tuyến tính đoán "suy nghĩ có giúp không" và "cần bao nhiêu token"; nhãn từ 10 lần chạy trên MMMU-val 900; can thiệp đầu chú ý | Mô hình Thinking mã hóa tín hiệu này tuyến tính hơn Instruct; **tương quan chỉ ở mức vừa** (bài tự nói). Chỉnh đầu chú ý tăng tới 5,3% | **Gần Dò-trước nhất về cơ chế.** Phải trích. Đầu chú ý là một hướng can thiệp khác |
| ✔ **Uncertainty-Guided Lookback** (arXiv:2511.15613, CVPR 2026) | Rochester, Michigan, Binghamton | Đo nhạy thị giác theo từng bước suy nghĩ; chèn lời nhắc nhìn lại ảnh sau "wait" | Qwen3-VL-8B Thinking trên MMMU-val 70,3 → 73,0, dùng ≈62% token | Đây là sửa lỗi lúc sinh, không phải dự đoán; nhưng khóa luận đã thử can thiệp lúc suy luận và thất bại trên VMMU: cần đối chiếu |
| ✔ **SPARC** (arXiv:2602.06566, ICML 2026) | Không đọc được | Tách pha nhìn và pha suy luận để cấp tính toán riêng | Qwen3-VL-4B +6,7 điểm trên V* | Chưa thấy tín hiệu định tuyến |

### Câu hỏi "độ tin cậy nằm ở đâu"
| Bài | Phát hiện | Hệ quả |
|---|---|---|
| ✔ **Where Reliability Lives in VLMs** (arXiv:2605.08200) | Bộ dò trạng thái Qwen2-VL: POPE 0,971 nhưng VQAv2 0,778, TextVQA 0,852. Chú ý gần như không tương quan với đúng/sai. **Tắt các nơ-ron bộ dò chọn ở Qwen2-VL đổi 0,0 điểm độ chính xác** | Bộ dò đọc được **không có nghĩa** mô hình dùng tín hiệu đó. Số cao phụ thuộc mạnh vào bộ đề |
| ✔ **Robustness of Internal Signals** (Princeton, arXiv:2610.27041) | Vài tín hiệu chú ý vẫn "đoán tốt" với ảnh trắng; vị trí token giải thích 93–98% điểm của chúng | Tín hiệu đẹp có thể là lối tắt. Khóa luận đã có phép thử ảnh trắng (Dò-trước rơi về 0,5, tức không dính lỗi này) |
| ✔ **Incremental Predictive Value of Hidden States** (arXiv:2610.27455) | Sau khi có mọi tín hiệu đầu ra, trạng thái ẩn thêm 0,029 (Qwen, trắc nghiệm, 0,8198 → 0,8487); chỉ chữ, an ninh mạng | Trạng thái ẩn có ích nhưng ít. Khớp B4 của ta |
| ✔ **HALP** (arXiv:2603.05465) | Token truy vấn trung bình 0,89; **đặc trưng bộ mã hóa ảnh** 0,70 (Qwen2.5-VL 0,787). Chia ngẫu nhiên trong kho 10.000 câu trộn 6 bộ đề, nhãn do GPT-4 chấm, không thử chuyển bộ đề | Chưa thử đọc **bộ mã hóa ảnh**. Số 0,89 có thể phần lớn đến từ việc nhận ra bộ đề (mình suy luận, bài không kiểm) |
| ○ **OTS** (arXiv:2603.07619), **HalluShift++** (arXiv:2512.07687) | Bất ổn định giả thuyết giữa các lớp; chỉ đọc tóm tắt | Cùng họ với khoảng cách giữa các lớp đã thử |

### Thực nghiệm kiểu "đề thi"
| Bài | Phát hiện |
|---|---|
| ✔ **Test-Time Scaling trên EXAMS-V** (arXiv:2607.09438) | Bỏ phiếu đơn giản hơn tìm kiếm có kiểm định; tăng trần token từ 1.024 lên 2.048 được +3,7 điểm, tăng từ 8 lên 16 chuỗi chỉ +0,15. Xác nhận EXAMS-V là đề in trong ảnh |
| ✔ **Perception-Reasoning Asymmetry** (arXiv:2605.29496), ○ **VRIQ** (arXiv:2602.05382) | Lỗi nhìn chiếm phần lớn trên bài toán tổng hợp/câu đố (VRIQ: 56% chỉ nhìn, 43% cả hai). Không trực tiếp là đề thi |

### Nguồn tiếng Trung
- ✔ *视觉语言大模型的幻觉综述：成因、评估与治理* (复旦大学, 《计算机研究与发展》, DOI 10.7544/issn1000-1239.202440444): đã trích văn bản từ PDF. Tổng quan về nguyên nhân, đánh giá và **giảm** ảo giác; phần phát hiện chủ yếu là mô hình chuyên gia sửa sau, không đi vào dự đoán bằng trạng thái ẩn.
- ✔ Bài báo tiếng Trung thứ cấp: [量子位 về CA-TTS](https://www.qbitai.com/2026/03/391014.html), [青稞 về VL-Calibration](https://qingkeai.online/blog/VL-%20Calibration), [新浪 về LEAD](https://finance.sina.cn/stock/jdts/2026-04-10/detail-inhtymqf5313513.d.html). Dùng để tìm bài, không dùng làm nguồn số liệu. 量子位 ghi "感知钝化", nhưng theo công cụ đọc, bản arXiv không đo khái niệm này.
- ○ **LEAD** (arXiv:2603.13366, CVPR 2026), **V-STAR** (arXiv:2604.10219): ảo giác trong mô hình suy luận đa phương thức tập trung sau từ chuyển ý (because, however, wait), nơi entropy cao và ít chú ý vào ảnh. Là giải mã/huấn luyện, chưa phải dự đoán.
- ○ MemVR (ICML 2025), bài entropy + hiệu chỉnh lớp giữa (ACL 2025): chỉ qua blog CSDN.
- **Giới hạn:** không truy cập được 知网 (CNKI). Trong các nguồn đọc được, các nhóm Trung Quốc chủ yếu công bố bằng tiếng Anh; không tìm thấy bài tiếng Trung riêng nào làm đúng bài toán này. Không có nghĩa là không tồn tại.

## Đã thử trong kho, không làm lại (AUROC trên 1.330 câu MMMU-Pro)
Dò-sau 0,756; Dò-trước 0,703; Độ tự tin 0,697; DeepConf nhóm thấp nhất 0,701; độ dài 0,637; tự nói 0,608; entropy không nghĩ 0,579; điểm thông tin ảnh (VAUQ rút gọn) 0,577; P(True) 0,566; Độ tự tin không nghĩ 0,554.
MLP trên token cuối 0,700 (Dò-sau kém hơn 0,055). Ghép 8 lớp 0,768, xếp chồng 0,773, thêm 400 câu VMMU 0,772. Gộp trung bình token ảnh 0,706 so với 0,700.

## Bộ đề mới tìm được
**EXAMS-V** (arXiv:2403.10378; `Rocktim/EXAMS-V`, Apache-2.0): 12.830 câu học + 4.797 câu kiểm tra (theo API thống kê), đề thi chụp thành ảnh, không có cột chữ đề. Xem 1 trang mẫu: đề và phương án nằm trọn trong ảnh, giống VMMU và MMMU-Pro. 11+ ngôn ngữ, không có tiếng Việt. Đáp án có cả chữ Kirin và chữ thường, phải lọc.
`ViExam` chính là tên cũ của VMMU (cùng arXiv:2508.13680), không phải dữ liệu mới.
