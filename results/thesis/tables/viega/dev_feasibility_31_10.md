# Kiểm tra khả thi trước kế hoạch 31/10 (thăm dò, CHỈ trên dữ liệu phát triển)

Không phải đăng ký trước. Không mở 1.330 câu MMMU-Pro giữ riêng, VMMU T, hay nửa VMMU chưa dùng có băm sha256(ID) lẻ.
Số là AUROC đoán "Qwen sai", ngoài phần gấp (5 phần, lặp 2 lần), chấm riêng từng bộ đề. Tham số bộ dò cố định (C = 0,001; Dò-trước lớp 28, Dò-sau lớp 16).
Mã: `scripts/explore_dev_curves_31_10.py`, `scripts/explore_dev_cheap_signals_31_10.py`.

## Đường học (số câu học → AUROC, trung bình ± độ lệch giữa các gấp)

| Bộ dò, nguồn dữ liệu | Bộ đề chấm | 100 | 200 | 400 | 600 | 928 | 1.400 |
|---|---|---|---|---|---|---|---|
| Dò-trước, 1.160 câu lõi | MMMU-Pro | 0,605 ± 0,066 | 0,647 ± 0,058 | 0,681 ± 0,056 | 0,688 ± 0,041 | 0,713 ± 0,027 | — |
| Dò-trước, 1.160 câu lõi | VMMU | 0,608 ± 0,035 | 0,606 ± 0,024 | 0,618 ± 0,033 | 0,621 ± 0,033 | 0,632 ± 0,031 | — |
| Dò-sau, 1.160 câu lõi | MMMU-Pro | 0,716 ± 0,053 | 0,716 ± 0,057 | 0,757 ± 0,034 | 0,758 ± 0,030 | 0,769 ± 0,038 | — |
| Dò-sau, 1.160 câu lõi | VMMU | 0,646 ± 0,043 | 0,679 ± 0,030 | 0,694 ± 0,047 | 0,697 ± 0,033 | 0,708 ± 0,043 | — |
| Dò-trước, mở rộng 1.973 câu (lõi + 91 + 722) | MMMU-Pro | 0,651 ± 0,059 | — | 0,696 ± 0,045 | — | 0,710 ± 0,052 | 0,715 ± 0,033 |
| Dò-trước, mở rộng 1.973 câu | VMMU | 0,701 ± 0,020 | — | 0,711 ± 0,017 | — | 0,733 ± 0,016 | 0,743 ± 0,021 |

Hàng VMMU mở rộng chấm cả 722 câu đại diện (tỉ lệ sai thấp hơn), nên không so trực tiếp với hàng VMMU lõi.

## Tín hiệu rẻ không cần GPU (1.160 câu lõi)

| Tín hiệu | MMMU-Pro | VMMU |
|---|---|---|
| Dò-trước | 0,708 | 0,632 |
| Dò-sau | 0,768 | 0,707 |
| Độ dài suy nghĩ | 0,687 | 0,684 |
| Đặc trưng chữ của lời giải (9 số) | 0,706 | 0,688 |
| Khoảng cách cos giữa các lớp kề, trước + sau khi nghĩ (14 số) | 0,730 | 0,689 |
| Dò-sau + đặc trưng chữ | 0,768 | 0,707 |
| Dò-sau + khoảng cách giữa lớp | 0,774 | 0,710 |
| Dò-trước + khoảng cách giữa lớp, chỉ trước khi nghĩ | 0,705 | 0,630 |

Trong đặc trưng chữ: lặp cụm 3 từ 0,695 / 0,689 (mang gần hết tín hiệu); từ ngập ngừng 0,662 / 0,555; đổi đáp án giữa chừng 0,555 / 0,479.

## Hai mô hình bất đồng (400 câu MMMU-Pro phần thử)
Đáp án 4B khác 8B ở 44,5% số câu. P(8B sai | khác) = 0,669; P(8B sai | giống) = 0,266; AUROC của riêng tín hiệu nhị phân này 0,701. Để so trên cùng 400 câu:
1 − Độ tự tin 0,734; 1 − Độ tự tin không nghĩ của 8B 0,607, của 4B 0,517. Muốn có tín hiệu này phải chạy trọn lời giải 4B.

## Dữ liệu
`results/w3_qwen3vl_baseline_thinking/predictions.jsonl` không lưu nội dung suy nghĩ, nên **không trích được Dò-sau cho nửa VMMU chưa dùng** nếu không sinh lại lời giải.
