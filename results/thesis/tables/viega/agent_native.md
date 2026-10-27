# Tác tử ViEGA trên trạng thái llama.cpp gốc, chia đôi chéo (docs/agent_live2_prereg.md, bước 2)

Bộ dò học trên 1251 câu tập học, trạng thái đọc từ chính llama-server (Q4_K_M). Lớp chọn: r_loop lớp 24 (fp16: 24), r_wrong lớp 28 (fp16: 24).

| Bộ dò | AUROC trên 1.496 lời giải bộ nhớ: trạng thái gốc llama.cpp | fp16 (HF) | Tương quan logit gốc–fp16 |
|---|---|---|---|
| r_loop (không hội tụ) | 0.904 | 0.905 | 0.976 |
| r_wrong (sai) | 0.697 | 0.716 | 0.929 |

| Tác tử | Bộ nhớ | Giá V / R | Luật (bước) | Lượt gọi | Độ chính xác | Hạn token cùng lượt gọi | Token (so với nghĩ hết) | Hạn token: token |
|---|---|---|---|---|---|---|---|---|
| fold0 | 933 | 4000 / 8000 | 1 | 25.8% | 0.672 | 0.672 | 49.5% | 67.9% |
| fold1 | 933 | 32000 / 16000 | 1 | 24.5% | 0.701 | 0.700 | 55.1% | 70.4% |
| full | 1496 | 16000 / 12000 | 1 | 24.8% | 0.686 | 0.686 | 51.7% | 70.0% |

Chia đôi 1.126 câu E11: 563 / 563 câu (seed 2031, chia trong từng bộ đề). fold0 = tác tử trả lời các câu nhóm 0 (bộ nhớ không có câu nhóm 0).
