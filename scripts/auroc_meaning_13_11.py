"""What an AUROC difference means for the agent's decisions (13/11): on benchmark 1.0 (VMMU + EXAMS-V, 1,612 items, verified labels),
for each signal: share of wrong answers caught when the 30% riskiest items are sent to Gemini, and accuracy / wrong answers per 1,000 when only the 70% most confident are kept.
python scripts/auroc_meaning_13_11.py -> results/thesis/tables/viega/auroc_meaning_13_11.md"""
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as A
R = Path(__file__).resolve().parent.parent
z = np.load(R / "results/thesis/viega/final_bench_v1_0_scores.npz", allow_pickle=True)
m = np.isin(z["set"], ["VMMU", "EXAMS-V"]) & np.isfinite(z["P1"]); y = z["y"][m]; rng = np.random.default_rng(2026)
sig = {"Ngẫu nhiên (không tự đánh giá)": None, "Số token": z["tool_token"][m], "Entropy kiểu DeepConf": z["tool_entropy"][m], "Dò-sau": z["tool_end"][m], "Tác tử 1.0": z["P1"][m]}
out = ["# Một mức AUROC nghĩa là gì cho quyết định (13/11)", "", f"Bộ chuẩn 1.0, VMMU + EXAMS-V, {len(y)} câu, Qwen sai {y.mean():.1%} ({y.sum():.0f} câu).", "",
       "| Tín hiệu | AUROC | Câu sai nằm trong 30% rủi ro nhất (được gửi kiểm) | Giữ 70% câu tự tin nhất: độ chính xác | Câu sai còn lại trong 1.000 câu được giữ |", "|---|---|---|---|---|"]
n = len(y); k30 = int(round(.3 * n)); k70 = n - k30
for name, s in sig.items():
    if s is None:
        a, caught, acc = .5, .3, 1 - y.mean()
    else:
        o = np.argsort(-s); a = A(y, s); caught = y[o[:k30]].sum() / y.sum(); acc = 1 - y[o[k30:]].mean()
    out.append(f"| {name} | {a:.3f} | {caught:.0%} | {acc:.1%} | {(1 - acc) * 1000:.0f} |")
t = "\n".join(out) + "\n"; (R / "results/thesis/tables/viega/auroc_meaning_13_11.md").write_text(t, encoding="utf-8"); print(t)
