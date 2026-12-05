"""Kiểm tra nhanh cho buổi demo: tính lại một số con số chính của khóa luận từ điểm đã lưu, chỉ cần CPU, chạy dưới 10 giây.

Chỉ đọc results/thesis/viega/final_bench_v1_0_scores.npz (điểm của từng câu trên bộ chuẩn tổng hợp, nhãn đã kiểm,
công cụ học trên phần Học và Chọn), không ghi tệp nào, không học lại mô hình và không chấm lại tập Chấm.
Mỗi dòng in giá trị tính lại, giá trị trong khóa luận và cột khớp.

python scripts/kiem_tra_nhanh.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

R = Path(__file__).resolve().parent.parent
z = np.load(R / "results/thesis/viega/final_bench_v1_0_scores.npz", allow_pickle=True)
SET, Y, GW, P1 = z["set"], z["y"], z["gw"], z["P1"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def dong(ten, tinh, bai, dang):
    s = dang.format(tinh)
    print(f"  {ten:<44} {s:>8}   khóa luận {bai:>8}   {'khớp' if s == bai else 'KHÁC'}")
    return s == bai


ok = []
m = np.isin(SET, ["VMMU", "EXAMS-V"]) & np.isfinite(P1)
y = Y[m]
print(f"Bộ chuẩn tổng hợp: {m.sum()} câu VMMU và EXAMS-V, nhãn đã kiểm\n")

print("Bảng 4.6, cột Tổng hợp với nhãn đã kiểm: AUROC")
cot = [("Số token", "tool_token", "0.671"), ("Entropy kiểu DeepConf", "tool_entropy", "0.749"),
       ("Dò-trước", "tool_pre", "0.735"), ("Chữ của lời giải", "tool_text", "0.802"), ("Tự chấm", "tool_self", "0.780"),
       ("Dò-sau", "tool_end", "0.808"), ("Bộ gộp ba công cụ", "P0", "0.808"), ("Bộ gộp năm công cụ", "P1", "0.832")]
for ten, k, bai in cot:
    ok.append(dong(ten, roc_auc_score(y, z[k][m]), bai, "{:.3f}"))

print("\nHình 4.5: chỉ trả lời 70% câu tự tin nhất, hoặc chuyển lên 30% câu rủi ro nhất")
ok.append(dong("Tỉ lệ sai chung của Qwen", 100 * y.mean(), "17.5%", "{:.1f}%"))
n = len(y); k30 = int(round(.3 * n))
for ten, k, sai70, bat30 in [("Bộ gộp năm công cụ", "P1", "6.7%", "73%"), ("Dò-sau", "tool_end", "7.9%", "68%")]:
    o = np.argsort(-z[k][m])
    ok.append(dong(f"{ten}: tỉ lệ sai trong 70% được giữ", 100 * y[o[k30:]].mean(), sai70, "{:.1f}%"))
    ok.append(dong(f"{ten}: câu sai bắt được trong 30%", 100 * y[o[:k30]].sum() / y.sum(), bat30, "{:.0f}%"))

print("\nHình 4.8: % số câu phải chuyển lên Gemini để thu hẹp ba phần tư khoảng cách độ chính xác")
rng = np.random.default_rng(2026)
bai = {"VMMU": ("39%", "44%", "74%", "14%"), "EXAMS-V": ("26%", "28%", "75%", "8%"), "MMMU-Pro": ("53%", "53%", "74%", "21%")}
for bo in ("VMMU", "EXAMS-V", "MMMU-Pro"):
    q = np.where((SET == bo) & np.isfinite(GW) & np.isfinite(P1))[0]
    yq, gq = Y[q], GW[q]
    muc = (1 - yq.mean()) + .75 * (yq.mean() - gq.mean())

    def can(rui_ro):
        dung = (1 - yq).astype(float)
        if dung.mean() >= muc:
            return 0.0
        for j, i in enumerate(np.argsort(-rui_ro)):
            dung[i] = 1 - gq[i]
            if dung.mean() >= muc:
                return (j + 1) / len(q)
        return np.nan

    loi = np.where((yq == 1) & (gq == 0), 2, np.where((yq == 0) & (gq == 1), -1, 0)) + 1e-6 * rng.random(len(q))
    for _ in range(200):  # mã gốc rút 200 lần cho mức một nửa khoảng cách trước, giữ đúng thứ tự rút số ngẫu nhiên
        rng.random(len(q))
    ngau_nhien = np.nanmean([can(rng.random(len(q))) for _ in range(200)])
    for ten, v, b in [("tác tử", can(logit(P1[q])), bai[bo][0]), ("Dò-sau", can(z["tool_end"][q]), bai[bo][1]),
                      ("chọn ngẫu nhiên, 200 lần", ngau_nhien, bai[bo][2]), ("biết trước câu cần chuyển", can(loi), bai[bo][3])]:
        ok.append(dong(f"{bo}, {ten}", 100 * v, b, "{:.0f}%"))

print(f"\n{sum(ok)}/{len(ok)} con số khớp với khóa luận.")
