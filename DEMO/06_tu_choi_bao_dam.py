"""Bước 6. Từ chối có bảo đảm mức sai: đặt ngưỡng trên một nửa số câu, kiểm tra trên nửa còn lại, vài giây.

Bài toán: người dùng muốn trong số câu tác tử tự trả lời, tỉ lệ sai không vượt α, ví dụ 10%. Câu nào có xác suất sai
p̂ vượt ngưỡng τ_α thì từ chối và chuyển cho người.

Cách đặt τ_α, giống khóa luận ở Mục 3.5.2 và scripts/score_test_02_11.py:
  - xếp các câu hiệu chuẩn theo p̂ tăng dần;
  - với mỗi tiền tố n câu có e câu sai, tính cận trên một phía 95% Clopper-Pearson của tỉ lệ sai;
  - τ_α là p̂ lớn nhất mà cận trên này <= α, với ít nhất 30 câu được giữ.
Mức 95% là danh nghĩa vì không chia δ cho số ngưỡng đã thử. Hàm calibrate_guarantee trong src/thesis/viega.py
là một biến thể cũ có chia δ theo kiểu SGR; khóa luận không dùng hàm đó.

Demo lặp 200 lần: mỗi lần chia ngẫu nhiên các câu của một bộ đề làm đôi, đặt τ_α trên nửa đầu và đo trên nửa sau.
Kết quả cho thấy ba điều, khớp với hướng khóa luận báo cáo ở Bảng 4.8:
  - với VMMU và EXAMS-V, số lần sai thực tế vượt α ở khoảng 9% số lần chia; mức 95% chỉ là danh nghĩa nên con số
    này có thể vượt 5%;
  - với MMMU-Pro, Qwen sai 44% nên ở α = 10% hiếm khi có ngưỡng đạt, và khi có thì mẫu nhỏ, hay vượt α;
  - khi đặt ngưỡng trên một bộ đề rồi áp sang bộ đề khác, bảo đảm có thể vỡ; xem phần "đổi bộ đề" ở cuối.
Đây là minh họa trên bộ chuẩn tổng hợp với nhãn đã kiểm, không phải số chính thức của Bảng 4.8.

    python DEMO/06_tu_choi_bao_dam.py
    python DEMO/06_tu_choi_bao_dam.py --alpha 0.2
"""
from __future__ import annotations

import argparse

import numpy as np
from scipy.stats import beta

from _chung import bo_chuan, tieu_de


def nguong(p: np.ndarray, y: np.ndarray, alpha: float, n_min: int = 30) -> float | None:
    thu_tu = np.argsort(p)
    e = np.cumsum(y[thu_tu]); n = np.arange(1, len(p) + 1)
    ok = (n >= n_min) & (beta.ppf(0.95, e + 1, n - e) <= alpha)     # cận trên Clopper-Pearson của từng tiền tố
    return float(p[thu_tu][ok].max()) if ok.any() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.1, help="mức sai cho phép")
    ap.add_argument("--lan", type=int, default=200, help="số lần chia đôi")
    a = ap.parse_args()
    d = bo_chuan("da_kiem")
    rng = np.random.default_rng(2026)

    for bo in ("VMMU", "EXAMS-V", "MMMU-Pro"):
        m = (d["set"] == bo) & np.isfinite(d["P1"])
        p, y = d["P1"][m], d["y"][m]
        sai, giu, vuot = [], [], 0
        for _ in range(a.lan):
            nua = rng.random(len(p)) < 0.5
            tau = nguong(p[nua], y[nua], a.alpha)
            if tau is None:
                continue
            giu_mask = ~nua & (p <= tau)
            if giu_mask.sum() == 0:
                continue
            ti_le_sai = y[giu_mask].mean()
            sai.append(ti_le_sai); giu.append(giu_mask.sum() / (~nua).sum()); vuot += ti_le_sai > a.alpha
        tieu_de(f"{bo}, {m.sum()} câu, Qwen sai {y.mean():.1%} nếu trả lời mọi câu; mức sai cho phép α = {a.alpha:.0%}")
        if not sai:
            print("  Không lần nào có ngưỡng đạt yêu cầu: tác tử phải từ chối mọi câu ở mức α này."); continue
        sai, giu = np.array(sai), np.array(giu)
        print(f"  Tỉ lệ câu được giữ trên nửa kiểm tra: trung bình {giu.mean():.1%}")
        print(f"  Tỉ lệ sai thực tế trong các câu được giữ: trung bình {sai.mean():.1%}, phân vị 95 là {np.quantile(sai, .95):.1%}")
        print(f"  Số lần sai thực tế vượt α: {vuot}/{len(sai)} lần, tức {vuot / len(sai):.1%}")

    # Đổi bộ đề: ngưỡng đặt trên toàn bộ MMMU-Pro, áp sang EXAMS-V và VMMU, và ngược lại.
    tieu_de("Đổi bộ đề: đặt ngưỡng trên một bộ, áp lên bộ khác")
    for nguon, dich in (("MMMU-Pro", "EXAMS-V"), ("MMMU-Pro", "VMMU"), ("VMMU", "EXAMS-V"), ("EXAMS-V", "MMMU-Pro")):
        mn = (d["set"] == nguon) & np.isfinite(d["P1"]); md = (d["set"] == dich) & np.isfinite(d["P1"])
        tau = nguong(d["P1"][mn], d["y"][mn], a.alpha)
        if tau is None:
            print(f"  {nguon} -> {dich}: không có ngưỡng"); continue
        g = md & (d["P1"] <= tau)
        ts = d["y"][g].mean()
        print(f"  {nguon:>8} -> {dich:<8}: giữ {g.sum() / md.sum():5.1%} số câu, sai thực tế {ts:5.1%}"
              f"  {'VƯỢT mức cho phép' if ts > a.alpha else 'trong mức cho phép'}")
    print("\n  Bảo đảm chỉ đúng khi câu mới cùng phân bố với câu hiệu chuẩn. Với bộ đề mới, khóa luận đề xuất chấm tay"
          "\n  một số câu ngẫu nhiên của bộ đó để đặt lại ngưỡng.")


if __name__ == "__main__":
    main()
