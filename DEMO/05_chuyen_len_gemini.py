"""Bước 5. Chuyển câu rủi ro nhất lên Gemini: độ chính xác cuối thay đổi thế nào theo số câu được chuyển, vài giây.

Cơ chế: tác tử xếp các câu theo xác suất sai p̂ giảm dần, chuyển k% câu đầu lên Gemini và giữ đáp án của Qwen cho
phần còn lại. So với ba mốc:
  - chọn ngẫu nhiên cùng số câu, trung bình 200 lần: cách làm không dùng độ tin cậy;
  - biết trước: chuyển đúng những câu Qwen sai mà Gemini đúng trước, là mức trần không đạt được;
  - chỉ Qwen ở k = 0 và chỉ Gemini ở k = 100%.
Script in bảng cho từng bộ đề và lưu hình DEMO/ket_qua/chuyen_len_gemini.png.

Hai phiên bản nhãn, chọn bằng --nhan:
  da_kiem: nhãn đã kiểm, mặc định. Đây là nhãn của Hình 4.8 và bộ chuẩn tổng hợp.
  goc:     đáp án gốc của bộ đề, giống Hình 4.7. Hình 4.7 trong khóa luận dùng điểm của lần chấm một lần trên phần Chấm,
           với bộ gộp học trên phần Học; tệp điểm ở đây dùng bộ gộp học trên Học và Chọn. Vì vậy số có thể lệch
           vài phần mười điểm phần trăm so với Hình 4.7, ví dụ 92,3% thay vì 92,8% ở mức 50% trên VMMU.

    python DEMO/05_chuyen_len_gemini.py
    python DEMO/05_chuyen_len_gemini.py --nhan goc
"""
from __future__ import annotations

import argparse

import numpy as np

from _chung import GOC, KET_QUA, bo_chuan, tieu_de

MUC = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1]


def do_chinh_xac(y: np.ndarray, gw: np.ndarray, thu_tu: np.ndarray, k: float) -> float:
    """Độ chính xác khi k% câu đứng đầu `thu_tu` lấy câu trả lời của Gemini, còn lại lấy của Qwen."""
    dung = 1 - y.astype(float)
    chon = thu_tu[: int(round(k * len(y)))]
    dung[chon] = 1 - gw[chon]
    return float(dung.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nhan", choices=["da_kiem", "goc"], default="da_kiem")
    a = ap.parse_args()
    d = bo_chuan(a.nhan)
    rng = np.random.default_rng(2026)
    ket_qua = {}
    for bo in ("VMMU", "EXAMS-V", "MMMU-Pro"):
        m = (d["set"] == bo) & np.isfinite(d["P1"]) & np.isfinite(d["gw"])
        y, gw, p = d["y"][m], d["gw"][m], d["P1"][m]
        tac_tu = np.argsort(-p)                                            # rủi ro cao trước
        # biết trước: câu Qwen sai mà Gemini đúng xếp đầu, câu Qwen đúng mà Gemini sai xếp cuối
        loi = np.where((y == 1) & (gw == 0), 2, np.where((y == 0) & (gw == 1), -1, 0)) + 1e-6 * rng.random(len(y))
        biet_truoc = np.argsort(-loi)
        dong = {"tác tử": [], "ngẫu nhiên": [], "biết trước": []}
        for k in MUC:
            dong["tác tử"].append(do_chinh_xac(y, gw, tac_tu, k))
            dong["ngẫu nhiên"].append(np.mean([do_chinh_xac(y, gw, rng.permutation(len(y)), k) for _ in range(200)]))
            dong["biết trước"].append(do_chinh_xac(y, gw, biet_truoc, k))
        ket_qua[bo] = dong
        tieu_de(f"{bo}, {m.sum()} câu, nhãn {'đã kiểm' if a.nhan == 'da_kiem' else 'gốc'}: "
                f"Qwen đúng {1 - y.mean():.1%}, Gemini đúng {1 - gw.mean():.1%}")
        print("  % câu chuyển lên  " + "".join(f"{k:>7.0%}" for k in MUC))
        for ten, v in dong.items():
            print(f"  {ten:<17} " + "".join(f"{x:>7.1%}" for x in v))
        o50 = MUC.index(.5)
        print(f"  Ở mức 50%: tác tử {dong['tác tử'][o50]:.1%}, ngẫu nhiên {dong['ngẫu nhiên'][o50]:.1%}. "
              f"Khoảng cách giữa hai đường là lợi ích của việc chọn đúng câu.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
        for ax, (bo, dong) in zip(axes, ket_qua.items()):
            x = [100 * k for k in MUC]
            ax.plot(x, [100 * v for v in dong["tác tử"]], "-o", color="#2a78d6", label="tác tử chọn câu")
            ax.plot(x, [100 * v for v in dong["ngẫu nhiên"]], "-o", color="#eb6834", label="chọn ngẫu nhiên")
            ax.plot(x, [100 * v for v in dong["biết trước"]], ":", color="#555555", label="biết trước, mức trần")
            ax.set_title(bo); ax.set_xlabel("% số câu chuyển lên Gemini"); ax.grid(alpha=.3)
        axes[0].set_ylabel("độ chính xác cuối, %"); axes[0].legend(fontsize=8)
        KET_QUA.mkdir(exist_ok=True)
        out = KET_QUA / f"chuyen_len_gemini_{a.nhan}.png"
        fig.tight_layout(); fig.savefig(out, dpi=130)
        print(f"\nĐã lưu hình: {out.relative_to(GOC)}")
    except ImportError:
        print("\nKhông có matplotlib, bỏ qua phần vẽ hình.")


if __name__ == "__main__":
    main()
