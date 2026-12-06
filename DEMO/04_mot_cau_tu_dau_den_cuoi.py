"""Bước 4. Đi qua một câu hỏi từ đầu đến cuối: mô hình trả lời gì, tác tử tự đánh giá ra sao và quyết định gì.

Đây là bước nên trình bày khi hội đồng hỏi "tác tử làm gì với một câu cụ thể". Mọi thứ đọc từ kết quả đã lưu:
  1. Câu hỏi: bộ đề, môn, mã đề thi, đáp án chuẩn gốc và nhãn sau kiểm tra độc lập nếu đáp án chuẩn bị sửa.
  2. Mô hình giải Qwen3-VL-8B-Thinking: đáp án, số token suy nghĩ, đoạn cuối của lời giải.
  3. Tầng giám sát: điểm rủi ro của năm công cụ và xác suất sai p̂ của bộ gộp năm công cụ. Mỗi điểm kèm phân vị
     trong cùng bộ đề, ví dụ phân vị 90 nghĩa là câu này rủi ro hơn 90% số câu cùng bộ.
  4. Tầng điều khiển: quyết định theo ba chế độ của Thuật toán 3.2.
       - chế độ chi phí: chuyển lên nếu p̂ - ĝ > c_g, với ĝ là xác suất Gemini sai ở các câu có p̂ gần bằng;
       - chế độ ngân sách k%: chuyển lên nếu câu thuộc k% câu có p̂ cao nhất của lô;
       - chế độ mức sai α: từ chối nếu p̂ vượt ngưỡng τ_α đặt bằng cận trên Clopper-Pearson 95%.
  5. Kết quả: câu trả lời cuối đúng hay sai theo nhãn đã kiểm.

Lưu ý trung thực: trong khóa luận, ĝ và τ_α được ước lượng trên dữ liệu học. Tệp điểm trong kho không có điểm của
dữ liệu học, nên demo ước lượng chúng trên CÁC CÂU KHÁC cùng bộ đề, bỏ chính câu đang xét. Quyết định trong demo vì
vậy có thể lệch nhẹ so với lần chấm chính thức; con số chính thức nằm trong các bảng ở results/thesis/tables/viega/.

    python DEMO/04_mot_cau_tu_dau_den_cuoi.py                 # bốn câu ví dụ, mỗi câu một tình huống điển hình
    python DEMO/04_mot_cau_tu_dau_den_cuoi.py --sid <mã câu>  # một câu bất kỳ trong 2.112 câu
    python DEMO/04_mot_cau_tu_dau_den_cuoi.py --ngau-nhien    # một câu rút ngẫu nhiên
    python DEMO/04_mot_cau_tu_dau_den_cuoi.py --cg 0.2 --k 0.5 --alpha 0.2   # đổi chi phí, ngân sách, mức sai
"""
from __future__ import annotations

import argparse
import sys
import textwrap

import numpy as np
from scipy.stats import beta

from _chung import TEN_CONG_CU, bo_chuan, dap_an, kiem_dap_an, loi_giai_qwen, ma_de, tieu_de, tra_loi_gemini


def phan_vi(gia_tri: float, mang: np.ndarray) -> float:
    """Phần trăm số câu trong `mang` có điểm thấp hơn `gia_tri`."""
    mang = mang[np.isfinite(mang)]
    return 100.0 * float(np.mean(mang < gia_tri))


def g_hat(p_cau: float, p_khac: np.ndarray, gw_khac: np.ndarray, so_nhom: int = 10) -> float:
    """ĝ: xác suất Gemini trả lời sai, ước lượng theo nhóm giá trị của p̂ như trong khóa luận.

    Chia các câu khác thành 10 nhóm bằng nhau theo p̂, lấy tỉ lệ Gemini sai trong nhóm chứa p̂ của câu đang xét.
    """
    bien = np.quantile(p_khac, np.linspace(0, 1, so_nhom + 1))
    bien[0], bien[-1] = -1, 2
    nhom = np.clip(np.searchsorted(bien, p_khac) - 1, 0, so_nhom - 1)
    ti_le = np.array([gw_khac[nhom == i].mean() for i in range(so_nhom)])
    return float(ti_le[np.clip(np.searchsorted(bien, p_cau) - 1, 0, so_nhom - 1)])


def nguong_bao_dam(p_khac: np.ndarray, y_khac: np.ndarray, alpha: float, n_min: int = 30) -> float | None:
    """τ_α: ngưỡng lớn nhất sao cho các câu có p̂ <= τ có cận trên Clopper-Pearson 95% của tỉ lệ sai <= α.

    Cách quét giống scripts/score_test_02_11.py: xếp câu theo p̂ tăng dần, với mỗi tiền tố đếm số câu sai e trong n câu,
    cận trên một phía 95% là phân vị 0,95 của phân bố Beta(e + 1, n - e). Cần ít nhất n_min câu được giữ.
    Mức 95% là danh nghĩa vì không chia δ cho số ngưỡng đã thử, đúng như khóa luận nêu ở Mục 3.5.2.
    """
    thu_tu = np.argsort(p_khac)
    sai_cong_don = np.cumsum(y_khac[thu_tu])
    n = np.arange(1, len(thu_tu) + 1)
    tot_nhat = None
    for i in range(len(thu_tu)):
        if n[i] >= n_min and beta.ppf(0.95, sai_cong_don[i] + 1, n[i] - sai_cong_don[i]) <= alpha:
            tot_nhat = float(p_khac[thu_tu[i]])
    return tot_nhat


def chon_vi_du(d: dict) -> list[str]:
    """Bốn câu VMMU minh họa bốn tình huống, chọn cố định bằng hạt 2026 để lần nào chạy cũng ra cùng câu."""
    rng = np.random.default_rng(2026)
    # chỉ lấy câu đơn; 25 câu ghép hai câu như question_17-18 có hai đáp án, khó trình bày
    m = (d["set"] == "VMMU") & np.isfinite(d["P1"]) & np.array(["-" not in s.split("_question_")[-1].split("_")[0] for s in d["sid"]])
    p, y = d["P1"], d["y"]
    kd = kiem_dap_an()
    nhom = {
        "Qwen đúng, tác tử tự tin: giữ đáp án": m & (y == 0) & (p < np.nanquantile(p[m], 0.2)),
        "Qwen sai, tác tử nhận ra: chuyển lên": m & (y == 1) & (p > np.nanquantile(p[m], 0.85)),
        "Qwen sai nhưng tác tử tự tin: lỗi bị bỏ sót": m & (y == 1) & (p < np.nanquantile(p[m], 0.3)),
        "Đáp án chuẩn của bộ đề sai, kiểm tra độc lập đã sửa nhãn": m & np.array([kd.get(s, {}).get("ket_luan") == "ĐÁP ÁN CHUẨN SAI" for s in d["sid"]]),
    }
    out = []
    for ten, mask in nhom.items():
        ung_vien = np.where(mask)[0]
        if len(ung_vien):
            out.append((ten, str(d["sid"][rng.choice(ung_vien)])))
    return out


def mot_cau(d: dict, sid: str, cg: float, k: float, alpha: float, tinh_huong: str = "") -> None:
    idx = np.where(d["sid"] == sid)[0]
    if not len(idx):
        sys.exit(f"Không có câu {sid} trong bộ chuẩn. Mã câu VMMU có dạng Math_0322_test_063_question_44_page_5_key_B_vqa.png")
    i = int(idx[0]); bo = str(d["set"][i])
    tieu_de(f"{tinh_huong + chr(10) if tinh_huong else ''}Câu {sid}")

    # 1. Câu hỏi và nhãn
    q, g, kd = loi_giai_qwen().get(sid), tra_loi_gemini().get(sid), kiem_dap_an().get(sid)
    goc = (q or {}).get("ground_truth", "?")
    print(f"Bộ đề: {bo}   môn: {(q or {}).get('subject', '?')}   mã đề thi: {ma_de(sid) if bo == 'VMMU' else 'không có, bộ này chia theo câu'}")
    print(f"Đáp án chuẩn gốc: {goc}")
    if kd:
        print(f"Kiểm tra độc lập: {kd['ket_luan'].lower()}, người giải lại chọn {kd.get('toi_giai', '?')}, độ tự tin {kd.get('tu_tin', '?')}")
        if kd.get("ly_do"):
            print("  Lý do: " + textwrap.shorten(kd["ly_do"], 300))

    # 2. Mô hình giải
    print(f"\nQwen3-VL-8B-Thinking trả lời {dap_an(q) or 'không chốt được'} sau {(q or {}).get('completion_tokens', '?')} token suy nghĩ"
          f" -> {'SAI' if d['y'][i] else 'ĐÚNG'} theo nhãn đã kiểm")
    lg = ((q or {}).get("reasoning_content") or "").strip()
    if lg:
        print("Đoạn cuối lời giải:\n" + textwrap.indent(textwrap.fill(lg[-500:].replace("\n", " "), 110), "  | "))
    print(f"Gemini Flash trả lời {dap_an(g) or '?'} -> {'SAI' if d['gw'][i] == 1 else ('ĐÚNG' if d['gw'][i] == 0 else '?')}")

    # 3. Tầng giám sát
    cung_bo = d["set"] == bo
    print("\nTầng giám sát, điểm rủi ro, cao là dễ sai. Phân vị tính trong cùng bộ đề:")
    for k_, ten in TEN_CONG_CU.items():
        v = d[k_][i]
        print(f"  {ten:<24} {'không có' if not np.isfinite(v) else f'{v:8.3f}   phân vị {phan_vi(v, d[k_][cung_bo]):5.1f}'}")
    p = float(d["P1"][i])
    if not np.isfinite(p):
        print("  Câu này thiếu điểm Tự chấm nên không có p̂ của bộ gộp năm công cụ."); return
    print(f"  => Xác suất sai p̂ = {p:.3f}")

    # 4. Tầng điều khiển, ba chế độ. Các câu khác cùng bộ đề đóng vai dữ liệu để ước lượng ĝ và τ_α.
    khac = cung_bo & np.isfinite(d["P1"]) & np.isfinite(d["gw"]) & (np.arange(len(d["sid"])) != i)
    gh = g_hat(p, d["P1"][khac], d["gw"][khac])
    tau = nguong_bao_dam(d["P1"][khac], d["y"][khac], alpha)
    nguong_k = float(np.quantile(d["P1"][cung_bo & np.isfinite(d["P1"])], 1 - k))
    print("\nTầng điều khiển, ba chế độ của Thuật toán 3.2:")
    hd1 = "CHUYỂN LÊN Gemini" if p - gh > cg else "GIỮ đáp án của Qwen"
    print(f"  Chế độ chi phí c_g = {cg}: ĝ = {gh:.3f}, p̂ - ĝ = {p - gh:+.3f} {'>' if p - gh > cg else '<='} {cg} -> {hd1}")
    hd2 = "CHUYỂN LÊN Gemini" if p > nguong_k else "GIỮ đáp án của Qwen"
    print(f"  Chế độ ngân sách k = {k:.0%}: ngưỡng p̂ của {k:.0%} câu rủi ro nhất là {nguong_k:.3f} -> {hd2}")
    if tau is None:
        print(f"  Chế độ mức sai α = {alpha:.0%}: không có ngưỡng nào đạt, mọi câu đều bị từ chối")
    else:
        hd3 = "GIỮ đáp án" if p <= tau else "TỪ CHỐI, chuyển cho người"
        print(f"  Chế độ mức sai α = {alpha:.0%}: τ_α = {tau:.3f} -> {hd3}")

    # 5. Kết quả của từng chế độ
    print("\nKết quả cuối theo nhãn đã kiểm:")
    for ten, chuyen in (("chi phí", p - gh > cg), (f"ngân sách {k:.0%}", p > nguong_k)):
        dung = (d["gw"][i] == 0) if chuyen else (d["y"][i] == 0)
        print(f"  Chế độ {ten}: câu trả lời cuối {'ĐÚNG' if dung else 'SAI'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sid", help="mã một câu trong bộ chuẩn")
    ap.add_argument("--ngau-nhien", action="store_true", help="rút ngẫu nhiên một câu")
    ap.add_argument("--cg", type=float, default=0.1, help="chi phí một lượt chuyển lên, tính theo đơn vị một câu đúng")
    ap.add_argument("--k", type=float, default=0.3, help="ngân sách chuyển lên, tỉ lệ số câu")
    ap.add_argument("--alpha", type=float, default=0.1, help="mức sai cho phép khi từ chối")
    a = ap.parse_args()
    d = bo_chuan("da_kiem")
    if a.sid:
        mot_cau(d, a.sid, a.cg, a.k, a.alpha)
    elif a.ngau_nhien:
        mot_cau(d, str(np.random.default_rng().choice(d["sid"])), a.cg, a.k, a.alpha)
    else:
        for tinh_huong, sid in chon_vi_du(d):
            mot_cau(d, sid, a.cg, a.k, a.alpha, tinh_huong)


if __name__ == "__main__":
    main()
