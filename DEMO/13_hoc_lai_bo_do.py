"""Bước 13. Học lại năm công cụ giám sát và bộ gộp trên CPU, ra đúng điểm đã lưu, khoảng 1 phút. Cần bộ đệm trạng thái ẩn.

Các bước 2 đến 6 đọc điểm đã lưu trong results/thesis/viega/final_bench_v1_0_scores.npz. Bước này cho thấy các điểm đó
không phải số ghi tay: nó học lại từ đầu Dò-trước, Dò-sau, entropy kiểu DeepConf, số token, chữ của lời giải và hai bộ
gộp, rồi so với điểm đã lưu. Mã học là mã của khóa luận, gọi trực tiếp, không chép lại:
  scripts/final_bench_v1_0.py     audit, relabel: sửa nhãn ở các câu kiểm độc lập kết luận đáp án chuẩn sai;
  scripts/score_reserve_07_11.py  fit_tools: học từng công cụ trên phần Học và Chọn, học chéo theo đề;
                                  head: bộ gộp, hồi quy logistic trên điểm học chéo của các công cụ.
Chỉ vài dòng ghép dữ liệu được chép từ hàm main của final_bench_v1_0.py, vì hàm đó còn ghi bảng ra đĩa.

Chuỗi tái lập của tầng giám sát:
  mô hình trên GPU -> trạng thái ẩn của mọi lời giải, khoảng 19 GB, scripts/extract_states.py
  -> trạng thái ở lớp và vị trí đọc của từng câu, cùng đặc trưng entropy, chữ lời giải và P(True): bộ đệm 168 MB,
     results/thesis/viega/explore_reserve_cache.pkl
  -> học các công cụ và bộ gộp trên CPU: bước này
  -> final_bench_v1_0_scores.npz -> các bảng và hình của Mục 4.3 và 4.4: bước 2 đến 6.
Hai tệp đầu quá lớn để đưa lên git. Nếu máy không có bộ đệm, bước này in lý do rồi bỏ qua.
Tự chấm không phải công cụ học: điểm của nó là −logit P(True) đọc thẳng từ mô hình, nằm sẵn trong bộ đệm.

    python DEMO/13_hoc_lai_bo_do.py
"""
from __future__ import annotations

import contextlib
import io
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from _chung import GOC, tieu_de

BO_DEM = GOC / "results/thesis/viega/explore_reserve_cache.pkl"
# Bảng 4.6, cột Tổng hợp với nhãn đã kiểm, cùng các giá trị bước 2 kiểm
BANG_46 = [("Số token", "token", "0.671"), ("Entropy kiểu DeepConf", "entropy", "0.749"), ("Dò-trước", "pre", "0.735"),
           ("Chữ của lời giải", "text", "0.802"), ("Tự chấm", "self", "0.780"), ("Dò-sau", "end", "0.808"),
           ("Bộ gộp ba công cụ", "P0", "0.808"), ("Bộ gộp năm công cụ", "P1", "0.832")]


def ng(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def main() -> int:
    tieu_de("Bước 13. Học lại các công cụ giám sát và bộ gộp từ trạng thái ẩn đã trích")
    if not BO_DEM.exists():
        print(f"  Bỏ qua: máy này không có bộ đệm {BO_DEM.relative_to(GOC)}, khoảng 168 MB, không có trên git.")
        print("  Bộ đệm được dựng từ trạng thái ẩn khoảng 19 GB, xem DEMO/CHAY_LAI_MO_HINH.md.")
        return 0
    argv, sys.argv = sys.argv, sys.argv[:1]      # explore_reserve_08_11 đọc đường dẫn bộ đệm từ sys.argv khi nạp
    sys.path[:0] = [str(GOC / "scripts"), str(GOC)]
    import final_bench_v1_0 as FB                # noqa: E402  nạp mô-đun không ghi gì ra đĩa
    sys.argv = argv
    E, S = FB.E, FB.S
    t0 = time.time()

    # Ghép dữ liệu như final_bench_v1_0.py, hàm main, dòng 45-56
    dev, mmr, te, Ev, Q, G = E.load()
    G19 = E.jl(GOC / "results/thesis/runs/E19/gemini_flash/C0/predictions.jsonl"); nz = E.nz; fix, drop = FB.audit()
    vi, en = te["src"] == "test_vi", te["src"] == "test_en"; old = S.take(te, en)
    old["gem"] = np.array([float(nz(Q[s]) != nz(G19[s])) if s in G19 and nz(Q[s]) and nz(G19[s]) else np.nan for s in old["sid"]])
    old["gw"] = np.array([float(S.P.wr(G19[s])) if s in G19 else np.nan for s in old["sid"]])
    phan = {"VMMU": S.take(te, vi), "EXAMS-V": S.cat(old, Ev), "MMMU-Pro": mmr}
    nhan = {k: FB.relabel(D, fix, drop)[0] for k, D in phan.items()}
    hoc = FB.relabel(dev, fix, drop)[0]
    cham = S.cat(nhan["VMMU"], nhan["EXAMS-V"], nhan["MMMU-Pro"])
    print(f"  Dữ liệu học, phần Học và Chọn: {ng(len(hoc['y']))} lời giải. Câu chấm: {ng(len(cham['y']))} câu.")
    print(f"  Mỗi lời giải có trạng thái ẩn {hoc['end'].shape[1]} chiều ở vị trí đọc của Dò-trước và của Dò-sau.")

    luu = np.load(GOC / "results/thesis/viega/final_bench_v1_0_scores.npz", allow_pickle=True)
    if not (luu["sid"] == cham["sid"]).all():
        print("  KHÁC: thứ tự câu chấm không trùng tệp điểm đã lưu."); return 1

    t1 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):    # fit_tools in tên từng công cụ khi học xong; không cần ở đây
        oof, ev = S.fit_tools(hoc, cham)
        P0, _ = S.head(oof, ev, hoc, FB.NO_READ)
        P1, _ = S.head(oof, ev, hoc, FB.ONE_READ)
    print(f"  Học xong năm công cụ và hai bộ gộp sau {time.time() - t1:.0f} giây.")
    moi = {**{k: ev[k] for k in ("token", "entropy", "pre", "text", "self", "end")}, "P0": P0, "P1": P1}

    tieu_de("So điểm vừa học với điểm đã lưu, rồi AUROC trên 1.612 câu VMMU và EXAMS-V")
    m = np.isin(luu["set"], ["VMMU", "EXAMS-V"]) & np.isfinite(luu["P1"]); y = luu["y"][m]
    ok = True
    print(f"  {'Công cụ':<24} {'lệch lớn nhất':>14} {'AUROC học lại':>14}   khóa luận")
    for ten, k, bai in BANG_46:
        cu = luu[k if k.startswith("P") else "tool_" + k]; a = moi[k]
        cung_nan = bool((np.isfinite(a) == np.isfinite(cu)).all())
        f = np.isfinite(a) & np.isfinite(cu); lech = float(np.max(np.abs(a[f] - cu[f])))
        auc = f"{roc_auc_score(y, a[m]):.3f}"
        dat = cung_nan and lech < 1e-8 and auc == bai; ok &= dat
        print(f"  {ten:<24} {lech:>14.1e} {auc:>14}   {bai}   {'khớp' if dat else 'KHÁC'}")
    print("\n  Lệch lớn nhất cỡ 1e-11 là sai số làm tròn của phép tính dấu phẩy động, không phải khác biệt của mô hình.")
    tieu_de("Kết luận")
    print(f"  {'Học lại trên CPU ra đúng điểm đã lưu của mọi công cụ và hai bộ gộp' if ok else 'CÓ CHỖ KHÔNG KHỚP, xem ở trên'},"
          f" tổng {time.time() - t0:.0f} giây.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
