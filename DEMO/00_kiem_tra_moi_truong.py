"""Bước 0. Kiểm tra môi trường trước buổi demo, chạy khoảng 2 giây.

Script trả lời bốn câu hỏi:
  1. Python và các thư viện cần thiết đã có đủ chưa, phiên bản có khớp requirements.txt không.
  2. Các tệp kết quả mà demo đọc có nằm trong kho không. Chúng được đưa lên git cùng mã nguồn.
  3. Mã nguồn đang ở commit nào. Đây là thông tin nên nói khi trình bày.
  4. Những phần nào KHÔNG chạy được trên máy này và vì sao: dữ liệu ảnh, GPU, khóa API.

Script không sửa tệp nào. Lỗi thiếu thư viện được in ra kèm lệnh cài đặt.

    python DEMO/00_kiem_tra_moi_truong.py
"""
from __future__ import annotations

import importlib
import platform
import subprocess
import sys

from _chung import GOC, tieu_de

# Thư viện bắt buộc cho mọi demo CPU. Tên trong requirements.txt -> tên module khi import.
BAT_BUOC = {"numpy": "numpy", "scipy": "scipy", "scikit-learn": "sklearn", "pandas": "pandas", "pyarrow": "pyarrow",
            "matplotlib": "matplotlib", "pytest": "pytest", "pillow": "PIL"}
# Thư viện chỉ cần cho phần chạy lại mô hình trên GPU, không cần cho demo.
TUY_CHON = {"torch": "torch", "transformers": "transformers", "huggingface_hub": "huggingface_hub"}

# Các tệp kết quả mà các script demo đọc. Thiếu tệp nào thì demo tương ứng không chạy.
TEP_CAN = [
    "results/thesis/viega/final_bench_v1_0_scores.npz",   # điểm từng câu, nhãn đã kiểm (bước 2, 4, 5, 6, 9)
    "results/thesis/viega/final_v1_scores.npz",           # cùng điểm, nhãn theo đáp án gốc
    "results/thesis/viega/label_audit_v1_0.json",         # kết quả kiểm tra đáp án chuẩn
    "results/thesis/viega/test_02_11/p0.jsonl",           # lời giải của Qwen trên phần Chấm
    "results/thesis/viega/agent_native/full/memory.npz",  # bộ nhớ của tác tử Kế hoạch (bước 7)
    "results/thesis/viega/agent_native/full/agent.json",  # giá V, R của tác tử
    "results/thesis/agent_live/episodes.jsonl",           # nhật ký lần chạy thật thứ nhất (bước 8)
    "results/thesis/agent_live2/episodes.jsonl",          # nhật ký lần chạy thật thứ hai
    "results/thesis/agent_live2/qwen_records.jsonl",      # lời giải và câu trả lời Gemini của lần chạy đó (bước 12)
    "results/thesis/agent_live2/gemini_records.jsonl",
    "results/w3_qwen3vl_baseline_thinking/predictions.jsonl",  # lần chạy đủ 2.548 câu VMMU (bước 11)
    "results/thesis/labels/annotation_final_v2.csv",      # nhãn loại lỗi của 100 câu sai (bước 11)
    "thesis/kiem_dap_an_chuyen_gia/ket_qua_giao_vien.csv",  # phiếu chuyên gia Hóa (bước 11)
    "results/thesis/tables/viega/final_bench_v1_0.md",    # bảng kết quả gốc để so
]


def phien_ban_yeu_cau() -> dict:
    """Đọc phiên bản ghim trong requirements.txt, ví dụ numpy==2.2.5 -> {'numpy': '2.2.5'}."""
    out = {}
    for line in (GOC / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            ten, pb = line.split("==", 1)
            out[ten.strip().lower()] = pb.strip()
    return out


def main() -> int:
    loi = 0
    tieu_de("1. Python và thư viện")
    print(f"Python {platform.python_version()} ({sys.executable})")
    if sys.version_info[:2] != (3, 10):
        print("  Lưu ý: kho được phát triển trên Python 3.10. Phiên bản khác thường vẫn chạy được phần demo CPU.")
    yeu_cau = phien_ban_yeu_cau()
    for ten, mod in {**BAT_BUOC, **TUY_CHON}.items():
        bat_buoc = ten in BAT_BUOC
        try:
            m = importlib.import_module(mod)
            pb = getattr(m, "__version__", "?")
            ghim = yeu_cau.get(ten.lower())
            lech = f"   (requirements ghim {ghim})" if ghim and ghim != pb else ""
            print(f"  có    {ten:<16} {pb}{lech}")
        except ImportError:
            print(f"  THIẾU {ten:<16} {'bắt buộc' if bat_buoc else 'chỉ cần khi chạy lại mô hình'}")
            loi += bat_buoc
    if loi:
        print("\n  Cài thư viện còn thiếu: pip install -r requirements.txt")

    tieu_de("2. Tệp kết quả mà demo đọc")
    for t in TEP_CAN:
        p = GOC / t
        ok = p.exists()
        print(f"  {'có   ' if ok else 'THIẾU'} {t}  {p.stat().st_size / 1e6:.1f} MB" if ok else f"  THIẾU {t}")
        loi += not ok

    tieu_de("3. Phiên bản mã nguồn")
    try:
        commit = subprocess.run(["git", "-C", str(GOC), "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout.strip()
        sach = subprocess.run(["git", "-C", str(GOC), "status", "--porcelain", "--", "src", "scripts", "results"],
                              capture_output=True, text=True).stdout.strip()
        print(f"  commit: {commit}")
        print("  src/, scripts/, results/ không có thay đổi chưa commit" if not sach else "  Có thay đổi chưa commit trong src/, scripts/ hoặc results/:\n" + sach)
    except FileNotFoundError:
        print("  Không có git, có lẽ kho được tải dạng zip. Demo vẫn chạy được.")

    tieu_de("4. Những phần không chạy được trên máy này")
    co_du_lieu = any((GOC / "data/data").glob("full_vqa-*.parquet"))
    print(f"  Ảnh đề VMMU (data/data/*.parquet): {'đã tải' if co_du_lieu else 'chưa tải'}."
          + ("" if co_du_lieu else " Chỉ cần cho bước 10 xem ảnh câu hỏi và 5 kiểm thử dùng dữ liệu; tải bằng DEMO/tai_du_lieu_vmmu.sh"))
    bo_dem = GOC / "results/thesis/viega/explore_reserve_cache.pkl"
    print(f"  Bộ đệm trạng thái ẩn cho bước 13 ({bo_dem.relative_to(GOC)}, 168 MB, không có trên git): "
          + ("có." if bo_dem.exists() else "không có; bước 13 sẽ bỏ qua."))
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không có"
        vram = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
        print(f"  GPU: {gpu}" + (f", {vram:.0f} GB" if vram else ""))
        print("  Chạy lại Qwen3-VL-8B-Thinking cần GPU khoảng 8 GB trở lên với bản 4-bit và nhiều giờ cho vài trăm câu;\n  demo không làm việc này, xem DEMO/CHAY_LAI_MO_HINH.md.")
    except ImportError:
        print("  Không có torch: không đọc được trạng thái ẩn. Demo CPU không cần torch.")
    print("  Khóa Gemini: demo không gọi Gemini. Câu trả lời của Gemini được đọc từ tệp đã lưu.")

    tieu_de("Kết luận")
    print("  Môi trường đủ để chạy toàn bộ demo CPU." if loi == 0 else f"  Có {loi} mục bắt buộc còn thiếu, xem ở trên.")
    return 1 if loi else 0


if __name__ == "__main__":
    sys.exit(main())
