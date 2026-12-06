"""Bước 3. Dựng lại các bảng kết quả từ dữ liệu từng câu và so từng byte với bảng trong kho, khoảng 1 phút.

Ý nghĩa: mọi con số của khóa luận nằm trong một bảng Markdown ở results/thesis/tables/viega/. Các bảng này do script
sinh ra từ kết quả lưu cho từng câu, không ai sửa tay. Bước này chạy lại năm script như vậy và kiểm tra bảng sinh ra
trùng từng byte với bảng đã có.

Cách làm an toàn: trước khi chạy, script chép bảng gốc ra bộ nhớ. Sau khi chạy, nếu bảng khác thì in chỗ khác và GHI
LẠI bảng gốc, nên kho không bị đổi dù kết quả thế nào. Không script nào ở đây chấm lại tập Chấm hay tập Dự trữ: chúng chỉ
đọc điểm đã lưu và làm phép tính mô tả.

    python DEMO/03_dung_lai_bang.py           # cả năm bảng, khoảng 1 phút, lâu nhất là bảng xác suất đáp án
    python DEMO/03_dung_lai_bang.py --nhanh   # bỏ bảng xác suất đáp án, khoảng 10 giây
"""
from __future__ import annotations

import difflib
import subprocess
import sys
import time

from _chung import GOC, tieu_de

# script -> (bảng nó ghi, phần của khóa luận dùng bảng đó)
VIEC = [
    ("scripts/auroc_meaning_13_11.py", "auroc_meaning_13_11.md", "Hình 4.5: một mức AUROC nghĩa là gì khi giữ 70% hoặc chuyển 30% câu"),
    ("scripts/agent_vs_rules_21_11.py", "agent_vs_rules_21_11.md", "Hình 4.10: tác tử so với quy tắc ngưỡng khi chi phí thay đổi, 50 lần chia đôi"),
    ("scripts/ladder_22_11.py", "ladder_22_11.md", "Bảng 4.10: giải lại tại chỗ trước khi chuyển lên"),
    ("scripts/analyze_agent_live2.py", "agent_live2.md", "Hình 4.9: lần chạy thật thứ hai của tác tử Kế hoạch"),
    ("scripts/p_sau_bang_01_12.py", "p_sau_01_12.md", "Bảng 4.6: dòng xác suất đáp án"),
]


def main() -> int:
    nhanh = "--nhanh" in sys.argv
    sai = 0
    for script, bang, y_nghia in VIEC:
        if nhanh and "p_sau" in script:
            continue
        tieu_de(f"{bang}  <-  {script}\n{y_nghia}")
        dich = GOC / "results/thesis/tables/viega" / bang
        goc = dich.read_bytes()                                   # bản trong kho, giữ lại để so và để khôi phục
        t0 = time.time()
        r = subprocess.run([sys.executable, str(GOC / script)], cwd=GOC, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  LỖI khi chạy script:\n{r.stderr[-2000:]}")
            dich.write_bytes(goc); sai += 1; continue
        moi = dich.read_bytes()
        if moi == goc:
            print(f"  Trùng từng byte với bảng trong kho ({len(goc):,} byte, {time.time() - t0:.1f} giây).")
        else:
            sai += 1
            print("  KHÁC bảng trong kho. Các dòng khác nhau:")
            for d in difflib.unified_diff(goc.decode().splitlines(), moi.decode().splitlines(), "trong kho", "vừa dựng", lineterm="", n=0):
                print("   ", d[:200])
            dich.write_bytes(goc)                                   # khôi phục bảng gốc
            print("  Đã ghi lại bảng gốc, kho không bị thay đổi.")
        # vài dòng đầu của bảng để người xem thấy nội dung
        dong = [d for d in goc.decode().splitlines() if d.startswith("|")][:4]
        print("  Vài dòng đầu của bảng:\n    " + "\n    ".join(x[:160] for x in dong))
    tieu_de("Kết luận")
    print("  Mọi bảng dựng lại đều trùng bảng trong kho." if sai == 0 else f"  {sai} bảng khác hoặc lỗi, xem ở trên.")
    return 1 if sai else 0


if __name__ == "__main__":
    sys.exit(main())
