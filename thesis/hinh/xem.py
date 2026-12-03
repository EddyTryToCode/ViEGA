"""Biên dịch một hình trong tệp thử (thu.tex) và xuất PNG đã cắt viền để soát bằng mắt.
Dùng: python xem.py ten_hinh [ten_hinh ...]. Ảnh ra thư mục nháp; in đường dẫn."""
import subprocess
import sys
from pathlib import Path

import fitz
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path("/tmp/claude-1000/-home-host-vmmu-thesis/07501a61-1583-40ef-aa8c-0bd0913230e3/scratchpad/hinh")
OUT.mkdir(parents=True, exist_ok=True)
for name in sys.argv[1:]:
    job = f"thu_{name}"
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-jobname={job}",
                        f"\\def\\hinh{{{name}}}\\input{{thu}}"], cwd=HERE, capture_output=True, text=True, errors="replace")
    log = r.stdout
    if r.returncode:
        i = log.find("\n!")
        print(name, "LỖI:", log[i:i + 800]); continue
    warn = [l for l in log.splitlines() if "Overfull" in l or "Underfull \\hbox" in l]
    page = fitz.open(HERE / f"{job}.pdf")[0]
    pix = page.get_pixmap(dpi=110)
    a = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]
    ys, xs = np.where(a.min(axis=2) < 250)
    box = fitz.Rect(xs.min() - 6, ys.min() - 6, xs.max() + 6, ys.max() + 6) * (72 / 110)
    page.get_pixmap(dpi=110, clip=box).save(OUT / f"{name}.png")
    print(OUT / f"{name}.png", f"{box.width / 72 * 2.54:.1f} x {box.height / 72 * 2.54:.1f} cm", *warn[:2])
    for ext in ("pdf", "log", "aux"):
        (HERE / f"{job}.{ext}").unlink(missing_ok=True)
