"""Bộ phiếu để giáo viên Hóa kiểm mù đáp án chuẩn EXAMS-V (theo nhận xét của giảng viên, 01/12/2026).
Nhóm 1: 30 câu rút ngẫu nhiên trong 84 câu Hóa mà kiểm mù trước đó kết luận đáp án chuẩn sai.
Nhóm 2: 30 câu rút ngẫu nhiên trong toàn bộ câu Hóa của EXAMS-V, không phụ thuộc việc hai mô hình đồng ý; dùng để ước lượng tỉ lệ đáp án sai chung.
Hai nhóm được trộn và đánh số lại; phiếu chỉ có ảnh, không có đáp án chuẩn hay đáp án của mô hình.
python scripts/kiem_chuyen_gia_01_12.py -> thesis/kiem_dap_an_chuyen_gia/
"""
import argparse
import csv
import io
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image
from scipy.stats import beta

R = Path(__file__).resolve().parent.parent
OUT = R / "thesis/kiem_dap_an_chuyen_gia"
SEED = 20261201


def main():
    meta = {m["id"]: m for m in json.load(open(R / "results/thesis/viega/cache_02_11/exams_v_meta.json"))}
    au = json.load(open(R / "results/thesis/viega/label_audit_v1_0.json"))["examsv"]
    audit = {o["sid"]: o for o in au}
    wrong = sorted(o["sid"] for o in au if o["ket_luan"] == "ĐÁP ÁN CHUẨN SAI" and meta[o["sid"]]["subject"] == "Chemistry")
    chem = sorted(s for s, m in meta.items() if m["subject"] == "Chemistry")
    rng = random.Random(SEED)
    g1 = rng.sample(wrong, 30)
    g2 = rng.sample(chem, 30)  # toàn bộ câu Hóa, kể cả câu đã ở nhóm 1, để ước lượng không lệch
    grp = {s: "1" for s in g1}
    for s in g2:
        grp[s] = "1+2" if s in grp else "2"
    items = sorted(grp.items()); rng.shuffle(items)
    rng.shuffle(items)
    want = {s for s, _ in items}
    t = pq.read_table(R / "results/thesis/viega/exams_v_full/full_vqa-00001-of-00002.parquet", columns=["ID", "image"])
    img = {}
    for b in t.to_batches(max_chunksize=50):
        for r in b.to_pylist():
            if r["ID"] in want:
                img[r["ID"]] = r["image"]["bytes"]
    (OUT / "anh").mkdir(parents=True, exist_ok=True)
    rows = []
    for k, (s, g) in enumerate(items, 1):
        im = Image.open(io.BytesIO(img[s])).convert("RGB"); im.thumbnail((1400, 1400))
        im.save(OUT / "anh" / f"cau_{k:02d}.jpg", quality=85)
        a = audit.get(s, {})
        rows.append({"so": k, "sid": s, "nhom": g, "dap_an_chuan": meta[s]["key"], "qwen": a.get("qwen", ""), "gemini": a.get("gemini", ""),
                     "kiem_mu_truoc": a.get("toi_giai", ""), "ket_luan_truoc": a.get("ket_luan", ""), "ly_do_truoc": a.get("ly_do", "")})
    with open(OUT / "dap_an_niem_phong.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(OUT / "ket_qua_giao_vien.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["so", "dap_an_giao_vien", "muc_chac_chan", "ghi_chu"])
        for k in range(1, len(items) + 1):
            w.writerow([k, "", "", ""])
    tex = [r"\documentclass[12pt]{article}", r"\usepackage[utf8]{vietnam}", r"\usepackage{graphicx}", r"\usepackage[a4paper,margin=2cm]{geometry}",
           r"\usepackage{array}", r"\setlength{\parindent}{0pt}", r"\begin{document}", r"\begin{center}\Large Phiếu kiểm đáp án câu hỏi Hóa học\end{center}",
           r"Thầy cô vui lòng giải từng câu dưới đây và ghi đáp án đúng theo thứ tự phương án như trên ảnh: phương án đầu tiên là A, tiếp theo là B, C, D. "
           r"Nếu câu có lỗi, có nhiều đáp án đúng hoặc không có đáp án đúng, xin ghi rõ ở phần ghi chú. Mức chắc chắn: cao, vừa hoặc thấp. "
           r"Phiếu không ghi đáp án của bộ đề để việc kiểm tra được khách quan.\par", r"\bigskip"]
    for k in range(1, len(items) + 1):
        tex += [r"\noindent\begin{minipage}{\linewidth}", rf"\textbf{{Câu {k}}}\par\smallskip",
                rf"\includegraphics[width=\linewidth,height=0.55\textheight,keepaspectratio]{{anh/cau_{k:02d}.jpg}}\par\medskip",
                r"Đáp án đúng: \quad A \quad B \quad C \quad D \quad Câu lỗi \qquad Mức chắc chắn: cao \quad vừa \quad thấp\par\smallskip",
                r"Ghi chú: \hrulefill\par\bigskip", r"\end{minipage}", r"\par\vspace{6mm}"]
    tex += [r"\end{document}"]
    (OUT / "phieu_kiem.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(len(items), "câu; nhóm 1:", len(g1), "nhóm 2:", len(g2), "; trong nhóm 2 có", sum(s in set(wrong) for s in g2), "câu thuộc danh sách nghi sai")


def cp(k, n):
    return (beta.ppf(.025, k, n - k + 1) if k else 0.0, beta.ppf(.975, k + 1, n - k) if k < n else 1.0)


def cham():
    """Sau khi giáo viên điền ket_qua_giao_vien.csv: so với đáp án chuẩn và với kiểm mù trước đó."""
    key = {r["so"]: r for r in csv.DictReader(open(OUT / "dap_an_niem_phong.csv", encoding="utf-8"))}
    gv = {r["so"]: r for r in csv.DictReader(open(OUT / "ket_qua_giao_vien.csv", encoding="utf-8")) if r["dap_an_giao_vien"].strip()}
    out = ["# Kết quả kiểm của giáo viên", ""]
    for g, nm in (("1", "Nhóm 1: câu kiểm mù trước kết luận đáp án chuẩn sai"), ("2", "Nhóm 2: câu Hóa rút ngẫu nhiên")):
        rs = [(key[k], gv[k]) for k in gv if g in key[k]["nhom"].split("+")]
        rs = [(a, b) for a, b in rs if b["dap_an_giao_vien"].strip().upper() in "ABCD"]
        n = len(rs); sai = sum(b["dap_an_giao_vien"].strip().upper() != a["dap_an_chuan"] for a, b in rs)
        lo, hi = cp(sai, n) if n else (0, 0)
        out.append(f"- {nm}: {n} câu giáo viên kết luận được; đáp án chuẩn khác đáp án giáo viên ở {sai} câu = {sai / max(n, 1):.1%}, KTC 95% [{lo:.1%}; {hi:.1%}].")
        if g == "1":
            dong = sum(b["dap_an_giao_vien"].strip().upper() == a["kiem_mu_truoc"] for a, b in rs)
            out.append(f"  Giáo viên trùng đáp án của lần kiểm mù trước ở {dong}/{n} câu.")
    print("\n".join(out)); (OUT / "ket_qua_cham.md").write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cham", action="store_true")
    cham() if ap.parse_args().cham else main()
