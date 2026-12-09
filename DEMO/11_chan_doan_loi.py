"""Bước 11. Chẩn đoán lỗi, Mục 4.2 của khóa luận, tính lại từ kết quả lưu cho từng câu, khoảng 20 giây.

Mục 4.2 trả lời câu hỏi nghiên cứu 1: mô hình sai vì đâu, và đáp án chuẩn của bộ đề sai bao nhiêu. Bước này tính lại
các con số của mục đó từ các tệp lưu từng câu trong kho. Mỗi dòng in giá trị tính lại, giá trị trong khóa luận và chữ
"khớp" hoặc "KHÁC". Hai bảng do script sinh ra được dựng lại và so từng byte như bước 3, sau đó bản gốc được ghi lại.

  A. 210 câu tập phát triển: lần chạy gốc, lần chạy lại cùng cấu hình, bốn biến thể đầu vào, kiểm định McNemar.
  B. Loại lỗi của 100 câu sai đã gán nhãn, ô trái của Hình 4.3.
  C. Năm cách sửa trên 65 câu sai, ô phải của Hình 4.3: scripts/analyze_i134.py dựng lại interventions_i134.md.
  D. Lời giải dùng hết 12.000 token trên 2.548 câu VMMU.
  E. Kiểm đáp án chuẩn trên các câu nghi sai, Bảng 4.4, và môn Hóa của tập Dự trữ.
  F. Chuyên gia Hóa giải lại hai mẫu 30 câu khi không thấy đáp án.
  G. Nhóm lỗi theo hành động, Bảng 4.5: scripts/diag_action_10_11.py dựng lại diag_action_10_11.md.

Những gì bước này không làm lại, và vì sao:
  - Lời giải của mô hình: cần GPU. Chạy lại ở nhiệt độ 0 cũng không cho cùng lời giải: dòng A3 cho thấy 32 trong 210 câu
    đổi kết quả giữa hai lần chạy cùng cấu hình. Vì vậy mọi so sánh trong Mục 4.2 lấy lần chạy lại làm mốc và dùng kiểm
    định ghép cặp, và các lời giải được lưu lại để mọi phép tính sau đó lặp lại được.
  - Nhãn loại lỗi, kết luận kiểm đáp án và phiếu của chuyên gia: đây là ghi chép của người, được lưu nguyên trong kho.
    Bước này đếm lại và làm lại kiểm định trên chính các ghi chép đó.

    python DEMO/11_chan_doan_loi.py
"""
from __future__ import annotations

import csv
import difflib
import json
import subprocess
import sys
from collections import Counter

import numpy as np
from scipy.stats import beta, binomtest

from _chung import GOC, KET_QUA, tieu_de

BANG = GOC / "results/thesis/tables/viega"
KHOP: list[bool] = []    # kết quả từng phép so: con số hoặc bảng
BANG_TRUNG: list[bool] = []


def so(x: float, chu_so: int = 1) -> str:
    """Viết số theo khóa luận: dấu phẩy thập phân."""
    return f"{x:.{chu_so}f}".replace(".", ",")


def pt(x: float, chu_so: int = 1) -> str:
    return so(100 * x, chu_so) + "%"


def nghin(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def dong(ten: str, tinh: str, bai: str) -> None:
    KHOP.append(tinh == bai)
    print(f"  {ten:<50} {tinh:>21}   khóa luận {bai:>21}   {'khớp' if tinh == bai else 'KHÁC'}")


def jl(duong: str) -> dict:
    with open(GOC / duong, encoding="utf-8") as f:
        return {r["sample_id"]: r for r in map(json.loads, f)}


def dung(r: dict) -> bool:
    return bool(r.get("is_correct"))


def mcnemar(u: int, d: int) -> float:
    """McNemar chính xác: kiểm định nhị thức trên các câu đổi kết quả, u câu sai thành đúng, d câu đúng thành sai."""
    return binomtest(u, u + d).pvalue


def holm(p: dict) -> dict:
    """Hiệu chỉnh Holm cho nhiều phép so cùng lúc."""
    out, truoc = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda z: z[1])):
        truoc = max(truoc, min(1.0, (len(p) - i) * v)); out[k] = truoc
    return out


def clopper_pearson(k: int, n: int) -> tuple:
    """Khoảng tin cậy 95% chính xác cho tỉ lệ k/n."""
    return (beta.ppf(.025, k, n - k + 1) if k else 0.0, beta.ppf(.975, k + 1, n - k) if k < n else 1.0)


def dung_lai(script: str, bang: list[str], doi_so: tuple = ()) -> str:
    """Chạy script sinh bảng, so từng byte với bản trong kho, rồi ghi lại bản gốc. Trả về nội dung bảng gốc đầu tiên."""
    dich = [BANG / b for b in bang]
    goc = [d.read_bytes() for d in dich]
    r = subprocess.run([sys.executable, str(GOC / script), *doi_so], cwd=GOC, capture_output=True, text=True)
    moi = [d.read_bytes() for d in dich]
    for d, g in zip(dich, goc):
        d.write_bytes(g)                                 # kho không bị đổi dù kết quả thế nào
    if r.returncode != 0:
        print(f"  LỖI khi chạy {script}:\n{r.stderr[-1500:]}"); BANG_TRUNG.append(False)
        return goc[0].decode()
    for d, g, m in zip(dich, goc, moi):
        BANG_TRUNG.append(g == m)
        print(f"  {d.name}: {'trùng từng byte với bản trong kho' if g == m else 'KHÁC bản trong kho'} ({len(g):,} byte)")
        if g != m:
            for x in difflib.unified_diff(g.decode().splitlines(), m.decode().splitlines(), "trong kho", "vừa dựng", lineterm="", n=0):
                print("    ", x[:200])
    return goc[0].decode()


def phan_a() -> None:
    tieu_de("A. 210 câu tập phát triển: mô hình yếu ở hiểu hình hơn ở đọc chữ")
    goc = jl("results/w3_qwen3vl_baseline_thinking/predictions.jsonl")     # lần chạy đủ VMMU, cũng là lần chạy gốc
    lai = {s: dung(r) for s, r in jl("results/thesis/runs/E1/thinking/C0/predictions.jsonl").items()}   # chạy lại, cùng cấu hình
    ids = [s for s in lai if s in goc]
    g0 = np.array([dung(goc[s]) for s in ids]); l0 = np.array([lai[s] for s in ids])
    dong("A1. Lần chạy gốc, số câu đúng", f"{g0.sum()}/{len(ids)}", "145/210")
    dong("A1. Lần chạy gốc, độ chính xác", pt(g0.mean()), "69,0%")
    dong("A2. Chạy lại cùng cấu hình, nhiệt độ 0", pt(l0.mean()), "63,3%")
    dong("A3. Số câu đổi kết quả giữa hai lần chạy", str(int((g0 != l0).sum())), "32")
    # Mỗi biến thể so với lần chạy lại trên cùng câu: (thư mục, tên, cách in, giá trị khóa luận, p khóa luận, số chữ số của p)
    bien_the = [("C4__human", "A4. Chỉ chữ, bỏ ảnh", "dung", "48,6%", "0,001", 3),
                ("C3__human", "A5. Chữ + mô tả hình bằng lời, bỏ ảnh", "dung", "71,0%", "0,023", 3),
                ("C1__human", "A6. Ảnh + chữ của đề do người gõ", "hieu", "+2,9 điểm", "0,48", 2)]
    for thu_muc, ten, cach, bai, bai_p, cs in bien_the:
        x = {s: dung(r) for s, r in jl(f"results/thesis/runs/E1/thinking/{thu_muc}/predictions.jsonl").items()}
        c = [s for s in lai if s in x]
        u = sum(x[s] and not lai[s] for s in c); d = sum(lai[s] and not x[s] for s in c)
        acc = np.mean([x[s] for s in c]); hieu = 100 * (acc - np.mean([lai[s] for s in c]))
        dong(ten, pt(acc) if cach == "dung" else f"{'+' if hieu >= 0 else ''}{so(hieu)} điểm", bai)
        dong(f"    McNemar so với chạy lại, +{u}/−{d} câu", "p = " + so(mcnemar(u, d), cs), "p = " + bai_p)


def phan_b() -> None:
    tieu_de("B. Loại lỗi của 100 câu sai đã gán nhãn, ô trái Hình 4.3")
    rows = list(csv.DictReader(open(GOC / "results/thesis/labels/annotation_final_v2.csv", encoding="utf-8-sig")))
    giu = [r for r in rows if r["in_primary"] == "True"]; loai = [r for r in rows if r["in_primary"] != "True"]

    def ly_do(r: dict) -> str:   # thứ tự xét như mô tả trong khóa luận
        if r["primary_failure"] == "NOT_A_MODEL_FAILURE":
            return "không phải lỗi mô hình"
        if r["primary_failure"] == "UNCERTAIN":
            return "không đủ căn cứ"
        if r["review_item"] == "amb":
            return "người duyệt đánh dấu mơ hồ"
        return "đáp án chuẩn chưa kiểm chứng"

    c = Counter(ly_do(r) for r in loai)
    dong("B1. Số câu sai được gán loại lỗi", str(len(rows)), "100")
    dong("B2. Bị loại khỏi phân tích chính", str(len(loai)), "42")
    for k, bai in (("không phải lỗi mô hình", "12"), ("không đủ căn cứ", "20"), ("đáp án chuẩn chưa kiểm chứng", "8"),
                   ("người duyệt đánh dấu mơ hồ", "2")):
        dong(f"    {k}", str(c[k]), bai)
    h = Counter(r["family"] for r in giu)
    dong("B3. Còn lại trong phân tích chính", str(len(giu)), "58")
    for k, ten, bai in (("KNOWLEDGE", "thiếu kiến thức", "24"), ("VISUAL_EVIDENCE", "đọc sai hình", "19"),
                        ("NON_CONVERGENCE", "không hội tụ", "8"), ("REASONING", "suy luận sai", "3"),
                        ("INTEGRATION", "đọc sai chữ", "1"), ("OTHER", "khác", "3")):
        dong(f"    {ten}", str(h[k]), bai)


def phan_c() -> None:
    tieu_de("C. Năm cách sửa trên 65 câu sai, ô phải Hình 4.3: chưa cách nào hơn rõ một lần chạy lại")
    md = dung_lai("scripts/analyze_i134.py", ["interventions_i134.md"])
    ten = {"I1": "Nhắc chốt đáp án", "I2": "Khung lập luận", "I3": "Tự đọc chữ", "I4": "Tự phóng to", "I5": "Tự mô tả ảnh"}
    hang = {}
    for x in md.splitlines():
        o = [t.strip() for t in x.strip("|").split("|")]
        if len(o) == 6 and o[0] in ten and o[1] == "65":           # bảng hồi phục trên câu sai
            u, d = o[4].lstrip("+").split("/−")
            hang[o[0]] = (int(o[2].split()[0]), int(o[3].split()[0]), int(u), int(d))
    p = {k: mcnemar(v[2], v[3]) for k, v in hang.items()}; ph = holm(p)
    print(f"\n  {'Cách sửa':<20} {'sửa được':>10} {'chạy lại':>10} {'+/−':>7} {'p':>7} {'p Holm':>7}")
    for k, (dd, ll, u, d) in hang.items():
        print(f"  {ten[k]:<20} {pt(dd / 65):>10} {pt(ll / 65):>10} {f'+{u}/−{d}':>7} {so(p[k], 3):>7} {so(ph[k], 3):>7}")
    print()
    dong("C1. Chạy lại sửa được", pt(hang["I3"][1] / 65), "15,4%")
    dong("C2. Tự đọc chữ của đề rồi giải lại", pt(hang["I3"][0] / 65), "30,8%")
    dong("C3. p so với chạy lại", "p = " + so(p["I3"], 3), "p = 0,041")
    dong("C4. p sau hiệu chỉnh Holm trên năm cách sửa", "p = " + so(ph["I3"], 2), "p = 0,21")
    chinh = next(x for x in md.splitlines() if x.startswith("| Chính"))
    o = [t.strip() for t in chinh.strip("|").split("|")]
    dong("C5. Cách sửa khớp loại lỗi đã chẩn đoán", o[2].split()[0], "11/30")
    dong("C6. Cách sửa không khớp loại lỗi", o[3].split()[0], "29/90")


def phan_d() -> None:
    tieu_de("D. Lời giải dùng hết 12.000 token là một dấu hiệu lỗi mạnh")
    b = jl("results/w3_qwen3vl_baseline_thinking/predictions.jsonl")
    c = np.array([dung(r) for r in b.values()]); t = np.array([r.get("completion_tokens") or 0 for r in b.values()])
    het = t >= 12000
    dong("D1. Số câu VMMU của lần chạy đủ", nghin(len(c)), "2.548")
    dong("D2. Độ chính xác", pt(c.mean()), "66,2%")
    dong("D3. Số lời giải dùng hết 12.000 token", str(int(het.sum())), "648")
    dong("D4. Tỉ lệ lời giải dùng hết ngân sách", pt(het.mean()), "25,4%")
    dong("D5. Độ chính xác của nhóm dùng hết ngân sách", pt(c[het].mean()), "38,1%")
    dong("D6. Độ chính xác của các lời giải còn lại", pt(c[~het].mean()), "75,8%")
    dong("D7. Phần của nhóm này trong số câu sai", pt((~c & het).sum() / (~c).sum()), "46,6%")
    dong("D8. Phần của nhóm này trong tổng số token", pt(t[het].sum() / t.sum(), 0), "63%")


def phan_e() -> None:
    tieu_de("E. Đáp án chuẩn sai khác hẳn nhau giữa các bộ đề, Bảng 4.4")
    print("  Mỗi ô: câu nghi sai / đáp án chuẩn sai / đáp án chuẩn đúng / câu lỗi đề / chưa chắc\n")
    au = json.load(open(GOC / "results/thesis/viega/label_audit_v1_0.json", encoding="utf-8"))
    mm = json.load(open(GOC / "results/thesis/viega/label_audit_mmmu_12_11.json", encoding="utf-8"))
    mm = mm if isinstance(mm, list) else next(v for v in mm.values() if isinstance(v, list))

    def o(ds: list) -> str:
        k = Counter(x["ket_luan"] for x in ds)
        return " / ".join(str(v) for v in (len(ds), k["ĐÁP ÁN CHUẨN SAI"], k["ĐÁP ÁN CHUẨN ĐÚNG"],
                                            sum(n for t, n in k.items() if "HỎNG" in t), k["CHƯA CHẮC"]))

    dong("E1. VMMU, ba phần", o(au["vmmu"]), "30 / 15 / 5 / 1 / 9")
    dong("E2. EXAMS-V, 1.195 câu", o(au["examsv"]), "113 / 103 / 2 / 0 / 8")
    dong("E3. MMMU-Pro, phần Chấm", o(mm), "24 / 7 / 3 / 5 / 9")
    sai = [x for x in au["examsv"] if x["ket_luan"] == "ĐÁP ÁN CHUẨN SAI"]
    dong("E4. EXAMS-V: đáp án chuẩn sai thuộc môn Hóa", f"{sum('_Chemistry_' in x['sid'] for x in sai)}/{len(sai)}", "84/103")
    goc = np.load(GOC / "results/thesis/viega/final_v1_scores.npz", allow_pickle=True)        # nhãn theo đáp án gốc
    kiem = np.load(GOC / "results/thesis/viega/final_bench_v1_0_scores.npz", allow_pickle=True)  # nhãn đã kiểm
    y0 = dict(zip(goc["sid"], goc["y"])); y1 = dict(zip(kiem["sid"], kiem["y"]))
    hoa = [s for s in json.load(open(GOC / "results/thesis/viega/reserve_order_07_11.json")) if "Chemistry" in s]
    dong(f"E5. Hóa, tập Dự trữ, {len(hoa)} câu: Qwen sai, đáp án gốc", pt(np.mean([y0[s] for s in hoa])), "50,3%")
    dong("E6.   cùng các câu, theo nhãn đã kiểm", pt(np.mean([y1[s] for s in hoa])), "19,0%")


def phan_f() -> None:
    tieu_de("F. Chuyên gia Hóa giải lại hai mẫu câu, phiếu chỉ có ảnh câu hỏi")
    thu_muc = GOC / "thesis/kiem_dap_an_chuyen_gia"
    khoa = {r["so"]: r for r in csv.DictReader(open(thu_muc / "dap_an_niem_phong.csv", encoding="utf-8"))}
    gv = {r["so"]: r for r in csv.DictReader(open(thu_muc / "ket_qua_giao_vien.csv", encoding="utf-8"))}
    print("  dap_an_niem_phong.csv: đáp án chuẩn và kết luận kiểm trước, niêm phong khi in phiếu.")
    print("  ket_qua_giao_vien.csv: đáp án và mức chắc chắn chuyên gia ghi trên phiếu đã giải.\n")
    dong("F1. Số câu trên phiếu, hai mẫu có câu chung", str(len(khoa)), "58")
    for nhom, bai_sai, bai_kc in (("1", "30/30", "[88,4%; 100,0%]"), ("2", "9/30", "[14,7%; 49,4%]")):
        ds = [k for k in khoa if nhom in khoa[k]["nhom"].split("+")]
        khac = [k for k in ds if gv[k]["dap_an_giao_vien"].strip().upper() != khoa[k]["dap_an_chuan"]]
        lo, hi = clopper_pearson(len(khac), len(ds))
        mo_ta = "30 câu rút trong 84 câu Hóa bị kết luận sai" if nhom == "1" else "30 câu rút ngẫu nhiên trong mọi câu Hóa"
        print(f"  F{int(nhom) + 1}. Mẫu {nhom}: {mo_ta}")
        dong("    đáp án chuẩn khác đáp án chuyên gia", f"{len(khac)}/{len(ds)}", bai_sai)
        dong("    khoảng tin cậy 95% Clopper-Pearson", f"[{pt(lo)}; {pt(hi)}]", bai_kc)
        if nhom == "1":
            trung = sum(gv[k]["dap_an_giao_vien"].strip().upper() == khoa[k]["kiem_mu_truoc"] for k in ds)
            muc = Counter(gv[k]["muc_chac_chan"].strip() for k in ds)
            dong("    trùng kết luận của lần kiểm trước", f"{trung}/{len(ds)}", "30/30")
            dong("    mức chắc chắn cao / vừa", f"{muc['cao']} / {muc['vừa']}", "27 / 3")
        else:
            bat = sum(khoa[k]["ket_luan_truoc"] == "ĐÁP ÁN CHUẨN SAI" for k in khac)
            dong("    trong số đó, bộ lọc câu nghi sai đã bắt", f"{bat}/{len(khac)}", "6/9")


def phan_g() -> None:
    tieu_de("G. Nhóm lỗi theo hành động, Bảng 4.5: xác suất sai xếp nhóm cần chuyển lên và cần từ chối lên đầu")
    # Bảng gốc được sinh kèm lời giải thứ hai của 152 câu VMMU, lưu thành hai mảnh; ghép lại đúng như lúc sinh bảng.
    KET_QUA.mkdir(exist_ok=True)
    hai = KET_QUA / "loi_giai_thu_hai_152_cau.jsonl"
    hai.write_text("".join((GOC / f"results/thesis/runs/E22/thinking/SC2/predictions_shard{i}.jsonl").read_text(encoding="utf-8")
                           for i in (0, 1)), encoding="utf-8")
    md = dung_lai("scripts/diag_action_10_11.py", ["diag_action_10_11.md", "diag_action_10_11.json"], (str(hai),))
    print("\n  Hai bảng con, VMMU rồi EXAMS-V. Cột cuối: phần trăm câu của nhóm nằm trong 30% câu rủi ro nhất;")
    print("  chọn ngẫu nhiên sẽ cho khoảng 30% ở mọi nhóm.")
    for x in md.splitlines():
        if x.startswith("| ") and not x.startswith("| Nhóm"):
            print("   ", x[:150])
        if "đáp án chuẩn sai: AUROC" in x and "(290)" in x:
            print("   ", x[:150])


def main() -> int:
    for phan in (phan_a, phan_b, phan_c, phan_d, phan_e, phan_f, phan_g):
        phan()
    tieu_de("Kết luận")
    print(f"  {sum(KHOP)}/{len(KHOP)} con số khớp khóa luận; {sum(BANG_TRUNG)}/{len(BANG_TRUNG)} tệp bảng dựng lại trùng từng byte.")
    return 0 if all(KHOP) and all(BANG_TRUNG) else 1


if __name__ == "__main__":
    sys.exit(main())
