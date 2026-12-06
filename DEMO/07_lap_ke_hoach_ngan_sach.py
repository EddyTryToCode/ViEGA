"""Bước 7. Tác tử Kế hoạch chạy thật trên CPU: lập kế hoạch ngân sách suy nghĩ cho một câu, khoảng 10 giây.

Khác với các bước trước chỉ đọc kết quả, bước này GỌI TRỰC TIẾP mã của tác tử trong src/thesis/agent.py. Chỉ phần đọc
trạng thái ẩn cần mô hình; hai con số tự đánh giá mà phần đó tạo ra được lấy từ nhật ký lần chạy thật, hoặc do người
xem tự nhập. Mọi bước sau đó là mã thật của tác tử.

Tác tử làm gì với một câu:
  1. Tự đánh giá trước khi nghĩ: hai đầu dò đọc trạng thái ẩn ở token cuối của đề, cho
       r_loop  = rủi ro lời giải không hội tụ trong giới hạn token,
       r_wrong = rủi ro đáp án sai.
  2. Tìm k = 200 câu gần nhất trong bộ nhớ, gồm 1.496 câu đã giải và đã chấm, theo hai con số trên.
  3. Tính lợi ích kỳ vọng của từng hành động, đơn vị là token:
       hỏi Gemini ngay         V * P(Gemini đúng) - R
       nghĩ tối đa b token     trung bình trên các câu láng giềng, nếu xong trước b thì giữ hoặc chuyển lên,
                               nếu chưa xong thì cắt ở b token và chuyển lên Gemini
     với V = giá trị một câu đúng và R = giá một lượt chuyển lên, cả hai quy ra token.
  4. Chọn hành động có lợi ích kỳ vọng lớn nhất, và tự dự báo độ chính xác, số token, khả năng phải chuyển lên.
Giá V và R không đặt tay: chúng được chọn trên bộ nhớ sao cho tỉ lệ chuyển lên gần 25%. Tác tử đầy đủ có V = 16.000,
R = 12.000; hai tác tử dùng khi chạy thật, mỗi tác tử học trên một nửa dữ liệu, có giá riêng ghi trong agent.json của nửa đó.

    python DEMO/07_lap_ke_hoach_ngan_sach.py                          # 3 câu của lần chạy thật thứ hai
    python DEMO/07_lap_ke_hoach_ngan_sach.py --r-loop 0.8 --r-wrong 0.3  # tự nhập hai con số tự đánh giá
    python DEMO/07_lap_ke_hoach_ngan_sach.py --R 4000                 # đổi giá chuyển lên để xem kế hoạch đổi theo
    python DEMO/07_lap_ke_hoach_ngan_sach.py --phat-lai               # hai phép so ở cuối, khoảng 10 giây

Hai phép so với kết quả đã lưu khi dùng --phat-lai:
  a. Lần chạy thật thứ hai có 1.126 câu. Mỗi câu được giao cho tác tử của nửa dữ liệu không chứa nó, theo
     agent_native/folds.json. Chạy lại tác tử đó trên CPU với hai con số tự đánh giá trong nhật ký phải ra đúng
     ngân sách mà nó đã chọn khi chạy thật.
  b. Phát lại tác tử đầy đủ trên 1.496 câu của bộ nhớ, mỗi câu bỏ chính nó khỏi bộ nhớ, phải ra đúng tỉ lệ chuyển lên,
     độ chính xác và số token ghi trong agent.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from _chung import GOC, tieu_de
from src.thesis.agent import Memory, Percept, Planner, replay

THU_MUC = GOC / "results/thesis/viega/agent_native/full"


def ten_hanh_dong(b: int) -> str:
    return "hỏi Gemini ngay" if b == 0 else f"nghĩ tối đa {b:,} token".replace(",", ".")


def in_ke_hoach(planner: Planner, p: Percept, loai_tru: str | None = None) -> None:
    pl = planner.plan(p, exclude=loai_tru)   # loai_tru: bỏ chính câu này khỏi bộ nhớ nếu nó có trong đó
    print(f"Tự đánh giá: rủi ro không hội tụ {p.r_loop:.2f}, rủi ro sai {p.r_wrong:.2f} -> chẩn đoán: {pl.diagnosis}")
    print(f"Trong {planner.k} câu gần nhất của bộ nhớ, Gemini đúng {pl.p_gemini:.0%}.")
    print("Lợi ích kỳ vọng của từng hành động, đơn vị token, cao là tốt:")
    tot = max(pl.eu.values())
    for b, v in sorted(pl.eu.items()):
        vach = "#" * max(0, int(30 * (v - min(pl.eu.values())) / max(1e-9, tot - min(pl.eu.values()))))
        print(f"  {ten_hanh_dong(b):<26} {v:>9.0f}  {vach}{'   <- chọn' if b == pl.budget else ''}")
    f = pl.forecast
    print(f"Quyết định: {ten_hanh_dong(pl.budget).upper()}.")
    print(f"Tác tử tự dự báo: đúng {f['acc']:.0%}, dùng trung bình {f['tokens']:.0f} token, phải chuyển lên {f['call']:.0%}.")
    if pl.budget:
        print(f"Nếu Qwen xong trước giới hạn, giữ đáp án khi xác suất đúng sau khi giải >= {pl.keep_threshold:.2f}, ngược lại chuyển lên.")


def main() -> None:
    cau_hinh = json.load(open(THU_MUC / "agent.json"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--r-loop", type=float); ap.add_argument("--r-wrong", type=float)
    ap.add_argument("--V", type=float, default=cau_hinh["prices"]["V"], help="giá trị một câu đúng, quy ra token")
    ap.add_argument("--R", type=float, default=cau_hinh["prices"]["R"], help="giá một lượt chuyển lên, quy ra token")
    ap.add_argument("--phat-lai", action="store_true", help="chạy tác tử trên cả bộ nhớ và so với agent.json")
    a = ap.parse_args()

    bo_nho = Memory.load(THU_MUC / "memory.npz")
    planner = Planner(bo_nho, a.V, a.R, k=cau_hinh["prices"]["k"])
    tieu_de(f"Tác tử Kế hoạch: bộ nhớ {len(bo_nho)} câu, giới hạn {bo_nho.cap:,} token, V = {a.V:.0f}, R = {a.R:.0f}")

    if a.r_loop is not None and a.r_wrong is not None:
        in_ke_hoach(planner, Percept("tự nhập", a.r_loop, a.r_wrong))
    else:
        # Ba câu đầu của lần chạy thật thứ hai. Hai con số tự đánh giá do đầu dò đọc trên GPU khi chạy thật.
        # Khi chạy thật, mỗi câu do tác tử của nửa dữ liệu không chứa nó xử lý, nên ở đây cũng dùng đúng tác tử đó.
        D = GOC / "results/thesis/viega/agent_native"
        nua = json.load(open(D / "folds.json"))["fold"]
        for dong in list(open(GOC / "results/thesis/agent_live2/episodes.jsonl"))[:3]:
            e = json.loads(dong); f = nua[e["sid"]]
            c = json.load(open(D / f"fold{f}/agent.json"))
            V = a.V if a.V != cau_hinh["prices"]["V"] else c["prices"]["V"]
            R = a.R if a.R != cau_hinh["prices"]["R"] else c["prices"]["R"]
            pl_nua = Planner(Memory.load(D / f"fold{f}/memory.npz"), V, R, k=c["prices"]["k"])
            tieu_de(f"Câu {e['sid']}\nTác tử của nửa {f}: V = {V:.0f}, R = {R:.0f}. Tự đánh giá đọc từ nhật ký lần chạy thật thứ hai")
            in_ke_hoach(pl_nua, Percept(e["sid"], e["percept"]["r_loop"], e["percept"]["r_wrong"]))
            print(f"Khi chạy thật, tác tử đã chọn: {ten_hanh_dong(e['plan']['budget'])}; dùng {e['tokens']} token, "
                  f"câu trả lời cuối lấy từ {'Gemini' if e['called'] else 'Qwen'}.")

    if a.phat_lai:
        tieu_de("a. So với lần chạy thật thứ hai: tác tử chạy lại trên CPU có chọn đúng ngân sách đã chọn khi chạy thật không")
        D = GOC / "results/thesis/viega/agent_native"
        nua = json.load(open(D / "folds.json"))["fold"]            # câu -> nửa dữ liệu mà tác tử của nó KHÔNG thấy
        tac_tu = {}
        for f in (0, 1):
            c = json.load(open(D / f"fold{f}/agent.json"))
            tac_tu[f] = Planner(Memory.load(D / f"fold{f}/memory.npz"), c["prices"]["V"], c["prices"]["R"], k=c["prices"]["k"])
        khop = tong = 0
        for dong in open(GOC / "results/thesis/agent_live2/episodes.jsonl"):
            e = json.loads(dong); p = e["percept"]
            b = tac_tu[nua[e["sid"]]].plan(Percept(e["sid"], p["r_loop"], p["r_wrong"])).budget
            tong += 1; khop += b == e["plan"]["budget"]
        print(f"  {khop}/{tong} câu chọn đúng ngân sách như khi chạy thật.")

        tieu_de("b. Phát lại tác tử trên toàn bộ bộ nhớ, mỗi câu được lập kế hoạch khi đã bỏ chính nó khỏi bộ nhớ")
        m = bo_nho
        r = replay(planner, m.sid, m.r_loop, m.r_wrong, m.T, m.q, m.g, exclude_self=True)
        ket_qua = {"call": r["call"].mean(), "acc": r["correct"].mean(), "tokens": r["used"].sum() / m.T.sum()}
        for k, ten in (("call", "tỉ lệ chuyển lên"), ("acc", "độ chính xác cuối"), ("tokens", "token dùng so với nghĩ hết")):
            luu = cau_hinh["calibration"][k]
            so = "khớp" if abs(ket_qua[k] - luu) < 1e-9 else "KHÁC"
            if (a.V, a.R) != (cau_hinh["prices"]["V"], cau_hinh["prices"]["R"]):
                so = "không so vì đã đổi giá"
            print(f"  {ten:<28} {ket_qua[k]:.4f}   agent.json ghi {luu:.4f}   {so}")
        print(f"  Nghĩ hết giới hạn rồi chuyển lên cùng số câu: độ chính xác {cau_hinh['calibration']['cap_acc']:.4f},"
              f" token {cau_hinh['calibration']['cap_tokens']:.4f}")


if __name__ == "__main__":
    main()
