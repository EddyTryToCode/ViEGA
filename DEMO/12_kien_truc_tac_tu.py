"""Bước 12. Kiến trúc tác tử: mỗi khối của Hình 3.2 nằm ở đâu trong mã, rồi chạy chính lớp tác tử đó trên CPU, vài giây.

Phần 1. Bản đồ kiến trúc
  Hình 3.2 có ba tầng: giải bài, giám sát, điều khiển. Với mỗi khối, script in tệp, tên hàm và số dòng. Vị trí được tìm
  bằng cách phân tích cú pháp tệp nguồn, không chạy tệp đó. Nếu một hàm bị đổi tên hay bị xóa, bước này báo lỗi, nên bản
  đồ không thể lệch khỏi mã. Mỗi khối cũng ghi bước demo nào cho xem khối đó.

Phần 2. Chạy lớp ViEGAAgent của lần chạy thật thứ hai trên cả 1.126 câu của lần chạy đó
  Vòng lặp của tác tử, ViEGAAgent.solve, chỉ gọi ba công cụ:
     sense       đọc hai điểm tự đánh giá r_cạn, r_sai ngay khi mô hình vừa đọc đề;
     think       cho Qwen nghĩ tối đa b token;
     ask_gemini  chuyển câu lên Gemini.
  Khi chạy thật, ba công cụ này gọi máy chủ mô hình trên GPU và gọi Gemini. Ở đây, chúng trả lại đúng những gì máy chủ
  và Gemini đã trả trong lần chạy thật, đọc từ results/thesis/agent_live2/:
     sense       hai điểm trong episodes.jsonl;
     think       số token, lý do dừng và đáp án trong qwen_records.jsonl, CHỈ khi ngân sách tác tử vừa chọn trùng ngân
                 sách mà lời giải đó đã được sinh; nếu khác, công cụ báo lỗi chứ không đoán;
     ask_gemini  câu trả lời trong gemini_records.jsonl.
  Phần ra quyết định là mã trong src/thesis/agent.py, không sửa gì: bộ nhớ, Planner.plan, Planner.keep, ViEGAAgent.solve,
  với đúng hai tác tử học chéo và đúng các tệp có mã băm đã ghi lúc chạy thật. Script so từng quyết định với nhật ký:
  ngân sách, lợi ích kỳ vọng của 13 hành động, xác suất đúng khi tự kiểm, giữ hay chuyển lên, câu trả lời cuối.
  So với bước 7: bước 7 chỉ chạy lại bước lập kế hoạch, bước này chạy cả vòng lặp.
  So với bước 10: bước này không cần ảnh đề và không cần máy chủ giả.

Phần 3. Những gì đã chạy cùng nhau và những gì được đánh giá riêng, đúng như câu cuối Mục 3.5 của khóa luận.

    python DEMO/12_kien_truc_tac_tu.py
    python DEMO/12_kien_truc_tac_tu.py --cau <mã câu>     # in từng bước của một câu cụ thể
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import concurrent.futures
import hashlib
import json
from collections import Counter
from pathlib import Path

from _chung import GOC, tieu_de
from src.thesis import agent as ag

NHAT_KY = GOC / "results/thesis/agent_live2"
TAC_TU = GOC / "results/thesis/viega/agent_native"

# (tầng, khối trên Hình 3.2 hay công thức, tệp, các tên cần có trong tệp, xem ở bước demo nào)
BAN_DO = [
    ("Giải bài", "Đọc đề: ảnh trang đề và lời dặn trả lời", "src/thesis/data.py", ["Item", "load_items"], "bước 9"),
    ("Giải bài", "", "src/thesis/prompts.py", ["build_condition"], ""),
    ("Giải bài", "Suy nghĩ tối đa b* token, nhận luồng token", "src/thesis/agent_live.py",
     ["think_payload", "stream_chat", "LiveTools.think"], "bước 10"),
    ("Giải bài", "Máy chủ mô hình trả thêm trạng thái ẩn", "patches/llama-b11053-viega-hidden.patch", [], "CHAY_LAI_MO_HINH.md"),
    ("Giám sát", "Trích trạng thái ẩn để học các bộ dò", "scripts/extract_states.py", ["extract"], "CHAY_LAI_MO_HINH.md"),
    ("Giám sát", "Học Dò-trước, Dò-sau, entropy, số token, chữ lời giải", "scripts/score_reserve_07_11.py", ["fit_tools"], "bước 2, 4"),
    ("Giám sát", "Bộ gộp: xác suất sai p̂, hồi quy logistic trên điểm học chéo", "scripts/score_reserve_07_11.py", ["head"], "bước 2, 4"),
    ("Giám sát", "Hai bộ dò trước khi nghĩ, dùng khi chạy thật", "src/thesis/agent.py", ["LinearProbe", "SensorCalibration"], "bước 8"),
    ("Giám sát", "", "src/thesis/agent_live.py", ["hidden_payload", "ServerSense"], ""),
    ("Điều khiển", "Bộ nhớ các câu đã chấm", "src/thesis/agent.py", ["Memory"], "bước 7"),
    ("Điều khiển", "Cấp ngân sách b*: Công thức 3.5, 3.6, Thuật toán 3.1", "src/thesis/agent.py", ["Planner.plan"], "bước 7, 12"),
    ("Điều khiển", "Tự kiểm sau khi trả lời", "src/thesis/agent.py", ["PostCheck", "Planner.keep"], "bước 12"),
    ("Điều khiển", "Chọn V, R chỉ từ bộ nhớ", "src/thesis/agent.py", ["calibrate"], "bước 7"),
    ("Điều khiển", "Vòng lặp một câu: đọc, lập kế hoạch, nghĩ, tự kiểm, chuyển lên", "src/thesis/agent.py",
     ["ViEGAAgent.solve"], "bước 10, 12"),
    ("Điều khiển", "Chuyển lên Gemini", "src/thesis/agent_live.py", ["GeminiLive.ask"], "bước 8"),
    ("Điều khiển", "Thuật toán 3.2, chế độ chi phí: ĝ theo 10 nhóm, Công thức 3.3", "scripts/agent_vs_rules_21_11.py",
     ["binfit"], "bước 3, 4"),
    ("Điều khiển", "Thuật toán 3.2, chế độ ngân sách k%", "scripts/final_bench_v1_0.py", ["main"], "bước 2, 5"),
    ("Điều khiển", "Thuật toán 3.2, chế độ mức sai α: ngưỡng Clopper-Pearson", "scripts/score_reserve_07_11.py",
     ["cp_threshold"], "bước 6"),
    ("Điều khiển", "Giải lại tại chỗ trước khi chuyển lên: Công thức 3.8", "scripts/ladder_22_11.py", ["beliefs", "run_agent"], "bước 3"),
]


def ng(x: float) -> str:
    """Số nguyên kiểu Việt Nam: dấu chấm ngăn hàng nghìn."""
    return f"{x:,.0f}".replace(",", ".")


def pt(x: float, chu_so: int = 1) -> str:
    return f"{100 * x:.{chu_so}f}".replace(".", ",") + "%"


def tim_dong(tep: Path, ten: str) -> int | None:
    """Số dòng định nghĩa `ten` (hàm, lớp, hoặc Lớp.phương_thức) trong tệp, tìm bằng cây cú pháp."""
    cay = ast.parse(tep.read_text(encoding="utf-8"))
    phan = ten.split(".")
    nut = cay.body
    for i, p in enumerate(phan):
        hit = next((n for n in nut if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == p), None)
        if hit is None:
            return None
        if i == len(phan) - 1:
            return hit.lineno
        nut = hit.body
    return None


def phan_1() -> bool:
    tieu_de("Phần 1. Ba tầng của Hình 3.2 và vị trí trong mã")
    ok = True
    tang_truoc = ""
    for tang, khoi, tep, ten, buoc in BAN_DO:
        if tang != tang_truoc:
            print(f"\n  Tầng {tang.lower()}")
            tang_truoc = tang
        duong = GOC / tep
        if not duong.exists():
            print(f"    THIẾU tệp {tep}"); ok = False; continue
        vi_tri = []
        for t in ten:
            d = tim_dong(duong, t)
            if d is None:
                vi_tri.append(f"THIẾU {t}"); ok = False
            else:
                vi_tri.append(f"{t} dòng {d}")
        if khoi:
            print(f"    {khoi}" + (f"   [xem: {buoc}]" if buoc else ""))
        print(f"        {tep}" + (": " + ", ".join(vi_tri) if vi_tri else ""))
    print("\n  " + ("Mọi tệp và hàm trong bản đồ đều có trong mã." if ok else "CÓ KHỐI KHÔNG TÌM THẤY, xem dòng THIẾU ở trên."))
    return ok


class CongCuPhatLai:
    """Ba công cụ của tác tử, trả lại đúng kết quả máy chủ và Gemini đã trả trong lần chạy thật."""

    def __init__(self, tap: dict, qwen: dict, gemini: dict):
        self.tap, self.qwen, self.gemini = tap, qwen, gemini

    async def sense(self, sid: str) -> ag.Percept:
        p = self.tap[sid]["percept"]
        return ag.Percept(sid, p["r_loop"], p["r_wrong"], p.get("ms", 0.0))

    async def think(self, sid: str, max_tokens: int, on_progress) -> ag.ThinkResult:
        r = self.qwen.get(sid)
        if r is None or int(r["max_tokens"]) != int(max_tokens):
            raise RuntimeError(f"{sid}: tác tử chọn ngân sách {max_tokens}, nhật ký không có lời giải sinh với ngân sách này")
        xong = r["finish_reason"] == "stop"                         # như LiveTools.think
        return ag.ThinkResult(r["parsed_answer"] if xong else None, int(r["completion_tokens"]), xong, r["latency_ms"] / 1000)

    async def ask_gemini(self, sid: str) -> ag.ToolResult:
        g = self.gemini.get(sid)
        if g is None:
            raise RuntimeError(f"{sid}: tác tử chuyển lên, nhật ký không có lượt gọi Gemini cho câu này")
        return ag.ToolResult(g["parsed_answer"], g["latency_ms"] / 1000)


def doc_jsonl(p: Path, khoa: str) -> dict:
    with open(p, encoding="utf-8") as f:
        return {r[khoa]: r for r in map(json.loads, f)}


def kiem_ma_bam() -> bool:
    """Các tệp của tác tử phải trùng mã băm đã ghi lúc chạy thật."""
    sai = []
    for dong in (NHAT_KY / "agent_native.sha256").read_text().split("\n"):
        if dong.strip():
            h, ten = dong.split(maxsplit=1)
            if hashlib.sha256((TAC_TU / ten).read_bytes()).hexdigest() != h:
                sai.append(ten)
    print(f"  Tệp tác tử so với mã băm ghi lúc chạy thật: {'trùng cả' if not sai else 'KHÁC ' + ', '.join(sai)}.")
    return not sai


def in_cau(ep: ag.Episode, goc: dict, dung: bool | None) -> None:
    print(f"\n  Câu {ep.sid}")
    for i, b in enumerate(ep.steps, 1):
        k = b["kind"]
        if k == "tự đánh giá trước khi nghĩ":
            print(f"    {i}. Tự đánh giá trước khi nghĩ: r_cạn = {b['r_loop']:.3f}, r_sai = {b['r_wrong']:.3f}")
        elif k == "lập kế hoạch":
            eu = sorted(((int(x), v) for x, v in ep.plan["eu"].items()), key=lambda z: -z[1])[:3]
            print(f"    {i}. Lập kế hoạch: {b['diagnosis']}. Ba hành động có lợi ích kỳ vọng lớn nhất, quy ra token: "
                  + ", ".join(("chuyển lên ngay" if x == 0 else f"nghĩ {ng(x)}") + f" ({ng(v)})" for x, v in eu))
            f = b["forecast"]
            chon = "chuyển lên ngay, không nghĩ" if b["budget"] == 0 else f"nghĩ tối đa {ng(b['budget'])} token"
            print(f"       Chọn: {chon}. Tự dự báo: đúng {pt(f['acc'], 0)}, {ng(f['tokens'])} token, chuyển lên {pt(f['call'], 0)}.")
        elif k == "suy nghĩ":
            print(f"    {i}. Suy nghĩ: dùng {ng(b['tokens'])} token, " + (f"chốt đáp án {b['answer']}" if b["finished"] else "hết ngân sách mà chưa chốt"))
        elif k == "tự kiểm sau khi trả lời":
            print(f"    {i}. Tự kiểm: xác suất đúng {b['p_correct']:.3f}, ngưỡng giữ {ep.plan['keep_threshold']:.3f}"
                  f" -> {'giữ đáp án của Qwen' if b['keep'] else 'chuyển lên'}")
        elif k == "gọi công cụ Gemini":
            print(f"    {i}. Chuyển lên Gemini: trả lời {b['answer']}")
    kq = "không rõ" if dung is None else ("đúng" if dung else "sai")
    print(f"    Kết quả: {ep.answer} từ {ep.source}, {kq} theo đáp án gốc của bộ đề. Nhật ký chạy thật: {goc['answer']} từ {goc['source']}.")


def chay_dong_bo(coro):
    """Chạy một coroutine; trong Jupyter đã có vòng lặp sự kiện nên chạy ở luồng riêng."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(1) as ex:
        return ex.submit(asyncio.run, coro).result()


async def chay(planner_cua, tap: dict, cong_cu: CongCuPhatLai) -> dict:
    out = {}
    for sid in tap:
        out[sid] = await ag.ViEGAAgent(planner_cua(sid), cong_cu, exclude_self=True).solve(sid)
    return out


def so_voi_nhat_ky(moi: ag.Episode, goc: dict) -> dict:
    tk_moi = next((b for b in moi.steps if b["kind"] == "tự kiểm sau khi trả lời"), None)
    tk_goc = next((b for b in goc["steps"] if b["kind"] == "tự kiểm sau khi trả lời"), None)
    return {
        "ngân sách": moi.budget == goc["budget"],
        "lợi ích kỳ vọng 13 hành động": moi.plan["eu"] == goc["plan"]["eu"],
        "tự dự báo": moi.plan["forecast"] == goc["plan"]["forecast"],
        "xác suất đúng khi tự kiểm": (tk_moi is None and tk_goc is None) or (tk_moi is not None and tk_goc is not None
                                                                             and tk_moi["p_correct"] == tk_goc["p_correct"]),
        "giữ hay chuyển lên": moi.called == goc["called"] and moi.source == goc["source"],
        "câu trả lời cuối": moi.answer == goc["answer"],
    }


def phan_2(cau: str | None) -> bool:
    tieu_de("Phần 2. Chạy lớp ViEGAAgent trên 1.126 câu của lần chạy thật thứ hai")
    ok = kiem_ma_bam()
    tap = doc_jsonl(NHAT_KY / "episodes.jsonl", "sid")
    qwen = doc_jsonl(NHAT_KY / "qwen_records.jsonl", "sample_id")
    gem = doc_jsonl(NHAT_KY / "gemini_records.jsonl", "sample_id")
    nua = json.load(open(TAC_TU / "folds.json"))["fold"]                       # câu -> tác tử chưa từng thấy câu đó
    tac_tu = {f: ag.load_agent(TAC_TU / f"fold{f}")[1] for f in (0, 1)}
    for f, p in tac_tu.items():
        print(f"  Tác tử nửa {f}: bộ nhớ {len(p.mem)} câu, V = {ng(p.V)}, R = {ng(p.R)} token, k = {p.k},"
              f" ngân sách 0 hoặc {ng(p.grid[1])} đến {ng(p.grid[-1])} token.")
    moi = chay_dong_bo(chay(lambda s: tac_tu[nua[s]], tap, CongCuPhatLai(tap, qwen, gem)))

    dem = Counter()
    for sid, ep in moi.items():
        for k, v in so_voi_nhat_ky(ep, tap[sid]).items():
            dem[k] += v
    print(f"\n  So từng câu với nhật ký chạy thật, {len(moi)} câu:")
    for k, v in dem.items():
        print(f"    {k:<32} trùng {v}/{len(moi)}")
        ok &= v == len(moi)

    # Đúng hay sai theo đáp án gốc, như cột is_correct ghi lúc chạy thật
    dung = {s: bool((qwen if e.source == "qwen" else gem)[s]["is_correct"]) for s, e in moi.items()}
    n = len(moi); nghi = [e for e in moi.values() if e.budget > 0]
    tom_tat = [("Tỉ lệ câu chuyển lên Gemini", pt(sum(e.called for e in moi.values()) / n), "27,1%", "khóa luận, Mục 4.4.3"),
               ("Token suy nghĩ trung bình mỗi câu", ng(sum(e.tokens for e in moi.values()) / n), "1.948", "khóa luận, Mục 4.4.3"),
               ("Độ chính xác cuối", pt(sum(dung.values()) / n), "66,9%", "bảng agent_live2.md, dòng H1")]
    print("\n  Tóm tắt lần chạy, tính từ các quyết định vừa chạy lại:")
    for ten, tinh, bai, nguon in tom_tat:
        print(f"    {ten:<36} {tinh:>7}   {nguon}: {bai:>6}   {'khớp' if tinh == bai else 'KHÁC'}")
        ok &= tinh == bai
    print(f"    Chuyển lên ngay, không nghĩ: {sum(e.budget == 0 for e in moi.values())} câu. Được nghĩ: {len(nghi)} câu,"
          f" chốt đáp án trong ngân sách {sum(any(b['kind'] == 'suy nghĩ' and b['finished'] for b in e.steps) for e in nghi)} câu.")
    print("    Số câu theo ngân sách: " + ", ".join(f"{ng(b)}: {c}" for b, c in sorted(Counter(e.budget for e in moi.values()).items())))

    tieu_de("Từng bước của tác tử trên vài câu, in từ nhật ký bước mà ViEGAAgent.solve vừa ghi")
    if cau:
        chon = [cau]
    else:   # mỗi đường đi một câu: chuyển lên ngay; nghĩ rồi giữ; nghĩ xong nhưng tự kiểm chuyển lên; hết ngân sách
        def duong(e):
            if e.budget == 0:
                return 0
            xong = any(b["kind"] == "suy nghĩ" and b["finished"] for b in e.steps)
            return 1 if e.source == "qwen" else (2 if xong else 3)
        chon = []
        for d in range(4):
            sid = next((s for s, e in moi.items() if duong(e) == d), None)
            if sid:
                chon.append(sid)
    for sid in chon:
        in_cau(moi[sid], tap[sid], dung.get(sid))
    return ok


def phan_3() -> None:
    tieu_de("Phần 3. Những gì đã chạy cùng nhau thật, và những gì được đánh giá riêng")
    print("""  Đã chạy cùng nhau thật, mô hình trên GPU, Gemini qua API, hai lần, lần thứ hai 1.126 câu:
    đọc đề -> hai bộ dò đọc trạng thái ẩn ngay sau khi đọc đề -> cấp ngân sách -> nghĩ tối đa b* token
    -> tự kiểm -> giữ hoặc chuyển lên Gemini. Phần 2 ở trên chạy lại đúng vòng lặp này.

  Được đánh giá riêng, trên lời giải và điểm đã lưu:
    - năm công cụ giám sát và bộ gộp p̂, vì Dò-sau và Tự chấm cần một lượt đọc lại sau khi mô hình trả lời;
    - ba chế độ của Thuật toán 3.2: chuyển lên theo chi phí, theo ngân sách k%, từ chối theo mức sai α;
    - giải lại tại chỗ trước khi chuyển lên.
  Vì vậy toàn bộ quy trình ở Hình 3.5 chưa được chạy trọn trong một lần chạy thật, như khóa luận đã ghi ở cuối Mục 3.5.""")


def main() -> int:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--cau", help="mã một câu của lần chạy thật thứ hai để in từng bước")
    a = ap_.parse_args()
    ok1 = phan_1()
    ok2 = phan_2(a.cau)
    phan_3()
    tieu_de("Kết luận")
    print("  Bản đồ khớp mã; vòng lặp tác tử chạy lại trùng nhật ký chạy thật ở mọi câu." if ok1 and ok2
          else "  CÓ CHỖ KHÔNG KHỚP, xem ở trên.")
    return 0 if ok1 and ok2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
