"""Một câu đi trọn luồng tác tử, dùng trong DEMO/kiem_tra_chuong_trinh.ipynb mục 2.5a.

Mỗi câu đi qua hai tầng, đúng như Hình 3.2 và cuối Mục 3.5 của khóa luận:
  Tầng giải bài, lần chạy thật thứ hai: tự đánh giá -> lập kế hoạch (Planner.plan) -> nghĩ trong ngân sách -> tự kiểm
      (Planner.keep) -> giữ đáp án của Qwen hoặc chuyển lên Gemini. ViEGAAgent.solve chạy lại bằng mã thật; ba công cụ
      sense, think, ask_gemini trả lại đúng những gì GPU và Gemini đã trả khi chạy thật (DEMO/12_kien_truc_tac_tu.py).
  Tầng giám sát và điều khiển, đánh giá riêng trên lời giải của bộ chuẩn cho cùng câu: năm công cụ -> bộ gộp p̂ ->
      một trong ba chế độ của Thuật toán 3.2: chi phí (chuyển lên), ngân sách k% (chuyển lên), mức sai α (từ chối).
Câu được lấy trong các câu có cả nhật ký chạy thật và điểm của bộ chuẩn (342 câu MMMU-Pro).
"""
from __future__ import annotations

import importlib
import inspect
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, display

from _chung import GOC, TEN_CONG_CU, bo_chuan, dap_an, loi_giai_qwen, tra_loi_gemini
from agent_vs_rules_21_11 import binfit
from score_reserve_07_11 import cp_threshold
from src.thesis import agent as ag

m12 = importlib.import_module("12_kien_truc_tac_tu")
CHE_DO = ("chi phí", "ngân sách k%", "mức sai α")
CAM, XANH, XAM = "#eb6834", "#2a78d6", "#888888"


def so(x, k=3):
    return f"{x:.{k}f}".replace(".", ",")


def pt(x, k=0):
    return so(100 * x, k) + "%"


def ng(x):
    return f"{x:,.0f}".replace(",", ".")


def vi_tri_ma(f):
    dong, dau = inspect.getsourcelines(f)
    return f"{Path(inspect.getsourcefile(f)).resolve().relative_to(GOC).as_posix()}, dòng {dau}-{dau + len(dong) - 1}"


@lru_cache(None)
def du_lieu() -> dict:
    nk, tt = GOC / "results/thesis/agent_live2", GOC / "results/thesis/viega/agent_native"
    tap = m12.doc_jsonl(nk / "episodes.jsonl", "sid")
    d = bo_chuan("da_kiem")
    vt = {s: j for j, s in enumerate(d["sid"])}
    return dict(tap=tap, qwen=m12.doc_jsonl(nk / "qwen_records.jsonl", "sample_id"),
                gem=m12.doc_jsonl(nk / "gemini_records.jsonl", "sample_id"),
                nua=json.load(open(tt / "folds.json"))["fold"],
                tac_tu={f: ag.load_agent(tt / f"fold{f}")[1] for f in (0, 1)},
                d=d, vt=vt, co_du=sorted(s for s in tap if s in vt and np.isfinite(d["P1"][vt[s]])),
                qb=loi_giai_qwen(), gb=tra_loi_gemini())


def rut(hat_giong: int) -> str:
    return str(np.random.default_rng(hat_giong).choice(du_lieu()["co_du"]))


def dieu_khien(i: int, che_do: str, tham_so: float) -> dict:
    """Tầng điều khiển, Thuật toán 3.2. Ngưỡng ước lượng trên các câu khác cùng bộ đề, bỏ chính câu i."""
    d = du_lieu()["d"]; p = float(d["P1"][i])
    khac = (d["set"] == d["set"][i]) & np.isfinite(d["P1"]) & np.isfinite(d["gw"]) & (np.arange(len(d["sid"])) != i)
    out = dict(p=p, khac=khac, che_do=che_do, tham_so=tham_so, g_hat=None, ham_g=None, nguong=None)
    if che_do == "chi phí":
        f = binfit(d["P1"][khac], d["gw"][khac]); g = float(f(np.array([p]))[0])
        out.update(g_hat=g, ham_g=f, quyet="CHUYỂN LÊN" if p - g > tham_so else "GIỮ")
    elif che_do == "ngân sách k%":
        t = float(np.quantile(d["P1"][khac], 1 - tham_so)); out.update(nguong=t, quyet="CHUYỂN LÊN" if p > t else "GIỮ")
    else:
        t = cp_threshold(d["P1"][khac], d["y"][khac], tham_so, nmin=30)
        out.update(nguong=None if t is None else float(t), quyet="TỪ CHỐI" if t is None or p > t else "GIỮ")
    return out


def duong_giai(ep: dict) -> str:
    """Đường đi ở tầng giải bài, đọc từ một tập nhật ký hoặc một Episode vừa chạy."""
    budget = ep["budget"] if isinstance(ep, dict) else ep.budget
    steps = ep["steps"] if isinstance(ep, dict) else ep.steps
    source = ep["source"] if isinstance(ep, dict) else ep.source
    if budget == 0:
        return "chuyển lên ngay"
    nghi = next(b for b in steps if b["kind"] == "suy nghĩ")
    if not nghi["finished"]:
        return "hết ngân sách, chuyển lên"
    if not any(b["kind"] == "tự kiểm sau khi trả lời" for b in steps):
        return "nghĩ xong nhưng không đọc được đáp án, chuyển lên"
    return "nghĩ, tự kiểm, giữ" if source == "qwen" else "nghĩ xong, tự kiểm chuyển lên"


def tinh(sid: str, che_do: str = "chi phí", tham_so: float = 0.10) -> dict:
    """Chạy lại toàn bộ phần ra quyết định cho một câu bằng mã thật và so với nhật ký chạy thật."""
    assert che_do in CHE_DO, f"che_do phải là một trong {CHE_DO}"
    D = du_lieu()
    assert sid in D["co_du"], f"{sid} thiếu nhật ký chạy thật hoặc điểm bộ chuẩn; chọn trong {len(D['co_du'])} câu có đủ"
    ep, pl, i = D["tap"][sid], D["tac_tu"][D["nua"][sid]], D["vt"][sid]
    rl, rw = ep["percept"]["r_loop"], ep["percept"]["r_wrong"]
    nb = pl.mem.neighbours(rl, rw, pl.k, sid)
    plan = pl.plan(ag.Percept(sid, rl, rw), sid)
    e = m12.chay_dong_bo(m12.chay(lambda s: pl, {sid: ep}, m12.CongCuPhatLai(D["tap"], D["qwen"], D["gem"])))[sid]
    nguon = D["qwen"] if e.source == "qwen" else D["gem"]
    return dict(sid=sid, i=i, ep=ep, pl=pl, rl=rl, rw=rw, nb=nb, plan=plan, e=e,
                khop=m12.so_voi_nhat_ky(e, ep), khop_eu=all(round(v, 1) == ep["plan"]["eu"][str(b)] for b, v in plan.eu.items()),
                dung=bool(nguon[sid]["is_correct"]), duong=duong_giai(e),
                nghi=next((b for b in e.steps if b["kind"] == "suy nghĩ"), None),
                tu_kiem=next((b for b in e.steps if b["kind"] == "tự kiểm sau khi trả lời"), None),
                gemini=next((b for b in e.steps if b["kind"] == "gọi công cụ Gemini"), None),
                dk=dieu_khien(i, che_do, tham_so), qb=D["qb"].get(sid, {}), gb=D["gb"].get(sid, {}))


def ket_dieu_khien(kq: dict) -> str:
    d, i, q = du_lieu()["d"], kq["i"], kq["dk"]["quyet"]
    if q == "GIỮ":
        return f"giữ đáp án {dap_an(kq['qb'])} của Qwen, {'SAI' if d['y'][i] else 'ĐÚNG'}"
    if q == "CHUYỂN LÊN":
        return f"lấy đáp án {dap_an(kq['gb'])} của Gemini, {'SAI' if d['gw'][i] == 1 else 'ĐÚNG'}"
    return "không trả lời tự động, chuyển câu cho người"


def luat(kq: dict) -> str:
    dk = kq["dk"]; p = dk["p"]
    if dk["che_do"] == "chi phí":
        return f"p̂ − ĝ = {so(p)} − {so(dk['g_hat'])} = {so(p - dk['g_hat'])} {'>' if dk['quyet'] != 'GIỮ' else '≤'} c_g = {so(dk['tham_so'], 2)}"
    if dk["che_do"] == "ngân sách k%":
        return f"p̂ = {so(p)} {'>' if dk['quyet'] != 'GIỮ' else '≤'} ngưỡng {pt(dk['tham_so'])} câu rủi ro nhất = {so(dk['nguong'])}"
    if dk["nguong"] is None:
        return f"không có τ_α nào đạt α = {pt(dk['tham_so'])}, mọi câu bị từ chối"
    return f"p̂ = {so(p)} {'>' if dk['quyet'] != 'GIỮ' else '≤'} τ_α = {so(dk['nguong'])}, α = {pt(dk['tham_so'])}"


def luat_ngan(kq: dict) -> str:
    """Quy tắc rút gọn cho sơ đồ."""
    dk = kq["dk"]; p = dk["p"]; dau = "≤" if dk["quyet"] == "GIỮ" else ">"
    if dk["che_do"] == "chi phí":
        return f"p̂ − ĝ = {so(p - dk['g_hat'], 2)} {dau} c_g = {so(dk['tham_so'], 2)}"
    if dk["che_do"] == "ngân sách k%":
        return f"p̂ = {so(p, 2)} {dau} ngưỡng {so(dk['nguong'], 2)}, k = {pt(dk['tham_so'])}"
    if dk["nguong"] is None:
        return f"không có τ_α, α = {pt(dk['tham_so'])}"
    return f"p̂ = {so(p, 2)} {dau} τ_α = {so(dk['nguong'], 2)}, α = {pt(dk['tham_so'])}"


def in_chi_tiet(kq: dict) -> None:
    """In đủ từng bước, dùng cho câu chính của mục 2.5a."""
    D, i, pl, plan, e = du_lieu(), kq["i"], kq["pl"], kq["plan"], kq["e"]
    d, qb = D["d"], kq["qb"]
    print(f"CÂU {kq['sid']}, bộ {d['set'][i]}, môn {qb.get('subject', '?')}, đáp án chuẩn {qb.get('ground_truth')}")
    try:
        from src.thesis import data as du_lieu_de
        display(Image(data=du_lieu_de.load_items([kq["sid"]])[kq["sid"]].page_image, width=520))
    except Exception as loi:
        print("Không hiện được ảnh đề, cần dữ liệu ở data/data:", loi)
    p_l, p_w = pl.mem.percentile(kq["rl"], kq["rw"])
    print("\n1. TỰ ĐÁNH GIÁ TRƯỚC KHI NGHĨ, tầng giải bài")
    print("   Hai bộ dò tuyến tính đọc trạng thái ẩn lớp 24 ở token cuối của đề, lúc mô hình vừa đọc xong đề và chưa nghĩ.")
    print(f"   r_cạn = {so(kq['rl'])}, cao hơn {pt(p_l)} số câu trong bộ nhớ. r_sai = {so(kq['rw'])}, cao hơn {pt(p_w)}.")
    print("   Hai số này do GPU tính trong lần chạy thật, đọc từ results/thesis/agent_live2/episodes.jsonl.")
    T, q, g = pl.mem.T[kq["nb"]], pl.mem.q[kq["nb"]], pl.mem.g[kq["nb"]]
    print(f"\n2. LẬP KẾ HOẠCH, Thuật toán 3.1. Mã: {vi_tri_ma(ag.Planner.plan)}")
    print(f"   Tác tử của nửa {D['nua'][kq['sid']]}, học trên nửa dữ liệu không chứa câu này. Bộ nhớ {len(pl.mem)} câu đã chấm.")
    print(f"   {pl.k} câu gần nhất theo (r_cạn, r_sai): Qwen nghĩ xong sau trung vị {ng(np.median(T))} token, "
          f"Qwen đúng {pt(q.mean())}, Gemini đúng p_G = {pt(g.mean())}.")
    print(f"   Giá tính bằng token: một câu đúng đáng V = {ng(pl.V)}, một lượt chuyển lên tốn R = {ng(pl.R)}, mỗi token nghĩ tốn 1.")
    print(f"   Hành động 0, chuyển lên ngay: V·p_G − R = {ng(plan.eu[0])}.")
    print("   Hành động b: trung bình trên các láng giềng. Láng giềng nghĩ xong trong b token được V·q nếu giữ, V·g − R nếu tự kiểm")
    print("   chuyển lên, trừ số token đã nghĩ; láng giềng chưa xong được V·g − R − b.")
    cu = kq["ep"]["plan"]["eu"]
    display(pd.DataFrame([("chuyển lên ngay" if b == 0 else f"nghĩ tối đa {ng(b)} token", round(v, 1), cu[str(b)],
                           "<- chọn" if b == plan.budget else "") for b, v in plan.eu.items()],
                         columns=["Hành động", "Lợi ích kỳ vọng, tính lại", "Nhật ký chạy thật", ""]).style.hide(axis="index"))
    print(f"   13/13 lợi ích kỳ vọng {'trùng' if kq['khop_eu'] else 'KHÁC'} nhật ký. Tự chẩn đoán: {plan.diagnosis}. "
          f"Tự dự báo: đúng {pt(plan.forecast['acc'])}, {ng(plan.forecast['tokens'])} token, chuyển lên {pt(plan.forecast['call'])}.")
    print(f"\n3. VÒNG LẶP TÁC TỬ, ViEGAAgent.solve. Mã: {vi_tri_ma(ag.ViEGAAgent.solve)}")
    for dong in buoc_giai(kq):
        print("   " + dong)
    print(f"   So với nhật ký: {sum(kq['khop'].values())}/{len(kq['khop'])} trường trùng. Lời giải và câu trả lời Gemini đọc từ nhật ký chạy thật.")
    print("\n4. TẦNG GIÁM SÁT, năm công cụ và bộ gộp, chấm lời giải của bộ chuẩn cho cùng câu")
    print(f"   Lời giải này lấy mẫu riêng với trần 12.000 token: Qwen trả lời {dap_an(qb) or 'không chốt'} sau "
          f"{ng(qb.get('completion_tokens', 0))} token, {'SAI' if d['y'][i] else 'ĐÚNG'} theo nhãn đã kiểm.")
    print("   Điểm rủi ro của từng công cụ, cao là dễ sai; phân vị tính trong cùng bộ đề:")
    cung = d["set"] == d["set"][i]
    for k, ten in TEN_CONG_CU.items():
        v = d[k][i]
        if np.isfinite(v):
            print(f"   {ten:<22} {v:8.3f}   cao hơn {pt(float(np.mean(d[k][cung & np.isfinite(d[k])] < v))):>4} số câu {d['set'][i]}")
    print(f"   => Xác suất sai p̂ = {so(kq['dk']['p'])}. Điểm đọc từ final_bench_v1_0_scores.npz; Phần 2 học lại các công cụ và ra cùng AUROC.")
    dk = kq["dk"]
    print(f"\n5. TẦNG ĐIỀU KHIỂN, Thuật toán 3.2, chế độ {dk['che_do']}. Ngưỡng tính trên {dk['khac'].sum()} câu khác cùng bộ, bỏ chính câu này.")
    if dk["che_do"] == "chi phí":
        print(f"   Mã: {vi_tri_ma(binfit)}. ĝ là tỉ lệ Gemini sai ở các câu có p̂ gần bằng.")
    elif dk["che_do"] == "mức sai α":
        print(f"   Mã: {vi_tri_ma(cp_threshold)}. τ_α là ngưỡng lớn nhất mà cận trên Clopper-Pearson 95% của tỉ lệ sai ở các câu giữ lại ≤ α.")
    print(f"   {luat(kq)} -> {dk['quyet']}")
    print(f"   Kết quả: {ket_dieu_khien(kq)} theo nhãn đã kiểm.")
    print("   Trong khóa luận, ĝ và τ_α ước lượng trên dữ liệu học; ở đây ước lượng trên các câu khác cùng bộ nên có thể lệch nhẹ.")


def buoc_giai(kq: dict) -> list:
    e, plan, out = kq["e"], kq["plan"], []
    out.append(f"Tự đánh giá: r_cạn {so(kq['rl'])}, r_sai {so(kq['rw'])}. Kế hoạch: "
               + ("chuyển lên ngay, vì lợi ích của việc nghĩ không bằng chuyển lên" if plan.budget == 0 else f"nghĩ tối đa {ng(plan.budget)} token")
               + f", lợi ích kỳ vọng {ng(plan.eu[plan.budget])}.")
    if kq["nghi"]:
        b = kq["nghi"]
        out.append(f"Nghĩ: dùng {ng(b['tokens'])} token, " + (f"chốt đáp án {b['answer']}." if b["finished"] else "hết ngân sách mà chưa chốt."))
    if kq["tu_kiem"]:
        b = kq["tu_kiem"]
        out.append(f"Tự kiểm: xác suất đúng {so(b['p_correct'])}, ngưỡng giữ p_G − R/V = {so(plan.keep_threshold)} -> "
                   + ("giữ đáp án của Qwen." if b["keep"] else "chuyển lên."))
    if kq["gemini"]:
        out.append(f"Chuyển lên Gemini: trả lời {kq['gemini']['answer']}.")
    out.append(f"Câu trả lời cuối: {e.answer} từ {e.source}, {'ĐÚNG' if kq['dung'] else 'SAI'} theo đáp án chuẩn.")
    return out


def in_gon(kq: dict) -> None:
    """Bản gọn cho các trường hợp điển hình."""
    d, i = du_lieu()["d"], kq["i"]
    print(f"Câu {kq['sid']}, môn {kq['qb'].get('subject', '?')}, đáp án chuẩn {kq['qb'].get('ground_truth')}.")
    print("Tầng giải bài, lần chạy thật:")
    for dong in buoc_giai(kq):
        print("   " + dong)
    print(f"Tầng giám sát và điều khiển, lời giải của bộ chuẩn: Qwen trả lời {dap_an(kq['qb']) or 'không chốt'}, "
          f"{'SAI' if d['y'][i] else 'ĐÚNG'}; p̂ = {so(kq['dk']['p'])}.")
    print(f"   Chế độ {kq['dk']['che_do']}: {luat(kq)} -> {kq['dk']['quyet']}: {ket_dieu_khien(kq)}.")
    print(f"So với nhật ký: 13/13 lợi ích kỳ vọng {'trùng' if kq['khop_eu'] else 'KHÁC'}, "
          f"{sum(kq['khop'].values())}/{len(kq['khop'])} trường của vòng lặp trùng.")


def so_do(ax, kq: dict) -> None:
    """Sơ đồ luồng tác tử, tô màu đường đi thật của câu này."""
    plan, nghi, tk, dk = kq["plan"], kq["nghi"], kq["tu_kiem"], kq["dk"]
    d, i = du_lieu()["d"], kq["i"]
    ga = kq["gemini"]["answer"] if kq["gemini"] else ""
    N = {
        "dg": (0, 2, f"Tự đánh giá\nr_cạn {so(kq['rl'], 2)}, r_sai {so(kq['rw'], 2)}"),
        "kh": (2.2, 2, "Lập kế hoạch\n" + ("chuyển lên ngay" if plan.budget == 0 else f"nghĩ ≤ {ng(plan.budget)} token")),
        "len0": (4.4, 3.0, "Chuyển lên ngay\nkhông nghĩ"),
        "nghi": (4.4, 2, "Nghĩ" + (f"\n{ng(nghi['tokens'])} token" if nghi else "")),
        "het": (6.6, 3.0, "Hết ngân sách\nchưa chốt"),
        "chot": (6.6, 2, "Chốt đáp án" + (f" {nghi['answer']}" if nghi and nghi["finished"] else "")),
        "tk": (8.8, 2, "Tự kiểm" + (f"\nP(đúng) {so(tk['p_correct'], 2)}, ngưỡng {so(plan.keep_threshold, 2)}" if tk else "")),
        "giu": (11, 2, "Giữ đáp án Qwen" + (f"\n{kq['e'].answer}, {'đúng' if kq['dung'] else 'sai'}" if kq["e"].source == "qwen" else "")),
        "gem": (11, 3.0, "Chuyển lên Gemini" + (f"\n{ga}, {'đúng' if kq['dung'] else 'sai'}" if kq["gemini"] else "")),
        "bc": (0, 0.45, f"Lời giải bộ chuẩn\nQwen {dap_an(kq['qb']) or '?'}, {'sai' if d['y'][i] else 'đúng'}"),
        "ct": (2.2, 0.45, f"Năm công cụ, bộ gộp\np̂ = {so(dk['p'], 2)}"),
        "cd": (4.6, 0.45, f"Chế độ {dk['che_do']}\n" + luat_ngan(kq)),
        "k_giu": (8.2, 1.05, "Giữ đáp án Qwen" + (f"\n{dap_an(kq['qb'])}, {'sai' if d['y'][i] else 'đúng'}" if dk["quyet"] == "GIỮ" else "")),
        "k_len": (8.2, 0.45, "Chuyển lên Gemini" + (f"\n{dap_an(kq['gb'])}, {'sai' if d['gw'][i] == 1 else 'đúng'}" if dk["quyet"] == "CHUYỂN LÊN" else "")),
        "k_tu": (8.2, -0.15, "Từ chối, chuyển cho người" if dk["quyet"] == "TỪ CHỐI" else "Từ chối"),
    }
    on = {"dg", "kh", "bc", "ct", "cd", {"GIỮ": "k_giu", "CHUYỂN LÊN": "k_len", "TỪ CHỐI": "k_tu"}[dk["quyet"]]}
    if plan.budget == 0:
        on |= {"len0", "gem"}
    else:
        on.add("nghi")
        if not nghi["finished"]:
            on |= {"het", "gem"}
        else:
            on.add("chot")
            if tk:
                on |= {"tk", "giu" if tk["keep"] else "gem"}
            else:
                on.add("gem")
    canh = [("dg", "kh"), ("kh", "len0"), ("kh", "nghi"), ("nghi", "het"), ("nghi", "chot"), ("chot", "tk"), ("tk", "giu"),
            ("tk", "gem"), ("len0", "gem"), ("het", "gem"), ("bc", "ct"), ("ct", "cd"), ("cd", "k_giu"), ("cd", "k_len"), ("cd", "k_tu")]
    for a, b in canh:
        bat = a in on and b in on
        ax.annotate("", xy=N[b][:2], xytext=N[a][:2], zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=CAM if bat else "#cccccc", lw=2.2 if bat else 0.8, shrinkA=34, shrinkB=34))
    for k, (x, y, chu) in N.items():
        bat = k in on
        ax.text(x, y, chu, ha="center", va="center", fontsize=8, zorder=2, color="black" if bat else "#aaaaaa",
                bbox=dict(boxstyle="round,pad=0.4", fc="#fde3d6" if bat else "#f4f4f4", ec=CAM if bat else "#cccccc", lw=1.4 if bat else 0.7))
    ax.text(-1.1, 3.55, "Tầng giải bài: vòng lặp của lần chạy thật thứ hai, ViEGAAgent.solve", fontsize=8.5, color="#444444")
    ax.text(-1.1, 1.5, "Tầng giám sát và điều khiển: chấm lời giải của bộ chuẩn cho cùng câu, đánh giá riêng", fontsize=8.5, color="#444444")
    ax.set_xlim(-1.2, 12.2); ax.set_ylim(-0.55, 3.75); ax.axis("off")


def ve(kq: dict):
    """Hình của câu chính: sơ đồ luồng, lợi ích kỳ vọng của 13 hành động, vị trí của p̂ so với ngưỡng."""
    import matplotlib.pyplot as plt
    plan, dk, d = kq["plan"], kq["dk"], du_lieu()["d"]
    fig = plt.figure(figsize=(13, 7.2))
    so_do(fig.add_axes([0.02, 0.5, 0.96, 0.46]), kq)
    a0, a1 = fig.add_axes([0.06, 0.07, 0.4, 0.34]), fig.add_axes([0.56, 0.07, 0.4, 0.34])
    bs = list(plan.eu); ys = [plan.eu[b] for b in bs]
    a0.plot(range(len(bs)), ys, "-o", color=XANH, ms=4)
    a0.plot(bs.index(plan.budget), plan.eu[plan.budget], "o", color=CAM, ms=11, label="hành động được chọn")
    a0.set_xticks(range(len(bs))); a0.set_xticklabels(["lên"] + [f"{b // 1000}k" for b in bs[1:]], fontsize=8)
    a0.set_xlabel("hành động: chuyển lên ngay, hoặc nghĩ tối đa b token"); a0.set_ylabel("lợi ích kỳ vọng, token")
    a0.set_title("Lập kế hoạch: lợi ích kỳ vọng của 13 hành động"); a0.legend(fontsize=8)
    pk = d["P1"][dk["khac"]]
    if dk["che_do"] == "chi phí":
        lu = np.linspace(pk.min(), pk.max(), 200)
        a1.plot(lu, lu - dk["ham_g"](lu), color=XANH, label="p̂ − ĝ(p̂)")
        a1.axhline(dk["tham_so"], color=XAM, ls="--", label=f"c_g = {so(dk['tham_so'], 2)}")
        a1.plot(dk["p"], dk["p"] - dk["g_hat"], "o", color=CAM, ms=10, label="câu này"); a1.set_ylabel("p̂ − ĝ")
    else:
        a1.hist(pk, bins=40, color=XANH, alpha=.7, label=f"p̂ của {len(pk)} câu khác")
        if dk["nguong"] is not None:
            a1.axvline(dk["nguong"], color=XAM, ls="--", label=f"ngưỡng {so(dk['nguong'])}")
        a1.axvline(dk["p"], color=CAM, lw=2.5, label=f"câu này, p̂ = {so(dk['p'])}"); a1.set_ylabel("số câu")
    a1.set_xlabel("p̂"); a1.set_title(f"Điều khiển, chế độ {dk['che_do']}: {dk['quyet']}"); a1.legend(fontsize=8)
    fig.suptitle(f"Vẽ từ số vừa tính cho câu {kq['sid']}", fontsize=9, color="#555555")
    return fig


def chon_truong_hop(hat_giong: int = 2026, c_g: float = 0.10, k: float = 0.30, alpha: float = 0.20) -> list:
    """Tám trường hợp điển hình, mỗi trường hợp rút ngẫu nhiên bằng hạt cố định trong nhóm câu có đường đi đó.
    Nhóm xác định bằng đường đi trong nhật ký và quyết định của tầng điều khiển, không theo đúng sai."""
    D = du_lieu(); rng = np.random.default_rng(hat_giong)
    co_du = D["co_du"]
    duong = {s: duong_giai(D["tap"][s]) for s in co_du}
    quyet = {m: {s: dieu_khien(D["vt"][s], m, t)["quyet"] for s in co_du} for m, t in (("chi phí", c_g), ("ngân sách k%", k), ("mức sai α", alpha))}
    mau = [
        ("Nghĩ, tự kiểm thấy chắc chắn, giữ đáp án của Qwen", lambda s: duong[s] == "nghĩ, tự kiểm, giữ", "chi phí", c_g),
        ("Rủi ro cao ngay khi đọc đề: chuyển lên Gemini, không nghĩ", lambda s: duong[s] == "chuyển lên ngay", "chi phí", c_g),
        ("Nghĩ hết ngân sách mà chưa chốt: chuyển lên Gemini", lambda s: duong[s] == "hết ngân sách, chuyển lên", "chi phí", c_g),
        ("Nghĩ xong nhưng tự kiểm thấy dễ sai: chuyển lên Gemini", lambda s: duong[s] == "nghĩ xong, tự kiểm chuyển lên", "chi phí", c_g),
        (f"Chế độ chi phí, c_g = {so(c_g, 2)}: p̂ cao, chuyển lên Gemini", lambda s: quyet["chi phí"][s] == "CHUYỂN LÊN", "chi phí", c_g),
        (f"Chế độ ngân sách k = {pt(k)}: câu thuộc nhóm rủi ro nhất, chuyển lên Gemini", lambda s: quyet["ngân sách k%"][s] == "CHUYỂN LÊN", "ngân sách k%", k),
        (f"Chế độ mức sai α = {pt(alpha)}: p̂ vượt τ_α, từ chối trả lời", lambda s: quyet["mức sai α"][s] == "TỪ CHỐI", "mức sai α", alpha),
        (f"Chế độ mức sai α = {pt(alpha)}: p̂ dưới τ_α, giữ đáp án", lambda s: quyet["mức sai α"][s] == "GIỮ", "mức sai α", alpha),
    ]
    out = []
    for ten, loc, m, t in mau:
        nhom = [s for s in co_du if loc(s)]
        sid = str(rng.choice(nhom))
        out.append((f"{ten} ({len(nhom)}/{len(co_du)} câu cùng nhóm)", tinh(sid, m, t)))
    return out


def mot_dong(ten: str, kq: dict) -> dict:
    return {"Trường hợp": ten, "Câu": kq["sid"], "Tầng giải bài": kq["duong"],
            "Cuối vòng lặp": f"{kq['e'].answer} từ {kq['e'].source}, {'đúng' if kq['dung'] else 'sai'}",
            "p̂": so(kq["dk"]["p"]), "Tầng điều khiển": f"{kq['dk']['che_do']}: {kq['dk']['quyet']}", "Kết quả": ket_dieu_khien(kq),
            "Trùng nhật ký": "có" if kq["khop_eu"] and all(kq["khop"].values()) else "KHÔNG"}
