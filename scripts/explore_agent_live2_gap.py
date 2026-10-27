"""EXPLORATORY (not pre-registered; written 27/10 after the one-time scoring of docs/agent_live2_prereg.md).

Where does the accuracy gap live v2 - replay come from, and is it more than sampling noise?
Decomposes acc(live) - acc(replay) over the 1,126 questions into
  (a) both keep Qwen: live trace (seed 3411, L4) vs E11 trace (seed 3408, T4) cut at the same budget,
  (b) both call Gemini: live Gemini answer vs stored answer,
  (c) the decision differs (self-check after answering depends on the trace),
with paired bootstrap CIs (2,000, rng 2033). Seed-to-seed reference: live v1 (seed 3410, T4) vs E11 on the same 400
questions, and v1 vs v2 on those 400. Also: do live traces run longer (budget hit rate, tokens when both finish)?
python scripts/explore_agent_live2_gap.py -> results/thesis/tables/viega/agent_live2_gap.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import agent as ag  # noqa: E402
from src.thesis import paths  # noqa: E402

LIVE, V1 = paths.RESULTS_DIR / "agent_live2", paths.RESULTS_DIR / "agent_live"
AGENTS = paths.RESULTS_DIR / "viega" / "agent_native"
OUT = paths.TABLES_DIR / "viega" / "agent_live2_gap.md"
NB, RNG = 2000, np.random.default_rng(2033)


def jl(path, key="sample_id"):
    out = {}
    for l in open(path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); out[r[key]] = r
    return out


def boot(x, y=None):
    """mean(x) [- mean(y)], paired percentile CI 95% and two-sided bootstrap p for 0."""
    d = np.asarray(x, float) - (0 if y is None else np.asarray(y, float))
    b = np.array([d[RNG.integers(0, len(d), len(d))].mean() for _ in range(NB)])
    p = min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))
    return d.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), p


def main() -> None:
    eps = [json.loads(l) for l in open(LIVE / "episodes.jsonl", encoding="utf-8") if l.strip()]
    qrec, perc, glive = jl(LIVE / "qwen_records.jsonl"), jl(LIVE / "percepts.jsonl", "sid"), jl(LIVE / "gemini_records.jsonl")
    e11 = jl(paths.RUNS_DIR / "E11/thinking/SC1/predictions.jsonl")
    gm = jl(paths.RUNS_DIR / "E4/gemini_flash/C0/predictions.jsonl"); gv = jl(paths.RESULTS_DIR.parent / "frontier/gemini-3.8-flash/predictions.jsonl")
    gst = lambda s: (gm[s] if s.startswith("MMMUPro_") else gv[s])
    fold = json.load(open(AGENTS / "folds.json"))["fold"]
    agents = {f: ag.load_agent(AGENTS / f"fold{f}") for f in (0, 1)}

    sid = [e["sid"] for e in eps]; n = len(sid)
    call = np.array([e["called"] for e in eps], bool); bud = np.array([e["budget"] for e in eps], float)
    acc = np.array([bool(glive[s]["is_correct"]) if c else bool(qrec[s]["is_correct"]) for s, c in zip(sid, call)], float)
    T = np.array([e11[s]["completion_tokens"] for s in sid], float); q = np.array([bool(e11[s]["is_correct"]) for s in sid], float)
    g = np.array([bool(gst(s)["is_correct"]) for s in sid], float)
    rl = np.array([perc[s]["r_loop"] for s in sid]); rw = np.array([perc[s]["r_wrong"] for s in sid])
    fo = np.array([fold[s] for s in sid])
    rc, rcall = np.zeros(n), np.zeros(n, bool)
    for f in (0, 1):
        ix = np.where(fo == f)[0]
        r = ag.replay(agents[f][1], [sid[i] for i in ix], rl[ix], rw[ix], T[ix], q[ix], g[ix], exclude_self=True)
        rc[ix], rcall[ix] = r["correct"], np.asarray(r["call"], bool)

    keep, both_call = ~call & ~rcall, call & rcall
    diff = ~(keep | both_call)
    L = ["# Khoảng chênh độ chính xác chạy thật lần 2 − phát lại: phân rã (KHÁM PHÁ, không đăng ký trước)", "",
         f"Tổng: chạy thật {acc.mean():.3f}, phát lại {rc.mean():.3f}, hiệu {acc.mean() - rc.mean():+.3f}. "
         "Đóng góp = (số câu nhóm / 1.126) × hiệu trong nhóm; KTC 95% bootstrap ghép cặp theo câu.", "",
         "| Nhóm câu | Số câu | Chạy thật | Phát lại | Hiệu trong nhóm [KTC 95%] | p | Đóng góp vào tổng |", "|---|---|---|---|---|---|---|"]
    for name, m in (("Cả hai giữ Qwen: lời giải mới (L4, seed 3411) vs lời giải E11 cắt cùng ngân sách", keep),
                    ("Cả hai gọi Gemini: Gemini thật vs câu trả lời đã lưu", both_call),
                    ("Quyết định khác nhau (tự kiểm sau khi trả lời phụ thuộc lời giải)", diff)):
        d, lo, hi, p = boot(acc[m], rc[m])
        L.append(f"| {name} | {int(m.sum())} | {acc[m].mean():.3f} | {rc[m].mean():.3f} | {d:+.3f} [{lo:+.3f}; {hi:+.3f}] | {p:.3f} | {d * m.sum() / n:+.3f} |")

    # Gemini agreement on both-call questions
    same = np.mean([glive[s]["parsed_answer"] == gst(s).get("parsed_answer") for s, m in zip(sid, both_call) if m])
    a = np.array([acc[i] for i in np.where(both_call)[0]]); b = np.array([rc[i] for i in np.where(both_call)[0]])
    L += ["", f"Gemini, {int(both_call.sum())} câu cả hai gọi: trùng đáp án đã lưu {same:.1%}; thật đúng/đã lưu sai {int(((a == 1) & (b == 0)).sum())}, "
          f"thật sai/đã lưu đúng {int(((a == 0) & (b == 1)).sum())}.", ""]

    # unbiased trace comparison: every question the live agent thought on (budget b > 0; replay has the same b since the
    # plan is made before thinking). Live trace vs E11 trace cut at b: "finished within b" and "finished and correct".
    it = [i for i in range(n) if bud[i] > 0 and sid[i] in qrec]
    fin_l = np.array([qrec[sid[i]]["finish_reason"] == "stop" for i in it], float); fin_e = np.array([T[i] <= bud[i] for i in it], float)
    ok_l = np.array([qrec[sid[i]]["finish_reason"] == "stop" and qrec[sid[i]]["is_correct"] for i in it], float)
    ok_e = fin_e * q[it]
    both = (fin_l == 1) & (fin_e == 1)
    tl = np.array([qrec[sid[i]]["completion_tokens"] for i in it], float)
    L += ["## Lời giải mới so với lời giải E11 (mọi câu tác tử có nghĩ, cùng ngân sách b)", "",
          f"{len(it)} câu có nghĩ (ngân sách b > 0, phát lại có cùng b vì kế hoạch lập trước khi nghĩ). Không chọn lọc theo kết quả.", "",
          "| | Chạy thật lần 2 | E11 cắt ở b | Hiệu [KTC 95%] | p |", "|---|---|---|---|---|"]
    for lab, x, y in (("Xong trong ngân sách b", fin_l, fin_e), ("Xong và đúng", ok_l, ok_e),
                      (f"Token khi cả hai xong ({int(both.sum())} câu)", tl[both], T[it][both]),
                      ("Đúng khi cả hai xong", np.array([qrec[sid[i]]["is_correct"] for i in it], float)[both], q[it][both])):
        d = boot(x, y); fmt = (lambda v: f"{v:.0f}") if lab.startswith("Token") else (lambda v: f"{v:.3f}")
        sg = (lambda v: f"{v:+.0f}") if lab.startswith("Token") else (lambda v: f"{v:+.3f}")
        L.append(f"| {lab} | {fmt(x.mean())} | {fmt(y.mean())} | {sg(d[0])} [{sg(d[1])}; {sg(d[2])}] | {d[3]:.3f} |")
    L.append("")

    # seed-to-seed reference on the 400 questions of live v1 (T4, seed 3410): questions both live runs thought on,
    # each trace scored as "finished within m and correct", m = min(b1, b2) (E11 cut at m too)
    v1e = jl(V1 / "episodes.jsonl", "sid"); v1q = jl(V1 / "qwen_records.jsonl")
    pos = {s: i for i, s in enumerate(sid)}
    r1, r2, re = [], [], []
    for s, e1 in v1e.items():
        i = pos.get(s)
        if i is None or "error" in e1 or e1["budget"] <= 0 or bud[i] <= 0 or s not in v1q or s not in qrec:
            continue
        m = min(e1["budget"], bud[i])
        sc = lambda r: float(r["finish_reason"] == "stop" and r["completion_tokens"] <= m and r["is_correct"])
        r1.append(sc(v1q[s])); r2.append(sc(qrec[s])); re.append(float(T[i] <= m and q[i]))
    r1, r2, re = map(np.array, (r1, r2, re))
    L += ["## Đối chiếu giữa các lần lấy mẫu (câu chung với lần 1)", "",
          f"{len(r1)} câu mà cả hai lần chạy thật đều nghĩ; mỗi lời giải chấm 'xong trong m token và đúng', m = ngân sách nhỏ hơn của hai lần.", "",
          "| So sánh | Lần A | Lần B | Hiệu [KTC 95%] | p |", "|---|---|---|---|---|"]
    for lab, x, y in (("Lần 1 (T4, seed 3410) − E11 (T4, seed 3408)", r1, re), ("Lần 2 (L4, seed 3411) − E11", r2, re), ("Lần 2 − lần 1", r2, r1)):
        d = boot(x, y)
        L.append(f"| {lab} | {x.mean():.3f} | {y.mean():.3f} | {d[0]:+.3f} [{d[1]:+.3f}; {d[2]:+.3f}] | {d[3]:.3f} |")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
