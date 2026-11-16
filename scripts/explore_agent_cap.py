"""EXPLORATORY (not pre-registered; written 28/10, after both live runs were scored).

Does the agent adapt to a different token cap with nothing set by hand? Simulates memories generated with a lower cap
C in {6,000, 8,000, 10,000, 12,000}: every stored trace longer than C - 100 tokens is treated as cut at the cap (unfinished
-> Gemini), on the memory side and the test side alike. For each C and each half of the second live run's test set
(cross-fitted exactly as docs/agent_live2_prereg.md): rebuild the planner on the truncated memory, re-pick the prices with
the same written rule (agent.calibrate, fallback=True), replay on the held-out half, and compare with the token cap that
makes the same number of Gemini calls. Probes are left as they are (trained on 12,000-token labels).
python scripts/explore_agent_cap.py -> results/thesis/tables/viega/agent_cap.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import agent as ag  # noqa: E402
from src.thesis import paths  # noqa: E402

LIVE = paths.RESULTS_DIR / "agent_live2"
AGENTS = paths.RESULTS_DIR / "viega" / "agent_native"
OUT = paths.TABLES_DIR / "viega" / "agent_cap.md"
CAPS = (6000, 8000, 10000, 12000)


def jl(path, key="sample_id"):
    out = {}
    for l in open(path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); out[r[key]] = r
    return out


def cut(T, q, cap):
    """Traces that reach the cap are unfinished: length cap + 1 (never 'finished within b'), answer not usable."""
    T = np.asarray(T, float); q = np.asarray(q, float)
    over = T >= ag.loop_tokens(cap)
    return np.where(over, cap + 1, T), np.where(over, 0.0, q)


def token_cap(T, q, g, calls, cap):
    """Same-calls token cap: the `calls` longest traces go to Gemini after X tokens; the rest keep Qwen."""
    n = len(T)
    X = np.sort(T)[::-1][calls] if calls < n else 0.0
    X = min(X, cap)
    acc = np.where(T > X, g, q).mean()
    return float(acc), float(np.minimum(T, X).mean())


def main() -> None:
    eps = [json.loads(l) for l in open(LIVE / "episodes.jsonl", encoding="utf-8") if l.strip()]
    perc = jl(LIVE / "percepts.jsonl", "sid")
    e11 = jl(paths.RUNS_DIR / "E11/thinking/SC1/predictions.jsonl")
    gm = jl(paths.RUNS_DIR / "E4/gemini_flash/C0/predictions.jsonl"); gv = jl(paths.RESULTS_DIR.parent / "frontier/gemini-3.8-flash/predictions.jsonl")
    fold = json.load(open(AGENTS / "folds.json"))["fold"]
    sid = [e["sid"] for e in eps]
    T0 = np.array([e11[s]["completion_tokens"] for s in sid], float); q0 = np.array([bool(e11[s]["is_correct"]) for s in sid], float)
    g = np.array([bool((gm if s.startswith("MMMUPro_") else gv)[s]["is_correct"]) for s in sid], float)
    rl = np.array([perc[s]["r_loop"] for s in sid]); rw = np.array([perc[s]["r_wrong"] for s in sid])
    fo = np.array([fold[s] for s in sid])
    mems = {f: ag.Memory.load(AGENTS / f"fold{f}" / "memory.npz") for f in (0, 1)}

    L = ["# Tác tử với trần token khác nhau (KHÁM PHÁ, không đăng ký trước)", "",
         "Mô phỏng bộ nhớ được sinh ở trần C thấp hơn: lời giải dài tới C − 100 token coi như bị cắt (chưa xong → Gemini), cả ở bộ "
         "nhớ lẫn ở câu thử. Mỗi C: dựng lại tác tử trên bộ nhớ đã cắt, chọn lại giá bằng đúng luật viết trước, phát lại trên nửa "
         "câu thử mà nó chưa thấy (chia đôi chéo như lần chạy thật 2), so với Hạn token cùng số lượt gọi Gemini. Không chỉnh tay gì. "
         "Bộ dò giữ nguyên (học với nhãn 12.000 token). Hàng 12.000 dùng cùng quy tắc cắt nên khác chút với phát lại gốc.", "",
         "| Trần C | Giá V / R (luật chọn) | Lượt gọi | Đúng: tác tử | Đúng: Hạn token | Token/câu: tác tử | Token/câu: Hạn token | Tác tử bớt | Ngân sách đã chọn (trung vị; tỉ lệ hỏi ngay) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for cap in CAPS:
        acc_a = tok_a = calls_n = acc_c = tok_c = 0.0; prices, budgets = [], []
        for f in (0, 1):
            m = mems[f]
            Tm, qm = cut(m.T, m.q, cap)
            mem = ag.Memory(m.sid, Tm, qm, m.g, m.r_loop, m.r_wrong, m.source, cap=cap)
            cal = ag.calibrate(mem, fallback=True)["best"]
            pl = ag.Planner(mem, cal["V"], cal["R"])
            ix = np.where(fo == f)[0]
            Tt, qt = cut(T0[ix], q0[ix], cap)
            r = ag.replay(pl, [sid[i] for i in ix], rl[ix], rw[ix], Tt, qt, g[ix], exclude_self=False)
            calls = int(r["call"].sum())
            ca, ct = token_cap(Tt, qt, g[ix], calls, cap)
            n = len(ix)
            acc_a += r["correct"].sum(); tok_a += r["used"].sum(); calls_n += calls; acc_c += ca * n; tok_c += ct * n
            prices.append(f"{cal['V']}/{cal['R']}"); budgets += list(r["budget"])
        N = len(sid); b = np.array(budgets)
        vn = lambda x, f: format(x, f).replace(",", " ").replace(".", ",").replace(" ", ".")   # 1.234,5 (Vietnamese style)
        L.append(f"| {vn(cap, ',')} | {'; '.join(prices)} | {vn(100 * calls_n / N, '.1f')}% | {vn(acc_a / N, '.3f')} | {vn(acc_c / N, '.3f')} | "
                 f"{vn(tok_a / N, ',.0f')} | {vn(tok_c / N, ',.0f')} | {vn(100 * (1 - tok_a / tok_c), '.0f')}% | "
                 f"{vn(float(np.median(b)), ',.0f')}; {vn(100 * np.mean(b == 0), '.0f')}% |")
    L += ["", "Giá ghi theo hai nửa (nửa 0, nửa 1). Token/câu tính cả câu chuyển Gemini (0 token nếu hỏi ngay, b nếu bị cắt)."]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
