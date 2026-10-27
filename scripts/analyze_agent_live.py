"""Pre-registered scoring of the LIVE ViEGA agent run (docs/agent_live_prereg.md). Written BEFORE the run. Run once:
python scripts/analyze_agent_live.py -> results/thesis/tables/viega/agent_live.md
Inputs: results/thesis/agent_live/{episodes,qwen_records,percepts}.jsonl (from /kaggle/working/agent_live.zip).
Dry run (code check only): AGENT_DRYRUN=<dir> reads <dir>/out/*.jsonl (mock run that replays E11 traces).
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import agent as ag  # noqa: E402
from src.thesis import paths, stats  # noqa: E402

DRY = os.environ.get("AGENT_DRYRUN")
LIVE = Path(DRY) / "out" if DRY else paths.RESULTS_DIR / "agent_live"
OUT = Path(DRY) / "agent_live_DRYRUN.md" if DRY else paths.TABLES_DIR / "viega" / "agent_live.md"
NB, RNG = 2000, np.random.default_rng(2030)
NI_ACC, EQ_TOK, EQ_ACC = -0.05, (0.85, 1.15), 0.05


def jl(path, key="sample_id"):
    return {json.loads(l)[key]: json.loads(l) for l in open(path, encoding="utf-8") if l.strip()}


def cap_matched(T, q, g, m):
    s = np.sort(T)[::-1]; X = s[m] if m < len(s) else 0.0
    call = T > X
    return np.minimum(T, X), np.where(call, g, q), float(X)


def kethop(T, q, g, r_loop, X=6000, K=0.10):
    n = len(T); pre = np.zeros(n, bool); pre[np.argsort(-r_loop, kind="stable")[:int(round(K * n))]] = True
    call = pre | (T > X)
    return np.where(pre, 0, np.minimum(T, X)), np.where(call, g, q), call


def main() -> None:
    eps = [json.loads(l) for l in open(LIVE / "episodes.jsonl", encoding="utf-8") if l.strip()]
    err = [e for e in eps if "error" in e]; eps = [e for e in eps if "error" not in e]
    qrec = {}
    for l in open(LIVE / "qwen_records.jsonl", encoding="utf-8"):
        if l.strip():
            r = json.loads(l); qrec[r["sample_id"]] = r
    perc = jl(LIVE / "percepts.jsonl", "sid")
    e11 = jl(paths.RUNS_DIR / "E11/thinking/SC1/predictions.jsonl")
    gm = jl(paths.RUNS_DIR / "E4/gemini_flash/C0/predictions.jsonl"); gv = jl(paths.RESULTS_DIR.parent / "frontier/gemini-3.8-flash/predictions.jsonl")
    gem_ok = lambda s: bool((gm[s] if s.startswith("MMMUPro_") else gv[s])["is_correct"])
    probes, planner, cfg = ag.load_agent(paths.RESULTS_DIR / "viega" / "agent")

    sid = [e["sid"] for e in eps]; n = len(sid)
    bench = np.array(["MMMU-Pro" if s.startswith("MMMUPro_") else "VMMU" for s in sid])
    call = np.array([e["called"] for e in eps], bool)
    tok = np.array([e["tokens"] for e in eps], float)
    acc = np.array([gem_ok(s) if c else bool(qrec[s]["is_correct"]) for s, c in zip(sid, call)], float)
    g = np.array([gem_ok(s) for s in sid], float)
    T = np.array([e11[s]["completion_tokens"] for s in sid], float); q = np.array([bool(e11[s]["is_correct"]) for s in sid], float)
    rl = np.array([perc[s]["r_loop"] for s in sid]); rw = np.array([perc[s]["r_wrong"] for s in sid])
    rep = ag.replay(planner, sid, rl, rw, T, q, g, exclude_self=True)

    def g1(idx):
        m = int(call[idx].sum()); ct, ca, X = cap_matched(T[idx], q[idx], g[idx], m)
        return tok[idx].mean() - ct.mean(), acc[idx].mean() - ca.mean(), ct.mean(), ca.mean(), X

    full = np.arange(n)
    d_tok, d_acc, cap_tok, cap_acc, Xc = g1(full)
    ratio = tok.mean() / rep["used"].mean(); d_rep = acc.mean() - rep["correct"].mean()
    B = {"dt": [], "da": [], "ratio": [], "drep": []}
    for _ in range(NB):
        i = RNG.integers(0, n, n)
        a, b, _, _, _ = g1(i)
        B["dt"].append(a); B["da"].append(b)
        B["ratio"].append(tok[i].mean() / rep["used"][i].mean()); B["drep"].append(acc[i].mean() - rep["correct"][i].mean())
    B = {k: np.array(v) for k, v in B.items()}
    p1 = float((B["dt"] >= 0).mean())
    p2 = float(max((B["ratio"] <= EQ_TOK[0]).mean(), (B["ratio"] >= EQ_TOK[1]).mean()))
    p3 = float(max((B["drep"] <= -EQ_ACC).mean(), (B["drep"] >= EQ_ACC).mean()))
    holm = stats.holm({"G1": p1, "G2": p2, "G3": p3})
    lo_acc = float(np.percentile(B["da"], 2.5))
    ok1 = holm["G1"]["p_holm"] < 0.05 and lo_acc > NI_ACC
    ci = lambda v, a=2.5: f"[{np.percentile(v, a):+.3f}; {np.percentile(v, 100 - a):+.3f}]"
    cit = lambda v: f"[{np.percentile(v, 2.5):+.0f}; {np.percentile(v, 97.5):+.0f}]"
    verdict = lambda ok: "ĐẠT" if ok else "KHÔNG ĐẠT"

    L = ["# Tác tử ViEGA chạy thật — kết quả đăng ký trước (docs/agent_live_prereg.md)" + (" — DRY RUN" if DRY else ""), "",
         f"Câu đã xong: {n} (VMMU {int((bench == 'VMMU').sum())}, MMMU-Pro {int((bench == 'MMMU-Pro').sum())}); lỗi: {len(err)}. "
         f"Giá V = {cfg['prices']['V']}, R = {cfg['prices']['R']}, k = {cfg['prices']['k']}; bộ nhớ {len(planner.mem)} lời giải.", "",
         "## Kiểm định (Holm cho 3)", "",
         "| | Tác tử chạy thật | Đối chứng | Hiệu / tỉ số [KTC] | p | p Holm | Kết luận |", "|---|---|---|---|---|---|---|",
         f"| G1: token/câu — so với Hạn token cùng lượt gọi (X' = {Xc:.0f}; lượt gọi {call.mean():.1%}) | {tok.mean():.0f} | {cap_tok:.0f} | "
         f"{d_tok:+.0f} {cit(B['dt'])} | {p1:.4f} | {holm['G1']['p_holm']:.4f} | {verdict(ok1)} |",
         f"| G1: độ chính xác (không kém quá 5 điểm) | {acc.mean():.3f} | {cap_acc:.3f} | {d_acc:+.3f} {ci(B['da'])} | – | – | "
         f"{'cận dưới > −0,05' if lo_acc > NI_ACC else 'cận dưới ≤ −0,05'} |",
         f"| G2: token chạy thật / phát lại trong [0,85; 1,15] | {tok.mean():.0f} | {rep['used'].mean():.0f} | {ratio:.3f} "
         f"[{np.percentile(B['ratio'], 5):.3f}; {np.percentile(B['ratio'], 95):.3f}] (KTC 90%) | {p2:.4f} | {holm['G2']['p_holm']:.4f} | {verdict(holm['G2']['p_holm'] < 0.05)} |",
         f"| G3: độ chính xác chạy thật − phát lại trong ±0,05 | {acc.mean():.3f} | {rep['correct'].mean():.3f} | {d_rep:+.3f} {ci(B['drep'], 5)} (KTC 90%) | "
         f"{p3:.4f} | {holm['G3']['p_holm']:.4f} | {verdict(holm['G3']['p_holm'] < 0.05)} |", ""]

    L += ["## Mô tả theo bộ đề", "", "| Bộ đề | Chính sách | Độ chính xác | Token/câu | Lượt gọi Gemini |", "|---|---|---|---|---|"]
    for bname in ("VMMU", "MMMU-Pro"):
        ix = np.where(bench == bname)[0]
        if not len(ix):
            continue
        ct, ca, X = cap_matched(T[ix], q[ix], g[ix], int(call[ix].sum()))
        kt, ka, kc = kethop(T[ix], q[ix], g[ix], rl[ix])
        rows = [("**Tác tử chạy thật**", acc[ix].mean(), tok[ix].mean(), call[ix].mean()),
                ("Tác tử phát lại (lời giải E11)", rep["correct"][ix].mean(), rep["used"][ix].mean(), rep["call"][ix].mean()),
                (f"Hạn token cùng lượt gọi (X' = {X:.0f}, E11)", ca.mean(), ct.mean(), call[ix].mean()),
                ("ViEGA-Kết hợp(6.000) (E11)", ka.mean(), kt.mean(), kc.mean()),
                ("Nghĩ hết (E11)", q[ix].mean(), T[ix].mean(), 0.0), ("Gemini mọi câu", g[ix].mean(), 0.0, 1.0)]
        L += [f"| {bname} ({len(ix)}) | {a} | {b:.3f} | {c:.0f} | {d:.1%} |" for a, b, c, d in rows]
    L.append("")

    bud = Counter(int(e["budget"]) for e in eps)
    diag = Counter(e["plan"]["diagnosis"].split(" (")[0] for e in eps)
    post = sum(1 for e in eps for s in e["steps"] if s["kind"] == "tự kiểm sau khi trả lời" and not s["keep"])
    fa = np.array([e["plan"]["forecast"]["acc"] for e in eps]); ft = np.array([e["plan"]["forecast"]["tokens"] for e in eps])
    fc = np.array([e["plan"]["forecast"]["call"] for e in eps])
    L += ["## Tác tử đã quyết định gì", "",
          "Ngân sách đã chọn (token: số câu): " + ", ".join(f"{b}: {c}" for b, c in sorted(bud.items())) + ".",
          "Tự chẩn đoán: " + ", ".join(f"{k}: {v}" for k, v in diag.most_common()) + f". Tự kiểm sau khi trả lời đã chuyển {post} câu.", "",
          "| | Dự báo của tác tử (trung bình) | Thực tế chạy thật |", "|---|---|---|",
          f"| Độ chính xác | {fa.mean():.3f} | {acc.mean():.3f} |", f"| Token/câu | {ft.mean():.0f} | {tok.mean():.0f} |",
          f"| Lượt gọi Gemini | {fc.mean():.1%} | {call.mean():.1%} |", ""]

    sec = np.array([e["seconds"] for e in eps]); sens = np.array([perc[s].get("ms", 0) / 1000 for s in sid])
    gsec = np.array([sum(st.get("seconds", 0) for st in e["steps"] if st["kind"] == "gọi công cụ Gemini") for e in eps])
    think = np.array([sum(st.get("seconds", 0) for st in e["steps"] if st["kind"] == "suy nghĩ") for e in eps])
    starts = np.array([e.get("wall_start", 0) for e in eps]); span_h = (starts.max() + sec[starts.argmax()] - starts.min()) / 3600 if n > 1 else float("nan")
    e11_lat = statistics.mean(e11[s]["latency_ms"] / 1000 for s in sid)
    L += ["## Thời gian thật", "",
          f"Đọc đề + tự đánh giá (GPU 1, NF4): trung vị {np.median(sens):.1f} giây/câu. Suy nghĩ (llama.cpp, gồm đọc ảnh): trung bình "
          f"{think.mean():.0f} giây/câu. Gemini (độ trễ đã ghi, chỉ câu được chuyển): trung bình {gsec[call].mean() if call.any() else 0:.1f} giây. "
          f"Toàn bộ một câu (không kể chờ cảm nhận): trung bình {(think + gsec).mean():.0f} giây; E11 nghĩ hết cùng câu: {e11_lat:.0f} giây.",
          f"Thông lượng: {n} câu trong {span_h:.2f} giờ hoạt động của tác tử ({n / span_h:.0f} câu/giờ trên tối đa 2 T4).", ""]

    q4 = []
    for s in sid:
        tag = "E4__thinking__C0" if s.startswith("MMMUPro_") else "E3__thinking__C0"
        f = paths.RESULTS_DIR / "viega/probe/states_q4" / tag / f"{s}.npz"
        if f.exists():
            q4.append((perc[s].get("r_loop_raw", perc[s]["r_loop"]), probes["loop"](np.load(f)["H"][0].astype(np.float32))))
    if q4:
        a, b = np.array(q4).T
        L += [f"Điểm r_loop thô chạy thật so với bản 4-bit đọc ngày 26/10 ({len(q4)} câu): tương quan {np.corrcoef(a, b)[0, 1]:.4f}, "
              f"sai khác tuyệt đối lớn nhất {np.abs(a - b).max():.4f}.", ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
