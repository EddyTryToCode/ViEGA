"""Second scoring of docs/plan_01_11.md on the 1,126 sampled traces (temperature 0.6, same questions as part of the held-out sets, new traces). Written before these states exist.
  1. Replication: frozen models from development data applied to the new traces.
  2. Agent replay (stored Gemini answers, no new calls): the frozen agent; + checkpoint at 1,024 tokens, decided by the agent's own expected utility, no hand threshold.
     The risk models for the agent are fitted on MMMU-Pro pilot + VMMU H (without X, because the agent uses the absolute level of the risk).
  python scripts/score_e11_01_11.py --dry-run   # random states in place of the real ones: checks the code path only
  python scripts/score_e11_01_11.py --run       # ONCE -> results/thesis/tables/viega/prereg_01_11_e11.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_prereg_01_11 as P  # noqa: E402
from src.thesis import agent as ag, data, paths  # noqa: E402

OUT = paths.TABLES_DIR / "viega" / "prereg_01_11_e11.md"
RUN, TAG, CHECK, NB = "E11/thinking/SC1", "E11__thinking__SC1", 1024, 2000
out = P.out


def load_e11(ids, gem, tk, group):
    rows = []; pr = P.ap.preds(RUN)
    for s in ids:
        f = P.ap.PD / "states_e11" / TAG / f"{s}.npz"
        if not f.exists():
            continue
        z = np.load(f); r = pr[s]; tok = z["tok"].astype(np.float32)
        piece = [tk.decode([t]) for t in tk(r.get("reasoning_content") or "", add_special_tokens=False)["input_ids"][:len(tok)]]
        piv = np.array([bool(P.E.PIVOT.match(p)) for p in piece] + [False] * (len(tok) - len(piece)), bool)
        g = gem.get(s)
        rows.append(dict(sid=s, group=group, H0=z["H"][0, 5].astype(np.float32), He=z["H"][4, 2].astype(np.float32), tok=tok, piv=piv, y=P.wr(r), subj=f"{group}_{r.get('subject')}", gem=P.wr(g) if g else np.nan, ans=(r.get("parsed_answer") or "").strip().upper()))
    return rows


def fake_rows(ids, gem, group, seed):
    g = np.random.default_rng(seed); pr = P.ap.preds(RUN); rows = []
    for s in ids:
        n = max(8, int(pr[s].get("completion_tokens") or 8)); r = pr[s]; gg = gem.get(s)
        rows.append(dict(sid=s, group=group, H0=g.normal(size=4096).astype(np.float32), He=g.normal(size=4096).astype(np.float32), tok=g.normal(size=(n, 5)).astype(np.float32), piv=np.zeros(n, bool), y=P.wr(r), subj=f"{group}_{r.get('subject')}", gem=P.wr(gg) if gg else np.nan, ans=""))
    return rows


def replay(pl, S, risk_chk, check):
    n = len(S); res = {k: np.zeros(n) for k in ("call", "used", "correct", "util")}
    for i in range(n):
        p = ag.Percept(S.sid[i], S.r_loop[i], S.r_wrong[i]); plan = pl.plan(p); b = plan.budget; stop = False
        if b == 0:
            call, used = True, 0.0
        else:
            if check and b > CHECK and S.T[i] > CHECK:
                nb = pl.mem.neighbours(S.r_loop[i], S.r_wrong[i], pl.k); T = pl.mem.T[nb]; rem = np.minimum(T[T > CHECK], b) - CHECK
                if pl.V * (plan.p_gemini - (1 - risk_chk[i])) - pl.R + (rem.mean() if rem.size else 0.0) > 0:
                    call, used, stop = True, float(CHECK), True
            if not stop:
                if S.T[i] <= b:
                    call, used = not pl.keep(plan, p, S.T[i])[0], S.T[i]
                else:
                    call, used = True, float(b)
        res["call"][i], res["used"][i] = call, used
        res["correct"][i] = S.g[i] if call else S.q[i]
        res["util"][i] = pl.V * res["correct"][i] - used - pl.R * call
    return res


def main():
    ap_ = argparse.ArgumentParser(); m = ap_.add_mutually_exclusive_group(required=True); m.add_argument("--dry-run", action="store_true"); m.add_argument("--run", action="store_true")
    a = ap_.parse_args()
    if a.run:
        assert not OUT.exists(), "scored already"
    tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking", local_files_only=True)
    gm, gv = P.ap.preds("E4/gemini_flash/C0"), P.vp.jl(paths.RESULTS_DIR.parent / "frontier" / "gemini-3.8-flash" / "predictions.jsonl")
    pilot = P.ap.ids_file("mmmu_pilot_ids.txt"); H = [r["sample_id"] for r in data.read_set("H")]; X = [r["sample_id"] for r in data.read_set("X")]
    rm, rh, rx = P.load_rows("E4/thinking/C0", pilot, gm, tk, "M"), P.load_rows("E1/thinking/C0", H, gv, tk, "H"), P.load_rows("E5/thinking/C0", X, gv, tk, "X")
    tr_all, tr_mh = P.arrays(rm + rh + rx), P.arrays(rm + rh)
    pr = P.ap.preds(RUN); ids_m = [s for s in pr if s.startswith("MMMUPro_")]; ids_v = [s for s in pr if not s.startswith("MMMUPro_")]
    assert not set(ids_m) & set(pilot) and not set(ids_v) & set(H + X)
    if a.dry_run:
        out("# CHẠY THỬ MÃ: trạng thái ngẫu nhiên. Không phải kết quả."); out()
        te_m, te_v = P.arrays(fake_rows(ids_m[:200], gm, "M", 0)), P.arrays(fake_rows(ids_v, gv, "V", 1))
    else:
        out("# Kế hoạch 01/11: lời giải lấy mẫu E11 (chấm một lần)"); out()
        te_m, te_v = P.arrays(load_e11(ids_m, gm, tk, "M")), P.arrays(load_e11(ids_v, gv, tk, "V"))
    out("## Lặp lại trên lời giải mới"); out()
    rows_all = rm + rh + rx
    old = {"M": (P.load_rows("E4/thinking/C0", list(te_m["sid"]), gm, tk, "M") if a.run else None), "V": (P.load_rows("E3/thinking/C0", list(te_v["sid"]), gv, tk, "V") if a.run else None)}
    for te, name, key in ((te_m, "MMMU-Pro, lời giải lấy mẫu", "M"), (te_v, "VMMU Kiểm tra, lời giải lấy mẫu; phần học bỏ mọi câu cùng đề", "V")):
        exams = {P.exam(s) for s in te["sid"]}; tr = P.arrays([r for r in rows_all if P.exam(r["sid"]) not in exams]); S = P.frozen(tr, te)
        P.table(te, S, name)
        out(f"Đối chứng âm, xáo nhãn phần học: {P.shuffled(tr, te):.3f}."); out()
        if old[key]:
            o = P.arrays(old[key]); So = P.frozen(tr, o); pos = {s: i for i, s in enumerate(o["sid"])}; ix = np.array([pos.get(s, -1) for s in te["sid"]]); m_ = ix >= 0
            yy = te["y"][m_]
            out(f"Đối chứng cùng câu, tín hiệu của lời giải tham lam cũ đoán lời giải mới sai ({m_.sum()} câu): Dò-sau {P.auc(yy, So['end'][ix[m_]]):.3f}, Dò-trước + entropy {P.auc(yy, So['c1'][ix[m_]]):.3f}; tín hiệu của chính lời giải mới: {P.auc(yy, S['end'][m_]):.3f} và {P.auc(yy, S['c1'][m_]):.3f}."); out()
    out("## Phát lại tác tử"); out()
    _, planner, _ = ag.load_agent(paths.RESULTS_DIR / "viega" / "agent"); M = planner.mem
    sub = lambda ix: ag.Memory(M.sid[ix], M.T[ix], M.q[ix], M.g[ix], M.r_loop[ix], M.r_wrong[ix], M.source[ix])
    out("| Tập | Bản | Độ chính xác | Token so với nghĩ hết | Lượt gọi | Hiệu lợi ích/câu [KTC 95%] | Hiệu độ chính xác [KTC 95%] | Hiệu token [KTC 95%] |"); out("|---|---|---|---|---|---|---|---|")
    for test, te in (("E11-MMMU", te_m), ("E11-VMMU", te_v)):
        ix = M.source == test; mem, S = sub(~ix), sub(ix)
        pos = {s: i for i, s in enumerate(te["sid"])}; keep = np.array([s in pos for s in S.sid]); S = ag.Memory(S.sid[keep], S.T[keep], S.q[keep], S.g[keep], S.r_loop[keep], S.r_wrong[keep], S.source[keep])
        if test == "E11-VMMU":  # agent probes were trained on Câu sai, which shares 18 items with this set; those items are not scored
            cs = {r["sample_id"] for r in data.read_set("F")}; k2 = np.array([s not in cs for s in S.sid]); S = ag.Memory(S.sid[k2], S.T[k2], S.q[k2], S.g[k2], S.r_loop[k2], S.r_wrong[k2], S.source[k2])
        exams = {P.exam(s) for s in S.sid}; tr_safe = P.arrays([r for r in rm + rh if P.exam(r["sid"]) not in exams])
        order = np.array([pos[s] for s in S.sid]); Sc = P.frozen(tr_safe, te)
        cal = ag.calibrate(mem, fallback=True); V, Rp = cal["best"]["V"], cal["best"]["R"]; pl = ag.Planner(mem, V, Rp)
        chk = Sc["c1024"][order]; base = replay(pl, S, chk, False); tot = S.T.sum(); g = np.random.default_rng(3407); n = len(S.sid)
        for name, check in (("Tác tử đã đóng băng", False), ("+ điểm kiểm 1.024", True)):
            r = replay(pl, S, chk, check); cu, ca, ct = [], [], []
            for _ in range(NB):
                i = g.integers(0, n, n); cu.append((r["util"][i] - base["util"][i]).mean()); ca.append((r["correct"][i] - base["correct"][i]).mean()); ct.append((r["used"][i] - base["used"][i]).sum() / S.T[i].sum())
            fmt = lambda v, f: f"{np.mean(v):{f}} [{np.percentile(v, 2.5):{f}}; {np.percentile(v, 97.5):{f}}]"
            out(f"| {test} (V = {V}, R = {Rp}) | {name} | {r['correct'].mean():.3f} | {r['used'].sum() / tot:.1%} | {r['call'].mean():.1%} | {fmt(cu, '+.0f')} | {fmt(ca, '+.3f')} | {fmt(ct, '+.1%')} |")
            m_ = int(r["call"].sum()); srt = np.sort(S.T)[::-1]; Xc = srt[m_] if m_ < n else 0.0; capu = np.minimum(S.T, Xc); capc = np.where(S.T > Xc, S.g, S.q)
            out(f"| {test} | Đối chứng: hạn token cùng số lượt gọi với dòng trên | {capc.mean():.3f} | {capu.sum() / tot:.1%} | {m_ / n:.1%} | | | |")
    out()
    if a.run:
        OUT.write_text("\n".join(P.L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
