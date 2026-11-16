"""Multi-model check (docs/plan_da_mo_hinh.md, hash in docs/plan_da_mo_hinh.sha256), step 3: score every model with the same protocol.
917 Chấm items (VMMU 417 + EXAMS-V 500), verified labels v1.0 (corrected key = blind-audit answer; broken items dropped),
5-fold cross-validation by exam (VMMU) or item (EXAMS-V), same folds for every model; tools and head as in agent 1.0, learned inside the folds.
python scripts/score_mm_08_11.py <cache.pkl> [models...]   models: 8b 4b ins (default: those with states) -> results/thesis/tables/viega/mm_08_11.md
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import explore_reserve_08_11 as E  # noqa: E402
import score_test_02_11 as T  # noqa: E402

S, A, logit, bench = E.S, E.A, E.logit, E.bench; ce = E.ce; nz = E.nz
ONE_READ = ["pre", "entropy", "text", "end", "self"]; NB = 4000
MODELS = {"8b": ("Qwen3-VL-8B-Thinking", None, None), "4b": ("Qwen3-VL-4B-Thinking", "E20/thinking4b/SC1", "states_mm/states_m4b"), "ins": ("Qwen3-VL-8B-Instruct", "E21/instruct/SC1", "states_mm/states_mins"),
          "8b@4b": ("Qwen3-VL-8B-Thinking (cùng câu với 4B, mô tả)", "same4b", "states_mm/states_m4b")}


def keys():
    """Correct answer per item: official key, or the blind-audit answer where the audit found the key wrong."""
    a = json.load(open(R / "results/thesis/viega/label_audit_v1_0.json")); fix, drop = {}, set()
    for o in a["vmmu"] + a["examsv"]:
        if o["ket_luan"] == "ĐÁP ÁN CHUẨN SAI" and o["tu_tin"] in ("HIGH", "MEDIUM"):
            fix[o["sid"]] = o["toi_giai"].split("|")[0]
        if o["ket_luan"] == "CÂU HỎNG":
            drop.add(o["sid"])
    return fix, drop


def gemini():
    G = {}
    for p in (R / "results/thesis/runs/E19/gemini_flash/C0/predictions.jsonl",):
        G.update({json.loads(l)["sample_id"]: json.loads(l) for l in open(p)})
    G.update({s: r for s, r in S.B.G.items() if s not in G}); return G


def rows_new(run, sdir, ids, Q, fix, G):
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking", local_files_only=True)  # same Qwen3 vocabulary for all three models
    recs = {json.loads(l)["sample_id"]: json.loads(l) for l in open(R / "results/thesis/runs" / run / "predictions.jsonl")}; base = R / "results/thesis/viega/probe" / sdir
    out = {k: [] for k in ("sid", "y", "pre", "end", "F", "ln", "selfp", "text", "group", "gem", "gw", "src")}
    for s in ids:
        f = next(base.glob(f"**/{s}.npz"), None)
        if s not in recs or f is None:
            continue
        r = recs[s]; m = json.loads(str(np.load(f)["meta"]))
        if not m["ans_tok"].strip().endswith("{"):
            continue
        trace = (r.get("reasoning_content") or "") or (r.get("raw_output") or ""); st = T.read_state(f, trace, tk)
        key = fix.get(s) or nz({"parsed_answer": Q[s]["ground_truth"]}); ans = nz(r); g = nz(G.get(s))
        out["sid"].append(s); out["y"].append(float(ans != key)); out["pre"].append(st["pre"]); out["end"].append(st["end"]); out["F"].append(st["F"]); out["ln"].append(float(r.get("completion_tokens") or st["ln"]))
        out["selfp"].append(st["self"]); out["text"].append(trace[-6000:]); out["group"].append(S.bench.exam(s) if not s.startswith("EXAMSV") else s)
        out["gem"].append(float(ans != g) if ans and g else np.nan); out["gw"].append(float(g != key) if g else np.nan); out["src"].append("test_en" if s.startswith("EXAMSV") else "test_vi")
    D = {k: (v if k == "text" else np.array(v) if k not in ("pre", "end", "F") else np.stack(v)) for k, v in out.items()}; D["stack"] = np.ones(len(D["y"]), bool); return D


def rows_8b(te, Q, fix, drop, G):
    D = S.take(te, ~np.isin(te["sid"], list(drop))); y = D["y"].copy(); gw = D["gw"].copy(); gem = D["gem"].copy()
    for i, s in enumerate(D["sid"]):
        if s in fix:
            ans = nz(Q[s]); y[i] = float(ans != fix[s]); g = nz(G.get(s)); gw[i] = float(g != fix[s]) if g else np.nan
        if s.startswith("EXAMSV"):
            g = nz(G.get(s)); a = nz(Q[s]); gem[i] = float(a != g) if a and g else np.nan; gw[i] = float(g != (fix.get(s) or nz({"parsed_answer": Q[s]["ground_truth"]}))) if g else np.nan
    return dict(D, y=y, gw=gw, gem=gem)


def fold_of(D):
    return np.array([int(hashlib.sha256(str(g).encode()).hexdigest(), 16) % 5 for g in D["group"]])


def cv_scores(D):
    f = fold_of(D); n = len(D["y"]); sc = {k: np.full(n, np.nan) for k in ("token", "entropy", "pre", "text", "self", "end")}; P1, PG = np.full(n, np.nan), np.full(n, np.nan)
    for k in range(5):
        tr, te_ = f != k, f == k; Tr, Te = S.take(D, tr), S.take(D, te_); oof, ev = S.fit_tools(Tr, Te)
        for c in sc:
            sc[c][te_] = ev[c]
        P1[te_] = S.head(oof, ev, Tr, ONE_READ)[0]; PG[te_] = S.head(oof, ev, Tr, ONE_READ + ["gem"])[0]
    return sc, P1, PG


def evaluate(name, D, rng):
    sc, P1, PG = cv_scores(D); y = D["y"]; gid = np.unique(D["group"], return_inverse=True)[1]; ok = np.isfinite(P1); o = []
    def ci(fn, q):
        return bench.boot_diff(lambda i: fn(q[i]), gid[q], NB)
    q = np.where(ok & np.isfinite(sc["entropy"]))[0]
    d1 = A(y[q], sc["end"][q]) - A(y[q], sc["entropy"][q]); c1, v1 = ci(lambda i: A(y[i], sc["end"][i]) - A(y[i], sc["entropy"][i]), q); p1 = float((v1 <= 0).mean())
    q2 = np.where(ok)[0]; d2 = A(y[q2], P1[q2]) - A(y[q2], sc["end"][q2]); c2, v2 = ci(lambda i: A(y[i], P1[i]) - A(y[i], sc["end"][i]), q2); p2 = float((v2 <= -.01).mean())
    qg = np.where(ok & np.isfinite(PG))[0]; yq = y[qg]; kk = int(.3 * len(qg)); on = np.zeros(len(qg), bool); on[np.argsort(np.abs(P1[qg] - .5))[:kk]] = True
    per = ce(yq, np.where(on, PG[qg], P1[qg])) - (.7 * ce(yq, P1[qg]) + .3 * ce(yq, PG[qg])); c3, v3 = bench.boot_diff(lambda i: per[i].mean(), gid[qg], NB); p3 = float((v3 >= 0).mean())
    o.append(dict(model=name, n=int(len(y)), err=float(y.mean()), auc={k: float(A(y[np.isfinite(v)], v[np.isfinite(v)])) for k, v in sc.items()}, agent=float(A(y[q2], P1[q2])),
                  per_set={st: dict(end=float(A(y[(D["src"] == st)], sc["end"][(D["src"] == st)])), agent=float(A(y[(D["src"] == st) & ok], P1[(D["src"] == st) & ok]))) for st in ("test_vi", "test_en")},
                  h1=(d1, c1, p1), h2=(d2, c2, p2), h3=(float(per.mean()), c3, p3), gem_acc=float(1 - np.nanmean(D["gw"])), acc=float(1 - y.mean())))
    # calls to Gemini to close 75% of the gap
    qq = np.where(ok & np.isfinite(D["gw"]))[0]; yy, gg = y[qq], D["gw"][qq]; tgt = (1 - yy.mean()) + .75 * (yy.mean() - gg.mean())
    def need(r):
        cur = (1 - yy).astype(float);
        for j, i in enumerate(np.argsort(-r)):
            cur[i] = 1 - gg[i]
            if cur.mean() >= tgt:
                return (j + 1) / len(qq)
        return np.nan
    o[0]["calls"] = dict(target=float(tgt), agent=need(logit(P1[qq])), end=need(sc["end"][qq]), entropy=need(np.where(np.isfinite(sc["entropy"][qq]), sc["entropy"][qq], -np.inf)), random=float(np.nanmean([need(rng.random(len(qq))) for _ in range(200)])))
    return o[0]


def holm(ps):
    order = np.argsort(ps); adj = np.zeros(len(ps)); run = 0.
    for i, k in enumerate(order):
        run = max(run, min(1., ps[k] * (len(ps) - i))); adj[k] = run
    return adj


def main():
    dev, mmr, te, Ev, Q, G0 = E.load(); fix, drop = keys(); G = gemini(); want = sys.argv[2:] or ["8b", "4b", "ins"]; rng = np.random.default_rng(2026); res = []
    ids = [s for s in te["sid"] if s not in drop]
    for m in want:
        name, run, sdir = MODELS[m]
        if run is None:
            D = rows_8b(te, Q, fix, drop, G)
        elif run == "same4b":  # descriptive only: the 8B rows restricted to the items the 4B run reached
            sub = {f.stem for f in (R / "results/thesis/viega/probe/states_mm/states_m4b").glob("**/*.npz")}; D = rows_8b(te, Q, fix, drop, G); D = S.take(D, np.isin(D["sid"], list(sub)))
        else:
            if not (R / "results/thesis/viega/probe" / sdir).exists():
                print("no states for", m); continue
            D = rows_new(run, sdir, ids, Q, fix, G)
        print(name, len(D["y"]), "items", flush=True); res.append(evaluate(name, D, rng))
    o = ["# Tác tử trên nhiều mô hình (docs/plan_da_mo_hinh.md): 917 câu Chấm, nhãn đã kiểm, kiểm định chéo 5 phần theo đề", "",
         "| Mô hình | Câu | Mô hình đúng | Số token | Entropy | Dò-trước | Tự chấm | Chữ | Dò-sau | **Tác tử** | VMMU: Dò-sau / tác tử | EXAMS-V: Dò-sau / tác tử |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        a = r["auc"]; o.append(f"| {r['model']} | {r['n']} | {r['acc']:.3f} | {a['token']:.3f} | {a['entropy']:.3f} | {a['pre']:.3f} | {a['self']:.3f} | {a['text']:.3f} | {a['end']:.3f} | **{r['agent']:.3f}** | {r['per_set']['test_vi']['end']:.3f} / {r['per_set']['test_vi']['agent']:.3f} | {r['per_set']['test_en']['end']:.3f} / {r['per_set']['test_en']['agent']:.3f} |")
    o += ["", "## Giả thuyết đăng ký trước (Holm trong từng mô hình)", "", "| Mô hình | 1. Dò-sau − entropy [KTC], p | 2. Tác tử − Dò-sau [KTC] (đạt nếu cận dưới > −0,01) | 3. Kiểm Gemini 30%: NLL bất định − ngẫu nhiên [KTC], p | p Holm (1 / 2 / 3) |", "|---|---|---|---|---|"]
    for r in res:
        (d1, c1, p1), (d2, c2, p2), (d3, c3, p3) = r["h1"], r["h2"], r["h3"]; adj = holm(np.array([p1, p2, p3]))
        o.append(f"| {r['model']} | {d1:+.3f} [{c1[0]:+.3f}; {c1[1]:+.3f}], {p1:.3f} | {d2:+.3f} [{c2[0]:+.3f}; {c2[1]:+.3f}] | {d3:+.4f} [{c3[0]:+.4f}; {c3[1]:+.4f}], {p3:.3f} | {adj[0]:.3f} / {adj[1]:.3f} / {adj[2]:.3f} |")
    o += ["", "## % câu phải gửi Gemini để đi 75% quãng từ mô hình đến Gemini", "", "| Mô hình | Mô hình / Gemini đúng | Mức cần | Tác tử | Dò-sau | Entropy | Ngẫu nhiên |", "|---|---|---|---|---|---|---|"]
    for r in res:
        c = r["calls"]; o.append(f"| {r['model']} | {r['acc']:.3f} / {r['gem_acc']:.3f} | {c['target']:.3f} | {c['agent']:.0%} | {c['end']:.0%} | {c['entropy']:.0%} | {c['random']:.0%} |")
    t = "\n".join(o) + "\n"; (S.B.OUT / "mm_08_11.md").write_text(t, encoding="utf-8"); json.dump(res, open(R / "results/thesis/viega/mm_08_11.json", "w"), default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x), indent=1); print(t)


if __name__ == "__main__":
    main()
