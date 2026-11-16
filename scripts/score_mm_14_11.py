"""Other-family check (docs/plan_khac_ho_14_11.md, hash in docs/plan_khac_ho_14_11.sha256), step 3: score with the 08/11 protocol.
Same 917 Chấm items, verified labels v1.0, same 5 folds, same tools and head (score_mm_08_11.evaluate); only the reader of each model differs:
  4b    Qwen3-VL-4B-Thinking, now on all items it reached (08/11 states + 14/11 states), layer 24 of 36, Qwen tokenizer
  glm   GLM-4.6V-Flash (thinking), layer 27 of 40, its tokenizer; the first trace token is "<think>" and is dropped for the entropy tool
  gem   Gemma 4 12B-it (no thinking), layer 32 of 48, its tokenizer
python scripts/score_mm_14_11.py [models...] (default: 8b 4b ins glm gem) -> results/thesis/tables/viega/mm_14_11.md (+ results/thesis/viega/mm_14_11.json)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_mm_08_11 as M  # noqa: E402

T, S, E = M.T, M.S, M.E
E.CACHE = R / "results/thesis/viega/explore_reserve_cache.pkl"  # explore_reserve_08_11 reads argv[1] as the cache path; here argv holds model names
PROBE = R / "results/thesis/viega/probe"
STRICT = "--strict" in sys.argv  # sensitivity: unbraced bare letters count as no answer, the literal plan wording
NEW = {"4b": ("Qwen3-VL-4B-Thinking", "E20/thinking4b/SC1", ["states_mm/states_m4b", "states_mm14/states_m4r"], "Qwen/Qwen3-VL-8B-Thinking", 24, 0),
       "glm": ("GLM-4.6V-Flash (suy nghĩ dài)", "E23/glm46v/SC1", ["states_mm14/states_glm"], "zai-org/GLM-4.6V-Flash", 27, 1),
       "gem": ("Gemma 4 12B-it (không suy nghĩ dài)", "E24/gemma4/SC1", ["states_mm14/states_gem"], "google/gemma-4-12B-it", 32, 0),
       "mis": ("Ministral 3 8B Instruct (không suy nghĩ dài)", "E25/ministral/SC1", ["states_mm14/states_mis"], "mistralai/Ministral-3-8B-Instruct-2512-BF16", 23, 0)}


def lenient(r):
    """Bare-letter rule (docs/plan_khac_ho_14_11_lech.md): the strict answer, else an answer that is only one option symbol."""
    if r.get("parsed_answer"):
        return r
    t = re.sub(r"<\|/?(begin|end)_of_box\|>", "", r.get("raw_output") or "").strip(); m = re.fullmatch(r"\(?([A-Ja-j1-9])\)?\.?", t)
    return dict(r, parsed_answer=m.group(1).upper()) if m else r


def read_any(f, trace, tk, layer, skip):
    z = np.load(f); m = json.loads(str(z["meta"])); assert (m.get("ans_tok") or "").strip().endswith("{"), m.get("ans_tok"); i = m["layers"].index(layer)
    F, n = T.entropy_of(z["tok"][skip:], trace, tk)
    return dict(pre=z["H"][0, i].astype(np.float32), end=z["H"][3, i].astype(np.float32), F=F, ln=n, self=T.self_of(json.loads(str(z["letters"]))))


def rows_any(key, ids, Q, fix, G):
    from transformers import AutoTokenizer
    name, run, sdirs, tok_name, layer, skip = NEW[key]; tk = AutoTokenizer.from_pretrained(tok_name, **({"fix_mistral_regex": True} if "istral" in tok_name else {}))
    recs = {json.loads(l)["sample_id"]: json.loads(l) for l in open(R / "results/thesis/runs" / run / "predictions.jsonl")}
    files = {}
    for sd in sdirs:
        files.update({p.stem: p for p in (PROBE / sd).glob("**/*.npz") if "gate" not in str(p.parent.name)})
    out = {k: [] for k in ("sid", "y", "pre", "end", "F", "ln", "selfp", "text", "group", "gem", "gw", "src")}; skipped = 0
    for s in ids:
        f = files.get(s)
        if s not in recs or f is None:
            continue
        m = json.loads(str(np.load(f)["meta"]))
        if not (m.get("ans_tok") or "").strip().endswith("{") or not m.get("finite", True):
            skipped += 1; continue
        r = recs[s] if STRICT else lenient(recs[s]); trace = (r.get("reasoning_content") or "") or (r.get("raw_output") or ""); st = read_any(f, trace, tk, layer, skip)
        key_ = fix.get(s) or M.nz({"parsed_answer": Q[s]["ground_truth"]}); ans = M.nz(r); g = M.nz(G.get(s))
        out["sid"].append(s); out["y"].append(float(ans != key_)); out["pre"].append(st["pre"]); out["end"].append(st["end"]); out["F"].append(st["F"]); out["ln"].append(float(r.get("completion_tokens") or st["ln"]))
        out["selfp"].append(st["self"]); out["text"].append(trace[-6000:]); out["group"].append(S.bench.exam(s) if not s.startswith("EXAMSV") else s)
        out["gem"].append(float(ans != g) if ans and g else np.nan); out["gw"].append(float(g != key_) if g else np.nan); out["src"].append("test_en" if s.startswith("EXAMSV") else "test_vi")
    D = {k: (v if k == "text" else np.array(v) if k not in ("pre", "end", "F") else np.stack(v)) for k, v in out.items()}; D["stack"] = np.ones(len(D["y"]), bool)
    print(name, "rows", len(D["y"]), "skipped (no '{' or non-finite)", skipped, flush=True); return D


def main():
    dev, mmr, te, Ev, Q, G0 = E.load(); fix, drop = M.keys(); G = M.gemini(); want = [a for a in sys.argv[1:] if not a.startswith("--")] or ["8b", "4b", "ins", "glm", "mis"]; rng = np.random.default_rng(2026); res = []
    ids = [s for s in te["sid"] if s not in drop]
    for m in want:
        if m in NEW:
            if not any((PROBE / sd).exists() for sd in NEW[m][2]):
                print("no states for", m); continue
            D = rows_any(m, ids, Q, fix, G); name = NEW[m][0]
            if len(D["y"]) < 300:
                print(name, "under 300 items: descriptive only (plan)")
        else:
            name, run, sdir = M.MODELS[m]; D = M.rows_8b(te, Q, fix, drop, G) if run is None else M.rows_new(run, sdir, ids, Q, fix, G)
        res.append(M.evaluate(name, D, rng))
    o = ["# Tác tử trên năm mô hình (docs/plan_da_mo_hinh.md + docs/plan_khac_ho_14_11.md): 917 câu Chấm, nhãn đã kiểm, kiểm định chéo 5 phần theo đề", "",
         "| Mô hình | Câu | Mô hình đúng | Số token | Entropy | Dò-trước | Tự chấm | Chữ | Dò-sau | **Tác tử** | VMMU: Dò-sau / tác tử | EXAMS-V: Dò-sau / tác tử |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        a = r["auc"]; o.append(f"| {r['model']} | {r['n']} | {r['acc']:.3f} | {a['token']:.3f} | {a['entropy']:.3f} | {a['pre']:.3f} | {a['self']:.3f} | {a['text']:.3f} | {a['end']:.3f} | **{r['agent']:.3f}** | {r['per_set']['test_vi']['end']:.3f} / {r['per_set']['test_vi']['agent']:.3f} | {r['per_set']['test_en']['end']:.3f} / {r['per_set']['test_en']['agent']:.3f} |")
    o += ["", "## Giả thuyết đăng ký trước (Holm trong từng mô hình)", "", "| Mô hình | 1. Dò-sau − entropy [KTC], p | 2. Tác tử − Dò-sau [KTC] (đạt nếu cận dưới > −0,01) | 3. Kiểm Gemini 30%: NLL bất định − ngẫu nhiên [KTC], p | p Holm (1 / 2 / 3) |", "|---|---|---|---|---|"]
    for r in res:
        (d1, c1, p1), (d2, c2, p2), (d3, c3, p3) = r["h1"], r["h2"], r["h3"]; adj = M.holm(np.array([p1, p2, p3]))
        o.append(f"| {r['model']} | {d1:+.3f} [{c1[0]:+.3f}; {c1[1]:+.3f}], {p1:.3f} | {d2:+.3f} [{c2[0]:+.3f}; {c2[1]:+.3f}] | {d3:+.4f} [{c3[0]:+.4f}; {c3[1]:+.4f}], {p3:.3f} | {adj[0]:.3f} / {adj[1]:.3f} / {adj[2]:.3f} |")
    o += ["", "## % câu phải gửi Gemini để đi 75% quãng từ mô hình đến Gemini", "", "| Mô hình | Mô hình / Gemini đúng | Mức cần | Tác tử | Dò-sau | Entropy | Ngẫu nhiên |", "|---|---|---|---|---|---|---|"]
    for r in res:
        c = r["calls"]; o.append(f"| {r['model']} | {r['acc']:.3f} / {r['gem_acc']:.3f} | {c['target']:.3f} | {c['agent']:.0%} | {c['end']:.0%} | {c['entropy']:.0%} | {c['random']:.0%} |")
    t = "\n".join(o) + "\n"; (S.B.OUT / ("mm_14_11_strict.md" if STRICT else "mm_14_11.md")).write_text(t, encoding="utf-8"); json.dump(res, open(R / ("results/thesis/viega/mm_14_11_strict.json" if STRICT else "results/thesis/viega/mm_14_11.json"), "w"), default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x), indent=1); print(t)


if __name__ == "__main__":
    main()
