"""Build ViEGA experience-memory prompts for the pilot (I8 retrieved vs I9 random control).

Memory = items OUTSIDE test set T on which the agent consulted the strong model (escalated): all budget-exhausted items
X plus dev items H in the top-30% V1 risk. Each entry: question text (Qwen's own OCR) + the strong model's answer text.
Retrieval for a T item: TF-IDF (char 3–5-grams) over question text, same subject, top-3; neighbours with cosine ≥ 0.9
are dropped as near-duplicates (would leak the answer). Pilot items TR = top-30% V1-risk items of T.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths, viega  # noqa: E402

K, DUP, MAXQ, MAXA = 3, 0.90, 700, 900


def main() -> None:
    ocr = {json.loads(l)["sample_id"]: json.loads(l) for l in open(paths.RUNS_DIR / "tools/thinking/ocr/outputs.jsonl", encoding="utf-8")}
    gem = data.load_predictions(paths.GEMINI_FLASH_PREDICTIONS)
    base = data.load_predictions(paths.BASELINE_THINKING_PREDICTIONS)
    router = viega.load(paths.RESULTS_DIR / "viega" / "router_v1.json")
    T = [r["sample_id"] for r in data.read_set("T")]
    H = [r["sample_id"] for r in data.read_set("H")]
    X = [r["sample_id"] for r in data.read_set("X")]

    def risks(a0, ids):
        it = data.load_items(ids, with_images=False)
        return dict(zip(ids, viega.risk(router, np.array([viega.signals(a0[i], it[i].instruction, it[i].subject) for i in ids]))))

    rh = risks(base, H)
    h_top = sorted(H, key=lambda i: -rh[i])[: int(0.3 * len(H))]
    pool = [i for i in dict.fromkeys(X + h_top) if i in ocr and i in gem and ocr[i].get("text")]
    a0t = data.load_predictions(paths.RUNS_DIR / "E3/thinking/C0/predictions.jsonl")
    rt = risks(a0t, T)
    TR = sorted(T, key=lambda i: -rt[i])[: int(0.3 * len(T))]

    subj = lambda i: i.split("_")[0]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
    vec.fit([ocr[i]["text"] for i in pool] + [ocr[i]["text"] for i in TR if i in ocr])
    P = vec.transform([ocr[i]["text"] for i in pool])
    entry = lambda i: (f"- Câu hỏi: {ocr[i]['text'][:MAXQ].strip()}\n  Lời giải tham khảo: "
                       f"{(gem[i].get('raw_output') or '').strip()[:MAXA]}")
    rng = np.random.default_rng(3407)
    out = {"I8": {}, "I9": {}, "I8_ids": {}, "I9_ids": {}, "I8_sims": {}}
    dropped = 0
    for t in TR:
        same = [k for k, i in enumerate(pool) if subj(i) == subj(t)]
        sims = cosine_similarity(vec.transform([ocr[t]["text"]]), P[same])[0] if t in ocr and same else np.zeros(len(same))
        order = [same[k] for k in np.argsort(-sims) if sims[k] < DUP]  # most similar first, near-duplicates removed
        dropped += sum(1 for s in sims if s >= DUP)
        top = order[:K]
        rnd = list(rng.choice(same, size=min(K, len(same)), replace=False))
        out["I8"][t] = "\n".join(entry(pool[k]) for k in top)
        out["I9"][t] = "\n".join(entry(pool[k]) for k in rnd)
        out["I8_ids"][t] = [pool[k] for k in top]
        out["I9_ids"][t] = [pool[int(k)] for k in rnd]
        out["I8_sims"][t] = [float(sims[same.index(k)]) for k in top]
    (paths.RESULTS_DIR / "viega" / "memory_blocks.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    rows = [dict(r, set="TR") for r in data.read_set("T") if r["sample_id"] in set(TR)]
    data.write_set(rows, paths.SETS_DIR / "TR.csv")
    s = [x for v in out["I8_sims"].values() for x in v]
    print(f"memory pool {len(pool)} (X {len(X)} + top-30% H); pilot TR {len(TR)}; near-duplicates dropped {dropped}; "
          f"retrieved cosine median {np.median(s):.2f}, max {max(s):.2f}")


if __name__ == "__main__":
    main()
