"""Build the blind human-annotation set v2 (100 failures) for diagnosis/annotations_v2/.

Selection (seed 3407): all 65 baseline failures of set H + 35 from set F (IQTest 10, the rest
proportional over the other domains), excluding items already in the v1 gold sheet. Output:
    images/<sample_id>.png    page images
    items.js                  window.ITEMS = [...] (display order shuffled; no automatic labels)
    manifest.csv              selection + overlap flags (second annotator, re-annotation)
Run: python scripts/build_annotation_v2.py
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import data, paths  # noqa: E402
from src.thesis.data import _largest_remainder  # noqa: E402

OUT = paths.BASE_DIR / "diagnosis" / "annotations_v2"
SEED = 3407


def main() -> None:
    rng = random.Random(SEED)
    gold_ids = {r["sample_id"] for r in csv.DictReader(open(paths.GOLD_ANNOTATIONS, encoding="utf-8-sig"))}
    h = [r for r in data.read_set("H") if not r["baseline_correct"]]
    f = [r for r in data.read_set("F") if r["sample_id"] not in gold_ids]

    by_dom = defaultdict(list)
    for r in sorted(f, key=lambda r: r["sample_id"]):
        by_dom[r["subject"]].append(r)
    alloc = {"IQTest": 10}
    rest = {d: len(v) for d, v in by_dom.items() if d != "IQTest"}
    alloc.update(_largest_remainder({d: float(c) for d, c in rest.items()}, 25, rest))
    f_pick = [r for d in sorted(by_dom) for r in rng.sample(by_dom[d], alloc.get(d, 0))]
    chosen = h + f_pick
    assert len(chosen) == 100, len(chosen)

    ids = [r["sample_id"] for r in chosen]
    second = set(rng.sample(ids, 30))   # second annotator (inter-rater)
    reannot = set(rng.sample(ids, 30))  # same annotator after >= 3 days (intra-rater)

    base = data.load_predictions(paths.BASELINE_THINKING_PREDICTIONS)
    items = data.load_items(ids)
    human = data.load_human_variants(with_images=False)
    (OUT / "images").mkdir(parents=True, exist_ok=True)

    order = ids[:]
    rng.shuffle(order)
    meta = {r["sample_id"]: r for r in chosen}
    records = []
    for n, sid in enumerate(order, 1):
        it, b = items[sid], base[sid]
        (OUT / "images" / f"{sid}.png").write_bytes(it.page_image)
        tokens = int(float(b.get("completion_tokens") or 0))
        records.append({
            "no": n, "sample_id": sid, "set": meta[sid]["set"], "domain": it.subject,
            "visual_type": meta[sid]["visual_type"], "ground_truth": it.ground_truth,
            "model_answer": b.get("parsed_answer"), "completion_tokens": tokens,
            "budget_exhausted": tokens >= data.BUDGET_EXHAUSTED_TOKENS,
            "reasoning": b.get("raw_output") or "",
            "human_description": human[sid].description if sid in human else None,
            "question_text_reference": human[sid].question_text if sid in human else None,
            "second_annotator": sid in second,
            "reannotation": sid in reannot,
        })
    (OUT / "items.js").write_text("window.ITEMS = " + json.dumps(records, ensure_ascii=False) + ";\n", encoding="utf-8")
    with open(OUT / "manifest.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["no", "sample_id", "set", "domain", "visual_type", "budget_exhausted", "second_annotator", "reannotation"])
        for r in records:
            w.writerow([r["no"], r["sample_id"], r["set"], r["domain"], r["visual_type"], r["budget_exhausted"], r["sample_id"] in second, r["sample_id"] in reannot])
    print(f"wrote {len(records)} items to {OUT}; H={len(h)} F={len(f_pick)} alloc={alloc}")


if __name__ == "__main__":
    main()
