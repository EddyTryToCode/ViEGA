"""Build the blind second-annotator package: diagnosis/annotations_v2/annotator2/ (+ annotator2.zip).

The 30 items are the `second_annotator` subset fixed in manifest.csv on 01/10 (before any label existed). Each item carries
exactly the material the final labels were made from (review_data.js: rerun trace, or the baseline answer text), plus the
image, question text and reference answer. No Claude prelabel, no reviewer decision, no Gemini output.
Agreement afterwards: python scripts/annotation_agreement.py pair results/thesis/labels/annotation_final_v2.csv <export>.csv

Run: python scripts/build_annotator2.py
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.thesis import paths  # noqa: E402

ANN = paths.BASE_DIR / "diagnosis" / "annotations_v2"
OUT = ANN / "annotator2"
BUDGET = 12000


def main() -> None:
    manifest = {r["sample_id"]: r for r in csv.DictReader(open(ANN / "manifest.csv", encoding="utf-8"))}
    review = json.loads((ANN / "review_data.js").read_text(encoding="utf-8").split("=", 1)[1].strip().rstrip(";"))
    items = []
    for it in review:
        if manifest[it["sample_id"]]["second_annotator"] != "True":
            continue
        tr = it["trace"]
        items.append({"no": it["no"], "sample_id": it["sample_id"], "image": it["sample_id"] + ".png", "domain": it["domain"],
                      "ground_truth": it["ground_truth"], "model_answer": tr["answer"], "model_correct": bool(tr["correct"]),
                      "tokens": tr["tokens"], "budget_hit": (tr["tokens"] or 0) >= BUDGET - 100,
                      "question_text": it["question_text"], "human_description": it["human_description"],
                      "reasoning": tr["reasoning"], "final": tr["final"]})
    assert len(items) == 30, len(items)
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    for it in items:
        shutil.copy(ANN / "images" / it["image"], OUT / "images" / it["image"])
    (OUT / "data.js").write_text("window.ITEMS = " + json.dumps(items, ensure_ascii=False) + ";\n", encoding="utf-8")
    zp = ANN / "annotator2.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                z.write(f, Path("annotator2") / f.relative_to(OUT))
    print(f"wrote {OUT} ({len(items)} items; {sum(i['model_correct'] for i in items)} where this run answered correctly) and {zp} "
          f"({zp.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
