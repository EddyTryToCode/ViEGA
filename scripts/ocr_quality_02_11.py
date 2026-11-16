"""OCR gate of docs/view_02_11_plan.md: outside reader against the human text on the Train + Val rows. No answer labels.
python scripts/ocr_quality_02_11.py <ocr.jsonl> [...]
"""
import difflib
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

R = Path(__file__).resolve().parent.parent
ids = set((R / "results/thesis/viega/view_ids_97.txt").read_text().split()); gold = {}
for b in pq.ParquetFile(R / "data/data/cropped_random_subset_vqa-00000-of-00001.parquet").iter_batches(columns=["ID", "vn_prompt"]):
    for r in b.to_pylist():
        if r["ID"] in ids:
            gold[r["ID"]] = r["vn_prompt"].split("\nDựa vào thông tin")[0].replace("\\n", "\n")
norm = lambda t: re.sub(r"\s+", "", unicodedata.normalize("NFC", t).lower()); nums = lambda t: re.findall(r"\d+(?:[.,]\d+)?", t); words = lambda t: re.findall(r"[^\W\d_]{2,}", unicodedata.normalize("NFC", t).lower())
def recall(a, b):
    a, b = list(a), list(b)
    if not a:
        return np.nan
    hit = 0
    for x in a:
        if x in b:
            b.remove(x); hit += 1
    return hit / len(a)
for f in sys.argv[1:]:
    ocr = {json.loads(l)["id"]: json.loads(l)["text"] for l in open(f)}; q = [s for s in gold if s in ocr]; N = np.array([recall(nums(gold[s]), nums(ocr[s])) for s in q]); W = np.array([recall(words(gold[s]), words(ocr[s])) for s in q]); C = np.array([difflib.SequenceMatcher(None, norm(gold[s]), norm(ocr[s]), autojunk=False).ratio() for s in q]); L = np.array([len(ocr[s]) for s in q])
    print(f"{Path(f).name}: {len(q)} rows | số: trung vị {np.nanmedian(N):.3f}, trung bình {np.nanmean(N):.3f} | từ: {np.median(W):.3f} / {W.mean():.3f} | ký tự (ratio): {np.median(C):.3f} / {C.mean():.3f} | dài trung vị {int(np.median(L))}, tối đa {L.max()} | rỗng {int((L < 5).sum())}")
