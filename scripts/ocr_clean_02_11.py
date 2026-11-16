"""One rule for every image, fixed before any answer: drop repeated lines, cut at 4000 characters. A reader that looped gives text this short anyway.
python scripts/ocr_clean_02_11.py <in.jsonl> <out.jsonl>
"""
import json
import sys

n = c = 0
with open(sys.argv[2], "w", encoding="utf-8") as w:
    for l in open(sys.argv[1], encoding="utf-8"):
        r = json.loads(l); seen, out = set(), []
        for x in r["text"].split("\n"):
            k = x.strip()
            if k and k in seen:
                continue
            seen.add(k); out.append(x)
        t = "\n".join(out)[:4000]; c += t != r["text"]; n += 1; w.write(json.dumps({"id": r["id"], "text": t}, ensure_ascii=False) + "\n")
print(n, "rows,", c, "changed")
