"""Outside reader for the "đổi góc nhìn" tool: PaddleOCR-VL, a different family from Qwen, reads each exam image. No labels are read here.
python scripts/ocr_paddlevl_02_11.py <ids.txt> <parquet ...> -- <out.jsonl>   # resumes; one JSON line per image
"""
import io
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "PaddlePaddle/PaddleOCR-VL"; MAX_SIDE = 1600; MAX_NEW = 1024


def main():
    a = sys.argv[1:]; cut = a.index("--"); ids = set(Path(a[0]).read_text().split()); files, out = a[1:cut], Path(a[cut + 1]); done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(MODEL); model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval(); t0 = time.time(); n = 0
    with open(out, "a", encoding="utf-8") as w:
        for f in files:
            for b in pq.ParquetFile(f).iter_batches(batch_size=16, columns=["ID", "image"]):
                for r in b.to_pylist():
                    if r["ID"] not in ids or r["ID"] in done:
                        continue
                    im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"); im.thumbnail((MAX_SIDE, MAX_SIDE))
                    msg = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": "OCR:"}]}]
                    x = proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(dev)
                    with torch.inference_mode():
                        g = model.generate(**x, max_new_tokens=MAX_NEW, do_sample=False)
                    txt = proc.decode(g[0][x["input_ids"].shape[1]:], skip_special_tokens=True); w.write(json.dumps({"id": r["ID"], "text": txt}, ensure_ascii=False) + "\n"); w.flush(); done.add(r["ID"]); n += 1
                    if n % 10 == 0:
                        print(n, round((time.time() - t0) / n, 2), "s/img", flush=True)


if __name__ == "__main__":
    main()
