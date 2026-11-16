"""The outside reader on a rented box: PaddleOCR-VL behind llama-server reads every exam image. No labels are read.
python ocr_server_02_11.py <manifest.json> <out.jsonl> [--url http://127.0.0.1:8090] [--workers 6]
"""
import argparse
import base64
import concurrent.futures as cf
import glob
import io
import json
import threading
import time

import httpx
import pyarrow.parquet as pq
from PIL import Image

MAX_SIDE, MAX_NEW = 1600, 1024


def images(want):
    for f in sorted(glob.glob("data/data/*.parquet")):
        for b in pq.ParquetFile(f).iter_batches(batch_size=8, columns=["ID", "image"]):
            for r in b.to_pylist():
                if r["ID"] in want:
                    yield r["ID"], r["image"]["bytes"]


def main():
    ag = argparse.ArgumentParser(); ag.add_argument("manifest"); ag.add_argument("out"); ag.add_argument("--url", default="http://127.0.0.1:8090"); ag.add_argument("--workers", type=int, default=6); a = ag.parse_args()
    want = {r["sample_id"] for r in json.load(open(a.manifest))}
    try:
        done = {json.loads(l)["id"] for l in open(a.out)}
    except FileNotFoundError:
        done = set()
    want -= done; print(len(want), "to read", flush=True); lock = threading.Lock(); w = open(a.out, "a", encoding="utf-8"); c = httpx.Client(timeout=600); t0 = time.time(); n = [0]

    def one(item):
        sid, raw = item; im = Image.open(io.BytesIO(raw)).convert("RGB"); im.thumbnail((MAX_SIDE, MAX_SIDE)); buf = io.BytesIO(); im.save(buf, "JPEG", quality=92); url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        for attempt in range(3):
            try:
                r = c.post(a.url + "/v1/chat/completions", json={"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "OCR:"}]}], "temperature": 0, "max_tokens": MAX_NEW}); r.raise_for_status(); j = r.json()["choices"][0]; txt = j["message"]["content"]; break
            except Exception as e:
                txt = None; err = repr(e); time.sleep(3)
        with lock:
            if txt is None:
                print("fail", sid, err[:200], flush=True); return
            w.write(json.dumps({"id": sid, "text": txt}, ensure_ascii=False) + "\n"); w.flush(); n[0] += 1
            if n[0] % 25 == 0:
                print(n[0], round((time.time() - t0) / n[0], 2), "s/img", flush=True)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        pending = set()
        for it in images(want):
            pending.add(ex.submit(one, it))
            if len(pending) >= a.workers * 2:
                _, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
        cf.wait(pending)
    print("done", n[0], flush=True)


if __name__ == "__main__":
    main()
