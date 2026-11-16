"""Question-only control (docs/plan_31_10.md, test 4): embeddings of the page image from a vision model that never solves the question.
Usage: python3 extract_page_embeddings.py <jobs.jsonl> <out.npz> [--model google/siglip-base-patch16-384]
"""
import argparse
import io
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.thesis import data  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs"); ap.add_argument("out"); ap.add_argument("--model", default="google/siglip-base-patch16-384"); ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    sids = sorted({json.loads(l)["sid"] for l in open(a.jobs) if l.strip()})
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model).to(dev).eval()
    ids, embs = [], []
    for i in range(0, len(sids), a.batch):
        chunk = sids[i:i + a.batch]
        items = data.load_items(chunk)
        imgs = [Image.open(io.BytesIO(items[s].page_image)).convert("RGB") for s in chunk]
        enc = proc(images=imgs, return_tensors="pt").to(dev)
        v = model.get_image_features(**enc)
        v = getattr(v, "pooler_output", v)
        embs.append(v.float().cpu().numpy()); ids += chunk
        if i % 160 == 0:
            print(json.dumps({"done": i + len(chunk), "of": len(sids)}), flush=True)
    np.savez_compressed(a.out, ids=np.array(ids), emb=np.concatenate(embs), model=a.model)
    print(json.dumps({"EMBED_DONE": len(ids), "dim": embs[0].shape[-1]}), flush=True)


if __name__ == "__main__":
    main()
