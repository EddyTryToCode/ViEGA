"""VisualPRM-8B-v1.1 step scores for the jobs in modal_bundle_p (docs/plan_07_11.md part B). One L4, bf16, model cached in volume viega-models.
  modal run scripts/modal_prm_07_11.py --limit 3     # smoke -> viega-p-out/smoke.jsonl
  modal run --detach scripts/modal_prm_07_11.py      # all jobs -> viega-p-out/prm.jsonl
"""
import json
import os
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent; REPO = "OpenGVLab/VisualPRM-8B-v1_1"
image = (modal.Image.debian_slim(python_version="3.11").pip_install("torch==2.5.1", "torchvision==0.20.1", "transformers==4.47.1", "accelerate==1.2.1", "einops", "timm", "sentencepiece", "pillow", "pyarrow", "huggingface_hub[hf_transfer]==0.27.0")
         .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"}).add_local_dir(ROOT / "modal_bundle_p", "/root/p", copy=True))
models = modal.Volume.from_name("viega-models"); out = modal.Volume.from_name("viega-p-out", create_if_missing=True); app = modal.App("viega-prm", image=image)


@app.function(gpu="L4", volumes={"/models": models, "/out": out}, timeout=3 * 3600)
def score(limit: int = 0, name: str = "prm.jsonl") -> str:
    import io

    import pyarrow.parquet as pq
    import torch
    import torchvision.transforms as T
    from huggingface_hub import snapshot_download
    from PIL import Image
    from torchvision.transforms.functional import InterpolationMode
    from transformers import AutoModel, AutoTokenizer
    t0 = time.time(); path = "/models/visualprm"
    if not os.path.exists(f"{path}/config.json"):
        snapshot_download(REPO, local_dir=path); models.commit()
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False); model = AutoModel.from_pretrained(path, trust_remote_code=True, low_cpu_mem_usage=True, torch_dtype=torch.bfloat16).eval().cuda()
    tf = T.Compose([T.Lambda(lambda im: im.convert("RGB")), T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    def tiles(im, max_num=6, size=448):
        w, h = im.size; ar = w / h; ratios = sorted({(i, j) for n in range(1, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if 1 <= i * j <= max_num}, key=lambda x: x[0] * x[1]); best, diff = (1, 1), 1e9
        for r in ratios:
            dd = abs(ar - r[0] / r[1])
            if dd < diff or (dd == diff and w * h > 0.5 * size * size * r[0] * r[1]):
                best, diff = r, dd
        im2 = im.resize((size * best[0], size * best[1])); parts = [im2.crop(((k % best[0]) * size, (k // best[0]) * size, (k % best[0] + 1) * size, (k // best[0] + 1) * size)) for k in range(best[0] * best[1])]
        if len(parts) > 1:
            parts.append(im.resize((size, size)))
        return torch.stack([tf(x) for x in parts])

    imgs = {r["ID"]: r["img"] for r in pq.read_table("/root/p/images.parquet").to_pylist()}; jobs = [json.loads(l) for l in open("/root/p/jobs.jsonl")]; dst = f"/out/{name}"
    done = {json.loads(l)["id"] for l in open(dst)} if os.path.exists(dst) else set(); jobs = [j for j in jobs if j["id"] not in done][: limit or None]; n = 0
    with open(dst, "a", encoding="utf-8") as w:
        for j in jobs:
            try:
                pv = tiles(Image.open(io.BytesIO(imgs[j["id"]])).convert("RGB")).to(torch.bfloat16).cuda()
                with torch.inference_mode():
                    sc = model.generate_steps_with_soft_score(tokenizer=tok, question=j["question"], response=j["steps"], pixel_values=pv)
                w.write(json.dumps({"id": j["id"], "scores": [round(x["score"], 5) for x in sc]}) + "\n")
            except Exception as e:
                w.write(json.dumps({"id": j["id"], "error": repr(e)[:300]}) + "\n")
            n += 1
            if n % 50 == 0:
                w.flush(); out.commit(); print(n, round((time.time() - t0) / 60, 1), "min", flush=True)
    out.commit(); return f"{n} jobs in {(time.time() - t0) / 60:.1f} min"


@app.local_entrypoint()
def main(limit: int = 0):
    print(score.remote(limit, "smoke.jsonl" if limit else "prm.jsonl"))
