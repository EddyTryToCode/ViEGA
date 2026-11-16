"""Read-then-check and start-of-thinking divergence (docs/plan_31_10.md, test 2). Runs on a GPU box, HF bf16, greedy.
For each page, the clean image and a noisy copy (Gaussian sigma 20 on the pixels the model actually sees) go through two short generations:
  read  : no thinking, "copy the question and options", at most 400 tokens. Different copies mean the model cannot read the page reliably.
  think : the normal prompt, first 256 thinking tokens. How soon the two thinking paths part ways.
Saves <out>/<sid>.json with token ids and per-step entropy of both views.
Usage: python3 readcheck.py <jobs.jsonl> <out_dir> <shard> <n_shards> [--limit N]
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from transformers import LogitsProcessor, LogitsProcessorList

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_states import load  # noqa: E402

from src.thesis import data  # noqa: E402

READ = "Hãy chép lại nguyên văn câu hỏi và toàn bộ các phương án trong hình, giữ nguyên ngôn ngữ gốc. Chỉ chép lại, không giải, không thêm lời bình."
SIGMA, N_READ, N_THINK = 20.0, 400, 256


class Rec(LogitsProcessor):
    def __init__(self):
        self.ent = []

    def __call__(self, input_ids, scores):
        lp = torch.log_softmax(scores.float(), -1)
        self.ent.append((-(lp.exp() * lp).sum(-1)).cpu().numpy())
        return scores


def fit(img, target_tokens):
    """Resize to the pixels the model sees (32x32 px per merged token), so that the noise is not averaged away by a later resize."""
    w, h = img.size
    s = (target_tokens * 1024 / (w * h)) ** 0.5
    return img.resize((max(32, round(w * s)), max(32, round(h * s))), Image.BICUBIC) if s < 1 else img


def n_text(proc, prefix):
    return len(proc.tokenizer(prefix.replace("<|image_pad|>", ""))["input_ids"]) - 2


@torch.no_grad()
def gen(model, proc, prefix, views, target, n_new):
    enc = proc(text=[prefix, prefix], images=views, return_tensors="pt", images_kwargs={"size": {"longest_edge": target * 1024, "shortest_edge": 65536}}).to(model.device)
    rec = Rec()
    out = model.generate(**enc, max_new_tokens=n_new, do_sample=False, use_cache=True, logits_processor=LogitsProcessorList([rec]))
    n0 = enc["input_ids"].shape[1]
    eos = proc.tokenizer.eos_token_id
    res = []
    for b in range(2):
        ids = out[b, n0:].tolist()
        stop = {eos, proc.tokenizer.pad_token_id, proc.tokenizer.convert_tokens_to_ids("<|im_end|>")}
        e = next((i for i, t in enumerate(ids) if t in stop), len(ids))
        res.append({"ids": ids[:e], "ent": [round(float(rec.ent[i][b]), 4) for i in range(min(e, len(rec.ent)))], "text": proc.tokenizer.decode(ids[:e])})
    return res, n0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs"); ap.add_argument("out"); ap.add_argument("shard", type=int); ap.add_argument("n_shards", type=int)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Thinking"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-read", type=int, default=N_READ); ap.add_argument("--n-think", type=int, default=N_THINK)
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    jobs = [j for i, j in enumerate(jobs) if i % a.n_shards == a.shard]
    jobs = jobs[: a.limit] if a.limit else jobs
    proc, model = load(a.model, a.device, torch.bfloat16)
    root = os.environ.get("VMMU_ROOT", "/workspace/vmmu")
    recs, t0, done = {}, time.time(), 0
    os.makedirs(a.out, exist_ok=True)
    for j in jobs:
        dst = os.path.join(a.out, j["sid"] + ".json")
        if os.path.exists(dst):
            continue
        if j["run"] not in recs:
            recs[j["run"]] = {json.loads(l)["sample_id"]: json.loads(l) for l in open(f"{root}/results/thesis/runs/{j['run']}/predictions.jsonl")}
        r = recs[j["run"]][j["sid"]]
        try:
            item = data.load_items([j["sid"]])[j["sid"]]
            img = Image.open(io.BytesIO(item.page_image)).convert("RGB")
            think_prefix = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": item.prompt}]}], tokenize=False, add_generation_prompt=True)
            target = max(64, int(r["prompt_tokens"]) - n_text(proc, think_prefix))
            clean = fit(img, target)
            rng = np.random.default_rng(int(hashlib.sha256(j["sid"].encode()).hexdigest(), 16) % (2 ** 32))
            noisy = Image.fromarray(np.clip(np.asarray(clean, np.float32) + rng.normal(0, SIGMA, (clean.size[1], clean.size[0], 3)), 0, 255).astype(np.uint8))
            read_prefix = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": READ}]}], tokenize=False, add_generation_prompt=True) + "\n</think>\n\n"
            rd, n0r = gen(model, proc, read_prefix, [clean, noisy], target, a.n_read)
            th, n0t = gen(model, proc, think_prefix, [clean, noisy], target, a.n_think)
        except Exception as e:
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            print(json.dumps({"sid": j["sid"], "error": repr(e)[:300]}), flush=True)
            continue
        tmp = dst + ".tmp"
        json.dump({"sid": j["sid"], "run": j["run"], "n_pre_read": n0r, "n_pre_think": n0t, "llama_prompt_tokens": r["prompt_tokens"], "read": rd, "think": th, "sigma": SIGMA},
                  open(tmp, "w"), ensure_ascii=False)
        os.replace(tmp, dst)
        done += 1
        if done % 5 == 0 or done <= 3:
            print(json.dumps({"shard": a.shard, "done": done, "of": len(jobs), "elapsed_min": round((time.time() - t0) / 60, 1)}), flush=True)
    print(json.dumps({"shard": a.shard, "READ_DONE": done}), flush=True)


if __name__ == "__main__":
    main()
