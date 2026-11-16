"""Thinking traces and reliability features on public benchmarks (docs/plan_01_11.md). Runs on a GPU box, HF, greedy, one stream.
For each item: generate the thinking trace with per-step entropy, then re-read prompt + trace + answer frame once to get the same arrays as extract_states.py.
Saves <out>/<bench>/<safe id>.npz with H [5 x 8 x 4096], tok [n_reason x 5], letters, live_ent, meta (answer, label, tokens, seconds).
Usage: python3 benchmark_traces.py <jobs.jsonl> <out_dir> <shard> <n_shards> [--max-new N] [--deadline-min M] [--device cuda] [--dtype bfloat16]
  jobs.jsonl lines: {"bench": "aokvqa" | "mmmu", "id": "..."}
"""
import argparse
import ast
import json
import os
import re
import sys
import time

import numpy as np
import torch
from transformers import LogitsProcessor, LogitsProcessorList

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_states import extract, load  # noqa: E402

FRAME = "Đáp án: {"
ASK = "Answer the multiple-choice question. Put your choice in curly brackets with the option letter, e.g., {Z}"
MAX_IMG_TOKENS = 4096


class Rec(LogitsProcessor):
    def __init__(self):
        self.ent = []

    def __call__(self, input_ids, scores):
        lp = torch.log_softmax(scores.float(), -1)
        self.ent.append(float(-(lp.exp() * lp).sum(-1)[0]))
        return scores


def load_bench(bench, want):
    from datasets import get_dataset_config_names, load_dataset
    want, items = set(want), {}
    if bench == "aokvqa":
        for r in load_dataset("HuggingFaceM4/A-OKVQA", split="validation"):
            if r["question_id"] in want:
                items[r["question_id"]] = {"images": [r["image"].convert("RGB")], "question": r["question"], "options": list(r["choices"]), "answer": chr(65 + int(r["correct_choice_idx"])), "group": "aokvqa"}
        return items
    for cfg in get_dataset_config_names("MMMU/MMMU"):
        if not any(s.split("_", 1)[1].rsplit("_", 1)[0] == cfg for s in want):
            continue
        for r in load_dataset("MMMU/MMMU", cfg, split="validation"):
            if r["id"] not in want:
                continue
            opts = ast.literal_eval(r["options"]); text = r["question"] + " " + " ".join(opts)
            tags = sorted(set(int(k) for k in re.findall(r"<image (\d+)>", text)))
            items[r["id"]] = {"images": [r[f"image_{k}"].convert("RGB") for k in tags if r.get(f"image_{k}") is not None], "question": r["question"], "options": opts, "answer": r["answer"].strip(), "group": cfg}
    return items


def prompt_text(it):
    opts = "\n".join(f"({chr(65 + i)}) {o}" for i, o in enumerate(it["options"]))
    return f"{it['question']}\n\nOptions:\n{opts}\n\n{ASK}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs"); ap.add_argument("out"); ap.add_argument("shard", type=int); ap.add_argument("n_shards", type=int)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Thinking"); ap.add_argument("--max-new", type=int, default=12000); ap.add_argument("--deadline-min", type=float, default=0)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    jobs = [j for i, j in enumerate(jobs) if i % a.n_shards == a.shard]
    proc, model = load(a.model, a.device, getattr(torch, a.dtype))
    in_dev = "cuda:0" if a.device == "auto" else a.device
    items = {}
    for b in sorted({j["bench"] for j in jobs}):
        items[b] = load_bench(b, [j["id"] for j in jobs if j["bench"] == b])
    kw = {"images_kwargs": {"size": {"longest_edge": MAX_IMG_TOKENS * 1024, "shortest_edge": 65536}}}
    end_id = proc.tokenizer.convert_tokens_to_ids("</think>")
    stop = {proc.tokenizer.eos_token_id, proc.tokenizer.pad_token_id, proc.tokenizer.convert_tokens_to_ids("<|im_end|>")}
    t0, done, gen_tok, gen_s = time.time(), 0, 0, 0.0
    for j in jobs:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", j["id"]); dst = os.path.join(a.out, j["bench"], safe + ".npz")
        if os.path.exists(dst):
            continue
        if a.deadline_min and (time.time() - t0) / 60 > a.deadline_min:
            print(json.dumps({"shard": a.shard, "deadline": True, "done": done}), flush=True)
            break
        try:
            it = items[j["bench"]][j["id"]]
            content = [{"type": "image"} for _ in it["images"]] + [{"type": "text", "text": prompt_text(it)}]
            prefix = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
            enc = proc(text=[prefix], images=it["images"] or None, return_tensors="pt", **(kw if it["images"] else {}))
            enc = {k: v.to(in_dev) for k, v in enc.items()}
            n_pre = enc["input_ids"].shape[1]
            rec = Rec(); t1 = time.time()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, use_cache=True, logits_processor=LogitsProcessorList([rec]))
            dt = time.time() - t1
            ids = out[0, n_pre:].tolist()
            e = next((i for i, t in enumerate(ids) if t in stop), len(ids))
            ids = ids[:e]
            k = ids.index(end_id) if end_id in ids else len(ids)
            reasoning = proc.tokenizer.decode(ids[:k], skip_special_tokens=False); after = proc.tokenizer.decode(ids[k + 1:], skip_special_tokens=True)
            found = re.findall(r"\{\s*\(?([A-Z])\)?\s*\}", after)
            ans = found[-1] if found else ""
            suffix = "\n</think>\n\n" + FRAME
            enc2 = proc(text=[prefix + reasoning + suffix], images=it["images"] or None, return_tensors="pt", **(kw if it["images"] else {}))
            n_suf = len(proc.tokenizer(suffix)["input_ids"]); n_all = enc2["input_ids"].shape[1]; n_reason = max(0, n_all - n_suf - n_pre)
            pos = {"pre": n_pre - 1, "end": n_all - 1}
            for q, name in ((0.25, "r25"), (0.5, "r50"), (0.75, "r75")):
                pos[name] = n_pre - 1 + int(round(q * n_reason))
            H, tok, letters, _ = extract(model, proc, enc2, pos, n_pre, n_reason, a.device)
        except Exception as ex:
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            print(json.dumps({"id": j["id"], "error": repr(ex)[:300]}), flush=True)
            continue
        meta = {"id": j["id"], "bench": j["bench"], "group": it["group"], "answer": it["answer"], "parsed": ans, "wrong": ans != it["answer"], "n_pre": n_pre, "n_reason": n_reason, "n_gen": len(ids), "finished": end_id in ids and e < a.max_new,
                "seconds": round(dt, 1), "n_images": len(it["images"]), "dtype": a.dtype, "frame": FRAME}
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp.npz"
        np.savez_compressed(tmp, H=H, tok=tok, letters=json.dumps(letters), live_ent=np.array(rec.ent[:k], np.float16), meta=json.dumps(meta), reasoning=reasoning)
        os.replace(tmp, dst)
        done += 1; gen_tok += len(ids); gen_s += dt
        print(json.dumps({"shard": a.shard, "done": done, "of": len(jobs), "id": j["id"], "n_gen": len(ids), "tok_per_s": round(gen_tok / max(gen_s, 1e-6), 1), "elapsed_min": round((time.time() - t0) / 60, 1)}), flush=True)
    print(json.dumps({"shard": a.shard, "BENCH_DONE": done, "gen_tok": gen_tok, "gen_s": round(gen_s)}), flush=True)


if __name__ == "__main__":
    main()
