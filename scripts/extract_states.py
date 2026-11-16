"""Internal-state extraction for the probe experiment (docs/probe_plan_FROZEN.md). Runs ON a GPU box, HF bf16, forward only.

For each (run, sample_id) it re-reads the model's own trace once:
  <user: page image + prompt> <assistant: "<think>\n" + reasoning + "\n</think>\n\n" + "Đáp án: {">   (p_after framing)
and saves out/<run-tag>/<sid>.npz with
  H      [5 positions x L layers x 4096] fp16 at positions pre / r25 / r50 / r75 / end
         (pre = last token of the generation prompt, before any reasoning; end = the "{" before the answer letter)
  tok    [n_reason x 5] fp16 per reasoning token: logprob of the actual token, entropy, -mean top-k logprob for k=2,5,20
         (DeepConf token confidence, Fu et al. 2025)
  letters  P(letter) at `end` for A..J and 1..9 (p_after under bf16)
  meta   json: n_image_tokens (HF) vs llama.cpp prompt tokens, n_reason, positions
Usage: python3 extract_states.py <jobs.jsonl> <out_dir> <shard> <n_shards> [--model PATH] [--limit N] [--pre-only] [--device auto]
  --pre-only : read only the prompt (no trace); saves H[pre] only ([1 x L x 4096]) - enough for Dò-trước
  --device auto : spread the model over all visible GPUs (8B fp16 does not fit one 15 GB T4)
  --pool : (with --pre-only) also save P [2 x L x 4096] fp16 = mean over the image tokens / over the other prompt tokens
           at each layer (docs/plan_30_10.md, B1; ReLope-style pooled readout, cheap version)
  --blank : replace the page image with a white image of the same size (docs/plan_30_10.md, B2)
  jobs.jsonl lines: {"run": "E4/thinking/C0", "sid": "...", "frame": "Đáp án: {"}
"""
import argparse
import io
import json
import math
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.environ.get("VMMU_ROOT", "/workspace/vmmu"))
from src.thesis import data  # noqa: E402

LAYERS = [6, 12, 16, 20, 24, 28, 32, 36]
POS = ["pre", "r25", "r50", "r75", "end"]
KS = [2, 5, 20]
LETTERS = [chr(65 + i) for i in range(10)] + [str(i) for i in range(1, 10)]


def load(model_path, device, dtype):  # device "auto" -> device_map over all visible GPUs
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    import transformers.integrations.sdpa_attention as sdpa
    # T4 has no flash kernel: SDPA with enable_gqa then falls back to the math kernel (T x T scores per head -> OOM on
    # long reasoning traces, Kaggle 10/10). Repeating K/V instead keeps the memory-efficient kernel. Same numbers.
    sdpa.use_gqa_in_sdpa = lambda *a, **k: False
    proc = AutoProcessor.from_pretrained(model_path)
    if os.environ.get("VMMU_QUANT") == "nf4":  # docs/quant_prereg.md: 4-bit language model, vision tower + lm_head kept fp16
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                               bnb_4bit_use_double_quant=False, llm_int8_skip_modules=["visual", "lm_head"])
        model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, dtype=dtype, attn_implementation="sdpa",
                                                                device_map="auto", quantization_config=q).eval()
        return proc, model
    if device == "auto":
        n = torch.cuda.device_count()
        model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, dtype=dtype, attn_implementation="sdpa", device_map="auto",
                                                                max_memory={i: "13GiB" for i in range(n)}).eval()
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, dtype=dtype, attn_implementation="sdpa").to(device).eval()
    return proc, model


def text_layers(model):
    lm = model.model.language_model
    return lm.layers


def build_inputs(proc, item, reasoning, frame, llama_prompt_tokens, pre_only=False, blank=False):
    img = Image.open(io.BytesIO(item.page_image)).convert("RGB")
    if blank:
        img = Image.new("RGB", img.size, "white")
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": item.prompt}]}]
    prefix = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)  # ends with "<think>\n"
    # pre_only: the prompt alone. Appending the suffix to an empty trace would merge "<think>\n" + "\n</think>" into a
    # "\n\n" token, so `pre` would sit on a different token than in the full trace (gate failures 20/10)
    suffix = "" if pre_only else os.environ.get("VIEGA_THINK_CLOSE", "\n</think>\n\n") + frame  # instruct models: VIEGA_THINK_CLOSE="\n"
    kw = {}
    if llama_prompt_tokens:  # match the image-token budget llama.cpp used (32x32 px per merged token)
        n_text = len(proc.tokenizer(prefix.replace("<|image_pad|>", ""))["input_ids"]) - 2  # -"<think>\n"-ish slack
        target = max(64, int(llama_prompt_tokens) - n_text)
        kw["images_kwargs"] = {"size": {"longest_edge": target * 1024, "shortest_edge": 65536}}
    enc_pre = proc(text=[prefix], images=[img], return_tensors="pt", **kw)
    enc = proc(text=[prefix + reasoning + suffix], images=[img], return_tensors="pt", **kw)
    n_pre = enc_pre["input_ids"].shape[1]
    n_suf = len(proc.tokenizer(suffix)["input_ids"])
    n_all = enc["input_ids"].shape[1]
    n_reason = max(0, n_all - n_suf - n_pre)
    pos = {"pre": n_pre - 1, "end": n_all - 1}
    for q, name in ((0.25, "r25"), (0.5, "r50"), (0.75, "r75")):
        pos[name] = n_pre - 1 + int(round(q * n_reason))
    n_img = int((enc["input_ids"] == proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum())
    return enc, pos, n_pre, n_reason, n_img


@torch.no_grad()
def extract(model, proc, enc, pos, n_pre, n_reason, device, chunk=1024, pool=False):
    layers = text_layers(model)
    in_dev = "cuda:0" if device == "auto" else device
    want = torch.tensor([pos[p] for p in POS], device=in_dev)
    grabbed, pooled = {}, {}
    is_img = enc["input_ids"][0] == proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    in_prompt = torch.arange(is_img.shape[0]) < n_pre

    def hook(idx):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            grabbed[idx] = h[0, want.to(h.device)].float().cpu()
            if pool:
                m_img, m_txt = is_img.to(h.device), (in_prompt.to(h.device) & ~is_img.to(h.device))
                pooled[idx] = torch.stack([h[0, m_img].float().mean(0), h[0, m_txt].float().mean(0)]).cpu()
        return f

    hs = [layers[L - 1].register_forward_hook(hook(L)) for L in LAYERS]
    try:
        enc = {k: v.to(in_dev) for k, v in enc.items()}
        out = model.model(**enc, use_cache=False)
        last = out.last_hidden_state[0]  # final-norm hidden states, [T, d]
    finally:
        for h in hs:
            h.remove()
    H = torch.stack([grabbed[L] for L in LAYERS], 1)  # [5, L, d]
    ids = enc["input_ids"][0].to(last.device)
    W = model.lm_head.weight.to(last.device)
    # per reasoning token t (positions n_pre .. n_pre+n_reason-1) the prediction comes from position t-1
    rows = []
    for s in range(n_pre, n_pre + n_reason, chunk):
        e = min(s + chunk, n_pre + n_reason)
        lp = torch.log_softmax((last[s - 1:e - 1] @ W.T).float(), -1)
        act = lp.gather(1, ids[s:e, None])[:, 0]
        ent = -(lp.exp() * lp).sum(-1)
        top = lp.topk(max(KS), -1).values
        cols = [act, ent] + [-top[:, :k].mean(-1) for k in KS]
        rows.append(torch.stack(cols, 1).cpu())
    tok = torch.cat(rows, 0) if rows else torch.zeros(0, 2 + len(KS))
    pl = torch.softmax((last[pos["end"]] @ W.T).float(), -1)
    letters = {}
    for ch in LETTERS:
        t = proc.tokenizer.convert_tokens_to_ids(ch)
        letters[ch] = float(pl[t]) if t is not None and t >= 0 else 0.0
    P = torch.stack([pooled[L] for L in LAYERS], 1).half().numpy() if pool else None  # [2, L, d]
    return H.half().numpy(), tok.half().numpy(), letters, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs"); ap.add_argument("out"); ap.add_argument("shard", type=int); ap.add_argument("n_shards", type=int)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Thinking"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--pre-only", action="store_true")
    ap.add_argument("--pool", action="store_true"); ap.add_argument("--blank", action="store_true")
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    jobs = [j for i, j in enumerate(jobs) if i % a.n_shards == a.shard]
    if a.limit:
        jobs = jobs[: a.limit]
    proc, model = load(a.model, a.device, getattr(torch, a.dtype))
    root = os.environ.get("VMMU_ROOT", "/workspace/vmmu")
    recs = {}
    t0, done, ntok = time.time(), 0, 0
    for j in jobs:
        tag = j["run"].replace("/", "__")
        dst = os.path.join(a.out, tag, j["sid"] + ".npz")
        if os.path.exists(dst):
            continue
        if j["run"] not in recs:
            recs[j["run"]] = {json.loads(l)["sample_id"]: json.loads(l)
                              for l in open(f"{root}/results/thesis/runs/{j['run']}/predictions.jsonl")}
        r = recs[j["run"]][j["sid"]]
        item = data.load_items([j["sid"]])[j["sid"]]
        try:
            reasoning = "" if a.pre_only else (r.get("reasoning_content") or "")
            enc, pos, n_pre, n_reason, n_img = build_inputs(proc, item, reasoning, j["frame"], r.get("prompt_tokens"), a.pre_only, a.blank)
            H, tok, letters, P = extract(model, proc, enc, pos, n_pre, n_reason, a.device, pool=a.pool)
            if a.pre_only:  # causal model: H at `pre` does not depend on anything after it
                H, tok, letters = H[:1], tok[:0], {}
        except Exception as e:  # OOM or a bad item: log, skip, keep going (the night runs unattended)
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            kind = "OOM" if isinstance(e, torch.cuda.OutOfMemoryError) else "ERR"
            print(json.dumps({"sid": j["sid"], "run": j["run"], "error": f"{kind} {e!r}"[:300]}), flush=True)
            continue
        meta = {"sid": j["sid"], "run": j["run"], "pos": pos, "n_pre": n_pre, "n_reason": n_reason, "n_img_hf": n_img,
                "llama_prompt_tokens": r.get("prompt_tokens"), "llama_completion_tokens": r.get("completion_tokens"),
                "parsed_answer": r.get("parsed_answer"), "correct": bool(r.get("is_correct")), "layers": LAYERS, "ks": KS,
                "blank": a.blank, "pool": a.pool}
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp.npz"
        extra = {"P": P} if P is not None else {}
        np.savez_compressed(tmp, H=H, tok=tok, letters=json.dumps(letters), meta=json.dumps(meta), **extra)
        os.replace(tmp, dst)
        done += 1
        ntok += int(enc["input_ids"].shape[1])
        if done % 10 == 0 or done <= 3:
            dt = time.time() - t0
            print(json.dumps({"shard": a.shard, "done": done, "of": len(jobs), "tok_per_s": round(ntok / dt), "elapsed_min": round(dt / 60, 1)}), flush=True)
    print(json.dumps({"shard": a.shard, "EXTRACT_DONE": done}), flush=True)


if __name__ == "__main__":
    main()
