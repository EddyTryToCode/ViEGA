"""Hidden states and forced early answers at fixed thinking-token checkpoints (docs/early_stop_prereg.md).

For each (run, sample_id) the model re-reads its own stored trace ONCE, incrementally with a KV cache:
  <user: page image + prompt> <assistant: "<think>\n"> | reasoning[0:256] | reasoning[256:512] | ... up to 2048 tokens
At every checkpoint c in CKPTS (0 = before any thinking) it saves
  H[c]      hidden states of the last token read (LAYERS x 4096, fp16)
  P[c]      P(answer letter) when the model is forced to stop there: "\n</think>\n\nĐáp án: {" is appended,
            read, and removed again (cache.crop), so the trace itself is never altered.
Checkpoints past the end of a trace are skipped (the trace finished earlier).
Output: out/<run-tag>/<sid>.npz with H [k x L x 4096], letters (json list of k dicts), meta (json).
Positions follow Qwen3-VL M-RoPE exactly as in incremental generation: the first chunk (prompt + image) gets its 3D
positions from get_rope_index; later chunks use arange(past, past+n) + rope_deltas.

Usage: python3 extract_checkpoints.py <jobs.jsonl> <out_dir> [--model PATH] [--device auto|cuda|cpu] [--dtype float16]
       [--limit N] [--selftest N]
  --selftest N : for the first N jobs also run plain full forwards and print the max deviation (cosine of states,
                 |dP| of forced answers) between the incremental and the full computation, then exit.
jobs.jsonl lines: {"run": "E4/thinking/C0", "sid": "..."}
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.environ.get("VMMU_ROOT", "/workspace/vmmu"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.thesis import data  # noqa: E402
from extract_states import LAYERS, LETTERS, build_inputs, load, text_layers  # noqa: E402

CKPTS = [0, 256, 512, 1024, 2048]
SUFFIX = "\n</think>\n\nĐáp án: {"


class Reader:
    """Incremental reader over one item: feed chunks, grab layer states of the last token, probe forced answers."""

    def __init__(self, model, proc, in_dev):
        self.model, self.proc, self.in_dev = model, proc, in_dev
        self.layers = text_layers(model)
        self.W = model.lm_head.weight
        self.letter_ids = {ch: proc.tokenizer.convert_tokens_to_ids(ch) for ch in LETTERS}
        self.suffix_ids = torch.tensor([proc.tokenizer(SUFFIX, add_special_tokens=False)["input_ids"]], device=in_dev)

    def _hooks(self, store):
        def mk(L):
            def f(_m, _i, out):
                h = out[0] if isinstance(out, (tuple, list)) else out
                store[L] = h[0, -1].float().cpu()
            return f
        return [self.layers[L - 1].register_forward_hook(mk(L)) for L in LAYERS]

    def _positions(self, past, n):
        mm = self.model.model
        pos = torch.arange(past, past + n, device=self.in_dev).view(1, 1, -1).expand(3, 1, -1)
        return pos + mm.rope_deltas.to(self.in_dev)

    @torch.no_grad()
    def first(self, enc):
        self.model.model.rope_deltas = None
        self.cache = None
        store = {}
        hs = self._hooks(store)
        try:
            from transformers import DynamicCache
            self.cache = DynamicCache(config=self.model.config)
            out = self.model.model(**{k: v.to(self.in_dev) for k, v in enc.items()}, past_key_values=self.cache, use_cache=True)
        finally:
            for h in hs:
                h.remove()
        self.n = enc["input_ids"].shape[1]
        return torch.stack([store[L] for L in LAYERS]), out.last_hidden_state[0, -1]

    @torch.no_grad()
    def feed(self, ids):
        store = {}
        hs = self._hooks(store)
        try:
            out = self.model.model(input_ids=ids, position_ids=self._positions(self.n, ids.shape[1]),
                                   past_key_values=self.cache, use_cache=True)
        finally:
            for h in hs:
                h.remove()
        self.n += ids.shape[1]
        return torch.stack([store[L] for L in LAYERS]), out.last_hidden_state[0, -1]

    @torch.no_grad()
    def forced_answer(self):
        keep = self.n
        out = self.model.model(input_ids=self.suffix_ids, position_ids=self._positions(self.n, self.suffix_ids.shape[1]),
                               past_key_values=self.cache, use_cache=True)
        last = out.last_hidden_state[0, -1]
        self.cache.crop(keep)
        p = torch.softmax((last.to(self.W.device) @ self.W.T).float(), -1)
        return {ch: (float(p[t]) if t is not None and t >= 0 else 0.0) for ch, t in self.letter_ids.items()}


def item_inputs(proc, item, rec):
    if rec.get("condition") == "EN":  # E7: same page, English instruction (docs/runaway_prereg.md)
        from dataclasses import replace
        from src.thesis.prompts import EN_PROMPTS
        item = replace(item, prompt=EN_PROMPTS[item.prompt])
    enc, pos, n_pre, _, n_img = build_inputs(proc, item, "", "", rec.get("prompt_tokens"), pre_only=True)
    reason = rec.get("reasoning_content") or ""
    rids = proc.tokenizer(reason, add_special_tokens=False)["input_ids"]
    return enc, rids, n_pre, n_img


def run_item(reader, proc, enc, rids, in_dev):
    H, P, done = [], [], []
    h, _ = reader.first(enc)
    H.append(h); P.append(reader.forced_answer()); done.append(0)
    prev = 0
    for c in CKPTS[1:]:
        if c > len(rids):
            break
        h, _ = reader.feed(torch.tensor([rids[prev:c]], device=in_dev))
        H.append(h); P.append(reader.forced_answer()); done.append(c)
        prev = c
    return torch.stack(H).half().numpy(), P, done


@torch.no_grad()
def full_reference(model, proc, enc, rids, c, in_dev):
    """Plain forward of prompt + reasoning[:c] (+ suffix) without a cache, for the self-test."""
    layers = text_layers(model)
    sfx = proc.tokenizer(SUFFIX, add_special_tokens=False)["input_ids"]
    ids = torch.cat([enc["input_ids"], torch.tensor([rids[:c]], dtype=enc["input_ids"].dtype)], 1)
    res = {}
    for tag, seq in (("state", ids), ("answer", torch.cat([ids, torch.tensor([sfx], dtype=ids.dtype)], 1))):
        e = dict(enc); e["input_ids"] = seq
        e["attention_mask"] = torch.ones_like(seq)
        if "mm_token_type_ids" in e:
            e["mm_token_type_ids"] = torch.cat([enc["mm_token_type_ids"], torch.zeros((1, seq.shape[1] - enc["input_ids"].shape[1]), dtype=enc["mm_token_type_ids"].dtype)], 1)
        store = {}
        def mk(L):
            def f(_m, _i, out):
                h = out[0] if isinstance(out, (tuple, list)) else out
                store[L] = h[0, -1].float().cpu()
            return f
        hs = [layers[L - 1].register_forward_hook(mk(L)) for L in LAYERS]
        model.model.rope_deltas = None
        try:
            out = model.model(**{k: v.to(in_dev) for k, v in e.items()}, use_cache=False)
        finally:
            for h in hs:
                h.remove()
        res[tag] = (torch.stack([store[L] for L in LAYERS]), out.last_hidden_state[0, -1])
    W = model.lm_head.weight
    p = torch.softmax((res["answer"][1].to(W.device) @ W.T).float(), -1)
    letters = {ch: float(p[proc.tokenizer.convert_tokens_to_ids(ch)]) for ch in LETTERS}
    return res["state"][0], letters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs"); ap.add_argument("out")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Thinking"); ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="float16"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--selftest", type=int, default=0)
    ap.add_argument("--ckpts", default=",".join(map(str, CKPTS)))  # e.g. "0" = prompt only (docs/quant_prereg.md)
    a = ap.parse_args()
    CKPTS[:] = [int(x) for x in a.ckpts.split(",")]
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    if a.limit:
        jobs = jobs[: a.limit]
    proc, model = load(a.model, a.device, getattr(torch, a.dtype))
    in_dev = "cuda:0" if a.device == "auto" else a.device
    reader = Reader(model, proc, in_dev)
    root = os.environ.get("VMMU_ROOT", "/workspace/vmmu")
    recs = {}

    if a.selftest:
        worst_cos, worst_dp = 1.0, 0.0
        for j in jobs[: a.selftest]:
            if j["run"] not in recs:
                recs[j["run"]] = {json.loads(l)["sample_id"]: json.loads(l) for l in open(f"{root}/results/thesis/runs/{j['run']}/predictions.jsonl")}
            rec = recs[j["run"]][j["sid"]]; item = data.load_items([j["sid"]])[j["sid"]]
            enc, rids, n_pre, _ = item_inputs(proc, item, rec)
            H, P, done = run_item(reader, proc, enc, rids, in_dev)
            for k, c in enumerate(done):
                hs, ls = full_reference(model, proc, enc, rids, c, in_dev)
                hi = torch.tensor(H[k]).float()
                cos = float(torch.nn.functional.cosine_similarity(hi, hs, dim=-1).min())
                dp = max(abs(P[k][ch] - ls[ch]) for ch in LETTERS)
                worst_cos, worst_dp = min(worst_cos, cos), max(worst_dp, dp)
                print(json.dumps({"sid": j["sid"][:40], "ckpt": c, "min_cos": round(cos, 5), "max_dP": round(dp, 4)}), flush=True)
        print(json.dumps({"SELFTEST": "OK" if worst_cos >= 0.995 and worst_dp <= 0.03 else "FAIL", "min_cos": worst_cos, "max_dP": worst_dp}), flush=True)
        return

    t0, n = time.time(), 0
    for j in jobs:
        tag = j["run"].replace("/", "__")
        dst = os.path.join(a.out, tag, j["sid"] + ".npz")
        if os.path.exists(dst):
            continue
        if j["run"] not in recs:
            recs[j["run"]] = {json.loads(l)["sample_id"]: json.loads(l) for l in open(f"{root}/results/thesis/runs/{j['run']}/predictions.jsonl")}
        rec = recs[j["run"]][j["sid"]]
        try:
            item = data.load_items([j["sid"]])[j["sid"]]
            enc, rids, n_pre, n_img = item_inputs(proc, item, rec)
            H, P, done = run_item(reader, proc, enc, rids, in_dev)
        except Exception as e:  # OOM or a bad item: log, skip, keep going (runs unattended)
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            kind = "OOM" if isinstance(e, torch.cuda.OutOfMemoryError) else "ERR"
            print(json.dumps({"sid": j["sid"], "run": j["run"], "error": f"{kind} {e!r}"[:300]}), flush=True)
            continue
        meta = {"sid": j["sid"], "run": j["run"], "ckpts": done, "n_pre": n_pre, "n_reason_hf": len(rids), "n_img_hf": n_img,
                "completion_tokens": rec.get("completion_tokens"), "correct": bool(data.as_bool(rec.get("is_correct"))),
                "ground_truth": rec.get("ground_truth"), "parsed_answer": rec.get("parsed_answer"), "layers": LAYERS}
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp.npz"
        np.savez_compressed(tmp, H=H, letters=json.dumps(P), meta=json.dumps(meta))
        os.replace(tmp, dst)
        n += 1
        if n % 10 == 0 or n <= 3:
            print(json.dumps({"done": n, "of": len(jobs), "elapsed_min": round((time.time() - t0) / 60, 1)}), flush=True)
    print(json.dumps({"EXTRACT_DONE": n}), flush=True)


if __name__ == "__main__":
    main()
