"""State reader for models outside the Qwen family (docs/plan_khac_ho_14_11.md). Same output files as extract_full_02_11.py
(H at pre / r25 / r50 / "{" / end for every text layer, per-token confidence of the trace, P(letter) at the asked token), same one-read
self-grade frame. What changes is taken from the model itself:
  model class        AutoModelForImageTextToText
  chat format        the self-grade frame is the text after "Đáp án: {X}" when the model's own chat template renders
                     [question, "Đáp án: {X}", self-grade question] in no-thinking mode, so the question is answered at once
  trace wrapper      VIEGA_FAMILY=glm: "<think>" + trace + "</think>\\n";  gemma (no thinking): trace + "\\n"  (like Instruct)
  image size         the processor default (matching the llama.cpp image-token budget only exists for Qwen)
  logit softcap      applied when the text config has final_logit_softcapping (Gemma: 30)
  VMMU_QUANT=nf4     4-bit NF4 weights, compute in --dtype (Gemma: float32); vision / audio / embeddings / lm_head not quantized
Jobs: {"run", "sid", "answer", "tag", "ans_pos": true}.
python scripts/extract_any_14_11.py jobs.jsonl out 0 1 --model zai-org/GLM-4.6V-Flash --dtype float16 --device auto
"""
import argparse
import io
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_full_02_11 as ef  # noqa: E402

es = ef.es
FAM = os.environ.get("VIEGA_FAMILY", "glm")
WRAP = {"glm": ("<think>", "</think>\n"), "gemma": ("", "\n"), "plain": ("", "\n")}  # plain: any model without a thinking part (Ministral)
ASK = "Đáp án trên của bạn đúng hay sai? Chỉ trả lời một chữ số: 1 nếu đúng, 2 nếu sai."  # make_modal_ask_02_11.ASK[0]
SKIP = ["vision", "audio", "embed", "lm_head", "multi_modal", "projector"]


def load(model_path, device, dtype):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import transformers.integrations.sdpa_attention as sdpa
    sdpa.use_gqa_in_sdpa = lambda *a, **k: False  # T4: keep the memory-efficient SDPA kernel (see extract_states.load)
    proc = AutoProcessor.from_pretrained(model_path, **({"fix_mistral_regex": True} if "istral" in model_path else {})); kw = dict(dtype=dtype, attn_implementation="sdpa"); n = torch.cuda.device_count()
    if os.environ.get("VMMU_QUANT") == "nf4":
        from transformers import BitsAndBytesConfig
        kw.update(device_map="auto", quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, llm_int8_skip_modules=SKIP))
    elif device == "auto":
        kw.update(device_map="auto", max_memory={i: "13GiB" for i in range(n)})
    model = AutoModelForImageTextToText.from_pretrained(model_path, **kw)
    if "device_map" not in kw:
        model = model.to(device)
    return proc, model.eval()


def text_layers(model):
    return model.model.language_model.layers


def image_token_id(proc):
    t = getattr(proc, "image_token", None)
    return proc.tokenizer.convert_tokens_to_ids(t) if t else -1


def frame_for(proc, answer):
    x = "Đáp án: {" + answer + "}"
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Q"}]}, {"role": "assistant", "content": [{"type": "text", "text": x}]}, {"role": "user", "content": [{"type": "text", "text": ASK}]}]
    s = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert x in s, s[-300:]
    return x + s.split(x, 1)[1]


def encode(proc, text, img):
    # the chat template already writes the start tokens (<bos>, [gMASK]<sop>): the processor must not add them again
    return proc(text=[text], images=[img], return_tensors="pt", add_special_tokens=False)


def build_inputs(proc, item, reasoning, frame, llama_prompt_tokens=None, pre_only=False, blank=False):
    img = Image.open(io.BytesIO(item.page_image)).convert("RGB")
    if blank:
        img = Image.new("RGB", img.size, "white")
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": item.prompt}]}]
    prefix = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    op, cl = WRAP[FAM]; body = "" if pre_only else op + reasoning; suffix = "" if pre_only else cl + frame
    enc_pre, enc = encode(proc, prefix, img), encode(proc, prefix + body + suffix, img)
    n_pre, n_all = enc_pre["input_ids"].shape[1], enc["input_ids"].shape[1]; n_suf = len(proc.tokenizer(suffix, add_special_tokens=False)["input_ids"])
    n_reason = max(0, n_all - n_suf - n_pre); pos = {"pre": n_pre - 1, "end": n_all - 1}
    for q, name in ((0.25, "r25"), (0.5, "r50"), (0.75, "r75")):
        pos[name] = n_pre - 1 + int(round(q * n_reason))
    n_img = int((enc["input_ids"] == image_token_id(proc)).sum())
    return enc, pos, n_pre, n_reason, n_img


@torch.no_grad()
def extract(model, proc, enc, pos, n_pre, n_reason, device, chunk=1024, pool=False):
    """es.extract with the final logit softcap and without the Qwen image-pad lookup."""
    layers = text_layers(model); in_dev = "cuda:0" if device == "auto" else device; want = torch.tensor([pos[p] for p in es.POS], device=in_dev); grabbed = {}
    tc = getattr(model.config, "text_config", model.config); cap = getattr(tc, "final_logit_softcapping", None)

    def hook(idx):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            grabbed[idx] = h[0, want.to(h.device)].float().cpu()
        return f

    hs = [layers[L - 1].register_forward_hook(hook(L)) for L in es.LAYERS]
    try:
        enc = {k: v.to(in_dev) for k, v in enc.items()}
        last = model.model(**enc, use_cache=False).last_hidden_state[0]
    finally:
        for h in hs:
            h.remove()
    H = torch.stack([grabbed[L] for L in es.LAYERS], 1); ids = enc["input_ids"][0].to(last.device); W = model.lm_head.weight.to(last.device)
    logit = lambda x: (lambda z: cap * torch.tanh(z / cap) if cap else z)((x @ W.T.to(x.dtype)).float())
    rows = []
    for s in range(n_pre, n_pre + n_reason, chunk):
        e = min(s + chunk, n_pre + n_reason); lp = torch.log_softmax(logit(last[s - 1:e - 1]), -1)
        act = lp.gather(1, ids[s:e, None])[:, 0]; ent = -(lp.exp() * lp).sum(-1); top = lp.topk(max(es.KS), -1).values
        rows.append(torch.stack([act, ent] + [-top[:, :k].mean(-1) for k in es.KS], 1).cpu())
    tok = torch.cat(rows, 0) if rows else torch.zeros(0, 2 + len(es.KS))
    pl = torch.softmax(logit(last[pos["end"]][None])[0], -1); letters = {}
    for ch in es.LETTERS:
        t = proc.tokenizer.convert_tokens_to_ids(ch)
        letters[ch] = float(pl[t]) if isinstance(t, int) and 0 <= t < pl.shape[0] else 0.0
    return H.half().numpy(), tok.half().numpy(), letters, None


es.text_layers, es.build_inputs, es.extract = text_layers, build_inputs, extract


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("jobs"); ap.add_argument("out"); ap.add_argument("shard", type=int); ap.add_argument("n_shards", type=int)
    ap.add_argument("--model", required=True); ap.add_argument("--device", default="auto"); ap.add_argument("--dtype", default="float16"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]; jobs = [j for i, j in enumerate(jobs) if i % a.n_shards == a.shard][: a.limit or None]
    proc, model = load(a.model, a.device, getattr(torch, a.dtype)); root = os.environ.get("VMMU_ROOT", "."); recs = {}; t0, done = time.time(), 0
    es.LAYERS[:] = list(range(1, model.config.text_config.num_hidden_layers + 1))
    for j in jobs:
        tag = j.get("tag") or j["run"].replace("/", "__"); dst = os.path.join(a.out, tag, j["sid"] + ".npz")
        if os.path.exists(dst):
            continue
        if j["run"] not in recs:
            recs[j["run"]] = {json.loads(l)["sample_id"]: json.loads(l) for l in open(f"{root}/results/thesis/runs/{j['run']}/predictions.jsonl")}
        r = recs[j["run"]].get(j["sid"], {})
        try:
            j = dict(j, frame=frame_for(proc, j["answer"])); item = es.data.load_items([j["sid"]])[j["sid"]]
            res = ef.one(model, proc, j, item, r.get("reasoning_content") or "", None, a.device, False, None, [0.0])
        except Exception as e:
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            print(json.dumps({"sid": j["sid"], "tag": tag, "error": f"{'OOM' if isinstance(e, torch.cuda.OutOfMemoryError) else 'ERR'} {e!r}"[:300]}), flush=True); continue
        finite = bool(np.isfinite(res["H"]).all() and np.isfinite(res["tok"]).all() and all(np.isfinite(v) for v in res["letters"].values()))
        meta = dict(sid=j["sid"], run=j["run"], tag=tag, pos=res["pos"], n_pre=res["n_pre"], n_reason=res["n_reason"], n_img_hf=res["n_img"], llama_prompt_tokens=r.get("prompt_tokens"), parsed_answer=r.get("parsed_answer"),
                    correct=bool(r.get("is_correct")), layers=es.LAYERS, ans_tok=res.get("ans_tok"), finite=finite, family=FAM, quant=os.environ.get("VMMU_QUANT", ""), dtype=a.dtype)
        os.makedirs(os.path.dirname(dst), exist_ok=True); tmp = dst + ".part"
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, H=res["H"], tok=res["tok"], letters=json.dumps(res["letters"]), meta=json.dumps(meta))
        os.replace(tmp, dst); done += 1
        if done % 10 == 0 or done <= 3:
            print(json.dumps({"done": done, "of": len(jobs), "elapsed_min": round((time.time() - t0) / 60, 1), "tag": tag, "finite": finite, "ans_tok": res.get("ans_tok")}, ensure_ascii=False), flush=True)
    print(json.dumps({"EXTRACT_DONE": done}), flush=True)


if __name__ == "__main__":
    main()
