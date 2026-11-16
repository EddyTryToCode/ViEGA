"""State extraction for docs/plan_02_11.md. Wraps extract_states.py and changes three things: all 36 text layers instead of 8, every token at one layer through a fixed random projection (--rp), and evidence variants given per job.
  H    [5 positions x 36 layers x 4096] fp16, same positions as extract_states.py (1 x 36 x 4096 with pre_only)
  rp   out_rp/<tag>/<sid>.npz: rp [T x 512] int8, kind [T] uint8 (0 prompt text, 1 image, 2 reasoning, 3 suffix), at layer 24
Jobs: {"run", "sid", "frame"} as in extract_states.py, plus optional
  "tag"       output folder instead of the run tag
  "pre_only"  read the prompt only
  "mask"      "figure" whites the box on the page, "only_figure" whites all but the box; needs "bbox" (0-1000 xyxy)
  "image"     image file inside the bundle instead of the page; "white": true replaces it by a white image of the same size; "image": null means text only
  "prompt"    prompt text instead of the item prompt
  "budget"    token budget for the image size, as llama_prompt_tokens in extract_states.py
  python scripts/extract_full_02_11.py jobs.jsonl out 0 1 --dtype float16 --device auto [--rp] [--model NAME]
Every text layer of the loaded model is kept, so smaller models work too.
"""
import argparse
import io
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_states as es  # noqa: E402

es.LAYERS = list(range(1, 37))
RP_LAYER, RP_DIM, RP_SEED = 24, 512, 3407
PAD = "<|image_pad|>"


def projection(d):
    return torch.from_numpy(np.linalg.qr(np.random.default_rng(RP_SEED).normal(size=(d, RP_DIM)))[0].astype(np.float32))


def masked(page, bbox, mode):
    img = Image.open(io.BytesIO(page)).convert("RGB"); w, h = img.size; x0, y0, x1, y1 = bbox
    x0, x1 = sorted((x0, x1)); y0, y1 = sorted((y0, y1)); box = (int(x0 / 1000 * w), int(y0 / 1000 * h), int(np.ceil(x1 / 1000 * w)), int(np.ceil(y1 / 1000 * h)))
    if mode == "figure":
        img.paste((255, 255, 255), box)
    else:
        white = Image.new("RGB", img.size, "white"); white.paste(img.crop(box), box); img = white
    b = io.BytesIO(); img.save(b, format="PNG"); return b.getvalue()


def inputs_text_only(proc, prompt, reasoning, frame, pre_only):
    msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    prefix = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); suffix = "" if pre_only else os.environ.get("VIEGA_THINK_CLOSE", "\n</think>\n\n") + frame  # instruct models: VIEGA_THINK_CLOSE="\n"
    enc_pre, enc = proc(text=[prefix], return_tensors="pt"), proc(text=[prefix + reasoning + suffix], return_tensors="pt")
    n_pre, n_all, n_suf = enc_pre["input_ids"].shape[1], enc["input_ids"].shape[1], len(proc.tokenizer(suffix)["input_ids"]); n_reason = max(0, n_all - n_suf - n_pre)
    pos = {"pre": n_pre - 1, "end": n_all - 1}
    for q, name in ((0.25, "r25"), (0.5, "r50"), (0.75, "r75")):
        pos[name] = n_pre - 1 + int(round(q * n_reason))
    return enc, pos, n_pre, n_reason, 0


def resolve(j, item, root):
    """Item for es.build_inputs, or None when the variant has no image."""
    prompt = j.get("prompt", item.prompt if item else None)
    if j.get("image", "page") is None:
        return SimpleNamespace(prompt=prompt, page_image=None)
    page = open(os.path.join(root, j["image"]), "rb").read() if j.get("image", "page") != "page" else item.page_image
    if j.get("mask"):
        page = masked(page, j["bbox"], j["mask"])
    return SimpleNamespace(prompt=prompt, page_image=page)


def one(model, proc, j, it, reasoning, prompt_tokens, device, want_rp, R, sigma):
    pre_only = j.get("pre_only", False)
    if it.page_image is None:
        enc, pos, n_pre, n_reason, n_img = inputs_text_only(proc, it.prompt, reasoning, j["frame"], pre_only)
    else:
        enc, pos, n_pre, n_reason, n_img = es.build_inputs(proc, it, reasoning, j["frame"], prompt_tokens, pre_only, bool(j.get("white")))
    if j.get("ans_pos"):  # one forward serves two readers: r75 is moved to the "{" before the answer letter, end stays on the last token of the asked turn
        tail = j["frame"].split("{", 1)[1]; pos["r75"] = pos["end"] - len(proc.tokenizer(tail, add_special_tokens=False)["input_ids"])
    grabbed = {}
    hook = None
    if want_rp:
        def f(_m, _i, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            if h.dim() == 2:
                h = h[None]
            grabbed["rp"] = (h[0].float() @ R.to(h.device)).cpu()
        hook = es.text_layers(model)[RP_LAYER - 1].register_forward_hook(f)
    try:
        H, tok, letters, _ = es.extract(model, proc, enc, pos, n_pre, n_reason, device, pool=False)
    finally:
        if hook:
            hook.remove()
    if pre_only:
        H, tok, letters = H[:1], tok[:0], {}
    out = dict(H=H, tok=tok, letters=letters, pos=pos, n_pre=n_pre, n_reason=n_reason, n_img=n_img, ans_tok=proc.tokenizer.decode(enc["input_ids"][0][pos["r75"]:pos["r75"] + 1]) if j.get("ans_pos") else None)
    if want_rp:
        x = grabbed["rp"]; sigma[0] = sigma[0] or float(x.std()); ids = enc["input_ids"][0]
        kind = np.full(x.shape[0], 3, np.uint8); kind[:n_pre] = 0; kind[(ids == proc.tokenizer.convert_tokens_to_ids(PAD)).cpu().numpy()] = 1; kind[n_pre:n_pre + n_reason] = 2
        out["rp"] = (x / (4 * sigma[0]) * 127).clamp(-127, 127).round().to(torch.int8).numpy(); out["kind"] = kind
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("jobs"); ap.add_argument("out"); ap.add_argument("shard", type=int); ap.add_argument("n_shards", type=int)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Thinking"); ap.add_argument("--device", default="cuda"); ap.add_argument("--dtype", default="float16"); ap.add_argument("--rp", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]; jobs = [j for i, j in enumerate(jobs) if i % a.n_shards == a.shard]
    jobs = jobs[: a.limit] if a.limit else jobs
    proc, model = es.load(a.model, a.device, getattr(torch, a.dtype)); root = os.environ.get("VMMU_ROOT", "."); recs = {}; t0, done, ntok = time.time(), 0, 0
    es.LAYERS[:] = list(range(1, model.config.text_config.num_hidden_layers + 1)); d = model.config.text_config.hidden_size; R = projection(d) if a.rp else None; rp_root = a.out.rstrip("/") + "_rp"; os.makedirs(rp_root, exist_ok=True); sf = os.path.join(rp_root, "rp_sigma.json"); sigma = [json.load(open(sf))["sigma"] if os.path.exists(sf) else 0.0]
    for j in jobs:
        tag = j.get("tag") or j["run"].replace("/", "__"); dst = os.path.join(a.out, tag, j["sid"] + ".npz")
        if os.path.exists(dst):
            continue
        rec_file = f"{root}/results/thesis/runs/{j['run']}/predictions.jsonl"
        if j["run"] not in recs:
            recs[j["run"]] = {json.loads(l)["sample_id"]: json.loads(l) for l in open(rec_file)} if os.path.exists(rec_file) else {}
        r = recs[j["run"]].get(j["sid"], {})
        try:
            item = es.data.load_items([j["sid"]])[j["sid"]] if j.get("image", "page") == "page" or "prompt" not in j else None
            it = resolve(j, item, root); reasoning = "" if j.get("pre_only") else (r.get("reasoning_content") or "")
            res = one(model, proc, j, it, reasoning, j.get("budget", r.get("prompt_tokens") if "image" not in j else None), a.device, a.rp, R, sigma)
        except Exception as e:
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            print(json.dumps({"sid": j["sid"], "tag": tag, "error": f"{'OOM' if isinstance(e, torch.cuda.OutOfMemoryError) else 'ERR'} {e!r}"[:300]}), flush=True); continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        meta = dict(sid=j["sid"], run=j["run"], tag=tag, pos=res["pos"], n_pre=res["n_pre"], n_reason=res["n_reason"], n_img_hf=res["n_img"], llama_prompt_tokens=r.get("prompt_tokens"), parsed_answer=r.get("parsed_answer"), correct=bool(r.get("is_correct")), layers=es.LAYERS, mask=j.get("mask"), white=bool(j.get("white")), ans_tok=res.get("ans_tok"))
        tmp = dst + ".part"
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, H=res["H"], tok=res["tok"], letters=json.dumps(res["letters"]), meta=json.dumps(meta))
        os.replace(tmp, dst)
        if a.rp:
            rd = os.path.join(rp_root, tag); os.makedirs(rd, exist_ok=True); tmp = os.path.join(rd, j["sid"] + ".part")
            with open(tmp, "wb") as fh:
                np.savez(fh, rp=res["rp"], kind=res["kind"])
            os.replace(tmp, os.path.join(rd, j["sid"] + ".npz"))
            if not os.path.exists(sf):
                json.dump({"sigma": sigma[0], "layer": RP_LAYER, "dim": RP_DIM, "seed": RP_SEED}, open(sf, "w"))
        done += 1; ntok += int(res["n_pre"] + res["n_reason"])
        if done % 10 == 0 or done <= 3:
            dt = time.time() - t0; print(json.dumps({"done": done, "of": len(jobs), "tok_per_s": round(ntok / dt), "elapsed_min": round(dt / 60, 1), "tag": tag}), flush=True)
    print(json.dumps({"EXTRACT_DONE": done}), flush=True)


if __name__ == "__main__":
    main()
