"""Answer-probability signals for ViEGA (run ON the GPU box against llama-server; no generation, 1-token prefill reads).

  p_after : P(model's own final answer letter | image, question, its own reasoning)          (Kadavath et al. 2022)
  p_direct: P(model's final answer letter | image, question, no reasoning)
  p_true  : P("Yes" | image, question, proposed answer, "Is the proposed answer correct?")   (P(True), Kadavath et al. 2022;
            self-evaluation, Ren et al. 2023)
  verbal  : stated 0-100 confidence in the final answer, greedy, no thinking                  (Tian et al., EMNLP 2023)
  dist_direct / dist_blank: answer-letter distribution without reasoning, real page vs blank page of the same size
            (image-information score, simplified VAUQ, Park et al. 2026)
Usage: python3 logprob_signal.py <runs subdir> <out.json> [ids file] [--with-ptrue] [--with-verbal] [--with-blank] [--en]
  --en: English instruction (L1 runs) and "Answer: {" framing
"""
import os
import base64
import concurrent.futures as cf
import io
import json
import math
import re
import sys
import urllib.request

from PIL import Image

ROOT = os.environ.get("VMMU_ROOT", "/workspace/vmmu")
sys.path.insert(0, ROOT)
from src.thesis import data, prompts, viega  # noqa: E402

RUN, OUT = sys.argv[1], sys.argv[2]
IDS = next((a for a in sys.argv[3:] if not a.startswith("--")), None)
WITH_PTRUE = "--with-ptrue" in sys.argv
WITH_VERBAL = "--with-verbal" in sys.argv
WITH_BLANK = "--with-blank" in sys.argv
EN = "--en" in sys.argv
FRAME = "Answer: {" if EN else "Đáp án: {"
VERBAL_Q = ("How confident are you that your final answer above is correct? "
            "Reply with a single integer from 0 to 100 and nothing else.")
recs = {json.loads(l)["sample_id"]: json.loads(l) for l in open(f"{ROOT}/results/thesis/runs/{RUN}/predictions.jsonl")}
ids = sorted(recs) if IDS is None else [l.strip() for l in open(IDS) if l.strip() in recs]
items = data.load_items(ids)
PTRUE_Q = "Is the proposed answer above correct? Answer with Yes or No only."
# The Thinking model ignores enable_thinking=false and starts reasoning; an empty think block as assistant prefill
# makes it answer directly (fixed 08/10; the earlier T-pilot P(True) lacked it: 166/200 values were 0).
NO_THINK = {"role": "assistant", "content": "<think>\n\n</think>\n\n"}


def post(port, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())


def gen(port, messages, n=8):
    out = post(port, {"messages": messages, "max_tokens": n, "temperature": 0,
                      "chat_template_kwargs": {"enable_thinking": False}})
    return out["choices"][0]["message"].get("content") or ""


def blank_like(png):
    w, h = Image.open(io.BytesIO(png)).size
    buf = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(buf, format="PNG")
    return buf.getvalue()


def user_msg(png, text):
    return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
                                        {"type": "text", "text": text}]}


def top(port, messages):
    body = {"messages": messages, "max_tokens": 1, "logprobs": True, "top_logprobs": 20, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req, timeout=600).read())
    d = {}
    for t in out["choices"][0]["logprobs"]["content"][0]["top_logprobs"]:
        k = t["token"].strip()
        if k:
            d[k] = d.get(k, 0.0) + math.exp(t["logprob"])
    return d


def letter_dist(d):
    o = {}
    for k, p in d.items():
        o[k.upper()] = o.get(k.upper(), 0.0) + p
    return o


def one(a):
    k, sid = a
    port = 8080 + k % 2
    r, it = recs[sid], items[sid]
    text = prompts.EN_PROMPTS[it.prompt] if EN else it.prompt
    user = user_msg(it.page_image, text)
    ans = viega._norm(r["parsed_answer"])[:1]
    try:
        da = letter_dist(top(port, [user, {"role": "assistant", "content": "<think>\n" + (r.get("reasoning_content") or "")[-8000:]
                                           + "\n</think>\n\n" + FRAME}]))
        dd = letter_dist(top(port, [user, {"role": "assistant", "content": FRAME}]))
        res = {"p_after": da.get(ans, 0.0), "p_direct": dd.get(ans, 0.0), "correct": bool(r["is_correct"]),
               "tok": r["completion_tokens"], "dist_after": da, "dist_direct": dd}
        if WITH_BLANK:
            res["dist_blank"] = letter_dist(top(port, [user_msg(blank_like(it.page_image), text),
                                                       {"role": "assistant", "content": FRAME}]))
        if WITH_VERBAL:
            v = gen(port, [user, {"role": "assistant", "content": r.get("raw_output") or ""}, {"role": "user", "content": VERBAL_Q}, NO_THINK])
            m = re.search(r"\d{1,3}", v.split("</think>")[-1])
            res["verbal_raw"], res["verbal"] = v, (min(100, int(m.group())) / 100 if m else None)
        if WITH_PTRUE:
            dt = top(port, [user, {"role": "assistant", "content": "{" + (r.get("parsed_answer") or "") + "}"},
                            {"role": "user", "content": PTRUE_Q}, NO_THINK])
            yes = sum(p for t, p in dt.items() if t.lower().startswith("yes"))
            no = sum(p for t, p in dt.items() if t.lower().startswith("no"))
            res["p_true"] = yes / (yes + no) if yes + no > 0 else 0.5
        return sid, res
    except Exception:
        return sid, None


import os  # noqa: E402
res = json.load(open(OUT)) if os.path.exists(OUT) else {}  # resume
todo = [s for s in ids if s not in res]
with cf.ThreadPoolExecutor(4) as ex:
    for n, (sid, v) in enumerate(ex.map(one, list(enumerate(todo))), 1):
        if v:
            res[sid] = v
        if n % 100 == 0:
            json.dump(res, open(OUT + ".tmp", "w")); os.replace(OUT + ".tmp", OUT); print("progress", len(res), "/", len(ids), flush=True)
json.dump(res, open(OUT + ".tmp", "w")); os.replace(OUT + ".tmp", OUT)
print("done", len(res), "/", len(ids))
