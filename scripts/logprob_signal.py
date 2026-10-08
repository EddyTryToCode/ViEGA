"""Answer-probability signals for ViEGA (run ON the GPU box against llama-server; no generation, 1-token prefill reads).

  p_after : P(model's own final answer letter | image, question, its own reasoning)          (Kadavath et al. 2022)
  p_direct: P(model's final answer letter | image, question, no reasoning)
  p_true  : P("Yes" | image, question, proposed answer, "Is the proposed answer correct?")   (P(True), Kadavath et al. 2022;
            self-evaluation, Ren et al. 2023)
Usage: python3 logprob_signal.py <runs subdir> <out.json> [ids file] [--with-ptrue]
"""
import base64
import concurrent.futures as cf
import json
import math
import sys
import urllib.request

sys.path.insert(0, "/workspace/vmmu")
from src.thesis import data, viega  # noqa: E402

RUN, OUT = sys.argv[1], sys.argv[2]
IDS = next((a for a in sys.argv[3:] if not a.startswith("--")), None)
WITH_PTRUE = "--with-ptrue" in sys.argv
recs = {json.loads(l)["sample_id"]: json.loads(l) for l in open(f"/workspace/vmmu/results/thesis/runs/{RUN}/predictions.jsonl")}
ids = sorted(recs) if IDS is None else [l.strip() for l in open(IDS) if l.strip() in recs]
items = data.load_items(ids)
PTRUE_Q = "Is the proposed answer above correct? Answer with Yes or No only."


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
    img = base64.b64encode(it.page_image).decode()
    user = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}},
                                        {"type": "text", "text": it.prompt}]}
    ans = viega._norm(r["parsed_answer"])[:1]
    try:
        da = letter_dist(top(port, [user, {"role": "assistant", "content": "<think>\n" + (r.get("reasoning_content") or "")[-8000:]
                                           + "\n</think>\n\nĐáp án: {"}]))
        dd = letter_dist(top(port, [user, {"role": "assistant", "content": "Đáp án: {"}]))
        res = {"p_after": da.get(ans, 0.0), "p_direct": dd.get(ans, 0.0), "correct": bool(r["is_correct"]),
               "tok": r["completion_tokens"]}
        if WITH_PTRUE:
            dt = top(port, [user, {"role": "assistant", "content": "{" + (r.get("parsed_answer") or "") + "}"},
                            {"role": "user", "content": PTRUE_Q}])
            yes = sum(p for t, p in dt.items() if t.lower().startswith("yes"))
            no = sum(p for t, p in dt.items() if t.lower().startswith("no"))
            res["p_true"] = yes / (yes + no) if yes + no > 0 else 0.5
        return sid, res
    except Exception:
        return sid, None


res = {}
with cf.ThreadPoolExecutor(4) as ex:
    for sid, v in ex.map(one, list(enumerate(ids))):
        if v:
            res[sid] = v
json.dump(res, open(OUT, "w"))
print("done", len(res), "/", len(ids))
