import json, base64, urllib.request, sys, math, concurrent.futures as cf
import numpy as np
sys.path.insert(0, "/workspace/vmmu")
from src.thesis import data, viega
from sklearn.metrics import roc_auc_score
RUN = sys.argv[1]; OUT = sys.argv[2]
recs = {json.loads(l)["sample_id"]: json.loads(l) for l in open(f"/workspace/vmmu/results/thesis/runs/{RUN}/predictions.jsonl")}
ids = sorted(recs)
if len(sys.argv) > 3: ids = [l.strip() for l in open(sys.argv[3]) if l.strip() in recs]
items = data.load_items(ids)
def dist(port, img, prompt, pre):
    body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}}, {"type": "text", "text": prompt}]},
                         {"role": "assistant", "content": pre}],
            "max_tokens": 1, "logprobs": True, "top_logprobs": 20, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req, timeout=600).read())
    d = {}
    for t in out["choices"][0]["logprobs"]["content"][0]["top_logprobs"]:
        k = t["token"].strip().upper()
        if k: d[k] = d.get(k, 0.0) + math.exp(t["logprob"])
    return d
def one(a):
    k, sid = a; port = 8080 + k % 2; r = recs[sid]; it = items[sid]; img = base64.b64encode(it.page_image).decode()
    ans = viega._norm(r["parsed_answer"])[:1]
    try:
        dd = dist(port, img, it.prompt, "Đáp án: {")
        da = dist(port, img, it.prompt, "<think>\n" + (r.get("reasoning_content") or "")[-8000:] + "\n</think>\n\nĐáp án: {")
    except Exception as e:
        return sid, None
    ent = -sum(p * math.log(p) for p in dd.values() if p > 0)
    return sid, {"p_direct": dd.get(ans, 0.0), "p_after": da.get(ans, 0.0), "ent_direct": ent, "direct_top": max(dd, key=dd.get),
                 "agree_direct": max(dd, key=dd.get) == ans, "correct": bool(r["is_correct"]), "tok": r["completion_tokens"]}
res = {}
with cf.ThreadPoolExecutor(4) as ex:
    for sid, v in ex.map(one, list(enumerate(ids))):
        if v: res[sid] = v
json.dump(res, open(OUT, "w"))
y = np.array([not v["correct"] for v in res.values()])
print("n", len(res))
for k, sign in (("p_direct", -1), ("p_after", -1), ("ent_direct", 1), ("agree_direct", -1), ("tok", 1)):
    x = np.array([float(v[k]) for v in res.values()])
    print(f"  {k:12s} AUROC(wrong) {roc_auc_score(y, sign * x):.3f}")
