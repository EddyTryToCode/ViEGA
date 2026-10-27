import json, base64, sys, asyncio, numpy as np, httpx
URL = "http://localhost:8099/v1/chat/completions"
cases = json.load(open(sys.argv[1])); ref = np.load(sys.argv[2]); D = 2048

def payload(c, stream=True, max_tokens=4):
    content = []
    if c.get("image"):
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(c["image"], "rb").read()).decode()}})
    content.append({"type": "text", "text": c["text"]})
    p = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0.6, "seed": 1}
    if stream: p.update({"stream": True, "stream_options": {"include_usage": True}})
    return p

async def run(http, c, stream=True):
    if not stream:
        r = (await http.post(URL, json=payload(c, False))).json()
        return np.array(r["viega_hidden"], np.float32), r["usage"]["prompt_tokens"], 0
    h, usage, first_idx, k = None, None, None, 0
    async with http.stream("POST", URL, json=payload(c)) as resp:
        async for line in resp.aiter_lines():
            if not line.startswith("data:") or line[5:].strip() == "[DONE]": continue
            ev = json.loads(line[5:]); k += 1
            if "viega_hidden" in ev and h is None: h, first_idx = np.array(ev["viega_hidden"], np.float32), k
            if ev.get("usage"): usage = ev["usage"]
    return h, usage["prompt_tokens"], first_idx

def cmp(a, b):
    out = []
    for i, L in enumerate((12, 24)):
        x, y = a[i*D:(i+1)*D], b[i*D:(i+1)*D]
        out.append(f"L{L}: cos {np.dot(x,y)/np.linalg.norm(x)/np.linalg.norm(y):.6f} relerr {np.linalg.norm(x-y)/np.linalg.norm(y):.2e}")
    return "; ".join(out)

async def main():
    async with httpx.AsyncClient(timeout=1800) as http:
        solo = {}
        for n, c in cases.items():
            h, pt, fi = await run(http, c); solo[n] = h
            print(f"[solo] {n}: prompt_tokens {pt}, hidden in chunk #{fi}, vs HF -> {cmp(h, ref[n])}")
        (a, _, _), (b, _, _) = await asyncio.gather(run(http, cases["text1"]), run(http, cases["text2"]))
        print("[concurrent text1+text2] vs solo:", cmp(a, solo["text1"]), "|", cmp(b, solo["text2"]))
        (a, _, _), (b, _, _) = await asyncio.gather(run(http, cases["img1"]), run(http, cases["text2"]))
        print("[concurrent img1+text2] vs solo:", cmp(a, solo["img1"]), "|", cmp(b, solo["text2"]))
        a, pt, _ = await run(http, cases["text1"]); print(f"[repeat text1, cached prefix] vs solo: {cmp(a, solo['text1'])}")
        a, pt, _ = await run(http, cases["text1"], stream=False); print(f"[non-stream text1] vs solo: {cmp(a, solo['text1'])}")
asyncio.run(main())
