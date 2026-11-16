"""Experiments 10 and 11 of docs/plan_02_11_phuluc.md, section 2, through scripts/modal_llama.py. Token read from ../ext/.viega_llama_token, never printed.
  critic: after the old trace and answer, a strict grader turn, at most 1,024 tokens; does the answer change?
  branch: keep the first 70% of the old trace, go on at temperature 0.6, at most 3,000 tokens; does the answer change?
Items: 300 random MMMU-Pro held-out items and the VMMU Kiểm tra items that have a full second run. Stops by itself when the November Modal total reaches the limit.
  python scripts/review_traces_02_11.py --limit 4     # try
  python scripts/review_traces_02_11.py               # all, resumable
"""
from __future__ import annotations

import argparse
import base64
import json
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.thesis import data, paths  # noqa: E402

URLS = ["https://gjwevgw--viega-llama-serve0.modal.run", "https://gjwevgw--viega-llama-serve1.modal.run"]; OUT = paths.RESULTS_DIR / "viega" / "review_02_11"; LIMIT_USD = 15.0; lock = threading.Lock(); STOP = threading.Event()
CRITIC = "Hãy đóng vai người chấm thi khó tính. Đọc lại đề trong hình và tìm lỗi trong lời giải trên: đọc sai đề, sai kiến thức hoặc tính sai. Nghĩ thật ngắn gọn. Nếu lời giải đúng thì giữ nguyên đáp án, nếu sai thì sửa. Ghi đáp án cuối cùng trong dấu ngoặc nhọn, ví dụ: {Z}."


def jl(p):
    return {json.loads(l)["sample_id"]: json.loads(l) for l in open(p)}


def post(base, token, body):
    """Streaming: a Modal web endpoint answers a silent request after 150 seconds with a redirect, which would drop the POST."""
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}).encode(), headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    for attempt in range(4):
        try:
            content, reasoning, finish, usage = [], [], None, {}
            with urllib.request.urlopen(req, timeout=900) as r:
                for raw in r:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:") or line.endswith("[DONE]"):
                        continue
                    d = json.loads(line[5:]); usage = d.get("usage") or usage
                    for c in d.get("choices") or []:
                        finish = c.get("finish_reason") or finish; dl = c.get("delta") or {}; content.append(dl.get("content") or ""); reasoning.append(dl.get("reasoning_content") or "")
            return {"choices": [{"finish_reason": finish, "message": {"content": "".join(content), "reasoning_content": "".join(reasoning)}}], "usage": usage}
        except Exception as e:
            err = e; print("retry", repr(e)[:160], flush=True); time.sleep(20 * (attempt + 1))
    raise err


def letter(text):
    m = re.findall(r"\{([^{}]{1,8})\}", text or ""); return m[-1].strip().upper() if m else ""


def user(png, text):
    return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}, {"type": "text", "text": text}]}


def cut(t, q=.7):
    n = int(q * len(t)); m = re.compile(r"[.!?\n]\s").search(t, n); return t[: m.end()] if m else t[:n]


def one(a):
    if STOP.is_set():
        return None
    k, mode, sid, run, rec, item, token = a; ans = (rec.get("parsed_answer") or "").strip(); t = rec.get("reasoning_content") or ""
    if mode == "critic":
        msgs = [user(item.page_image, item.prompt), {"role": "assistant", "content": f"Lời giải:\n{t[-8000:]}\n\nĐáp án: {{{ans}}}"}, {"role": "user", "content": CRITIC}]; body = dict(messages=msgs, max_tokens=1024, temperature=0)
    else:
        msgs = [user(item.page_image, item.prompt), {"role": "assistant", "content": "<think>\n" + cut(t)}]; body = dict(messages=msgs, max_tokens=3000, temperature=.6, top_p=.95, seed=3407 + 11)
    t0 = time.time(); r = post(URLS[k % 2], token, body); c = r["choices"][0]; m = c["message"]; text = (m.get("reasoning_content") or "") + "\n" + (m.get("content") or ""); u = r.get("usage") or {}
    row = dict(sample_id=sid, run=run, mode=mode, old=ans.upper(), new=letter(m.get("content")) or letter(text), finish=c.get("finish_reason"), prompt_tokens=u.get("prompt_tokens"), completion_tokens=u.get("completion_tokens"), seconds=round(time.time() - t0, 1), text=text[-1200:])
    with lock:
        with open(OUT / f"{mode}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def spend():
    try:
        d = json.loads(subprocess.run("modal billing report --for 'this month' --json", shell=True, capture_output=True, text=True, timeout=60).stdout); return sum(float(x.get("Cost") or x.get("cost") or 0) for x in d)
    except Exception:
        return -1.


def main():
    ag = argparse.ArgumentParser(); ag.add_argument("--limit", type=int, default=0); a = ag.parse_args(); OUT.mkdir(parents=True, exist_ok=True); token = (paths.BASE_DIR.parent / "ext" / ".viega_llama_token").read_text().strip()
    e11, e4, e3 = jl(paths.RUNS_DIR / "E11/thinking/SC1/predictions.jsonl"), jl(paths.RUNS_DIR / "E4/thinking/C0/predictions.jsonl"), jl(paths.RUNS_DIR / "E3/thinking/C0/predictions.jsonl"); held = [s for s in (l.strip() for l in open(paths.RESULTS_DIR / "viega/logprob_pilot/mmmu_heldout_ids.txt")) if s and s in e11 and s in e4]
    m = sorted(random.Random(2026).sample(sorted(held), 300)); t = sorted(s for s in e3 if s in e11); ids = m + t; recs = {s: (e4 if s in e4 else e3)[s] for s in ids}; items = data.load_items(ids); jobs = []
    for mode in ("critic", "branch"):
        f = OUT / f"{mode}.jsonl"; seen = {json.loads(l)["sample_id"] for l in open(f)} if f.exists() else set(); todo = [s for s in ids if s not in seen and (recs[s].get("reasoning_content") or "").strip() and (recs[s].get("parsed_answer") or "").strip()]; random.Random(2026).shuffle(todo); jobs += [(mode, s) for s in (todo[: a.limit] if a.limit else todo)]
    print(len(jobs), "jobs", flush=True); args = [(i, mode, s, "E4" if s in e4 else "E3", recs[s], items[s], token) for i, (mode, s) in enumerate(jobs)]; done = 0; t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        for row in ex.map(one, args):
            if row is None:
                continue
            done += 1
            if done <= 6 or done % 25 == 0:
                print(done, row["mode"], row["old"], "->", row["new"], row["finish"], row["completion_tokens"], row["seconds"], flush=True)
            if done % 100 == 0:
                s = spend(); print("Modal", round(s, 2), round((time.time() - t0) / 60), "min", flush=True)
                if s >= LIMIT_USD:
                    STOP.set(); print("stopped at the spending limit", flush=True)
    print("done", done, flush=True)


if __name__ == "__main__":
    main()
