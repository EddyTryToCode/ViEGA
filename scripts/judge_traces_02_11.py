"""Experiment 9 of docs/plan_02_11.md appendix: a model of another family reads only the words of a trace and grades it. No image. Runs on a GPU.
Saves ptrue = P(Yes) / (P(Yes) + P(No)) and the state of the last token at six layers.
  python judge_traces_02_11.py jobs.jsonl out shard n_shards
"""
import json
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "ibm-granite/granite-3.3-8b-instruct"; ASK = "You are a strict exam grader. Below is a student's reasoning on a multiple-choice exam question. The question figure is not shown. Decide whether the student's final answer is correct.\n\n[Reasoning]\n{t}\n\nStudent's final answer: {a}\n\nIs the final answer correct? Reply with one word, Yes or No."


def main(jobs, out, shard, n):
    J = [json.loads(l) for l in open(jobs)]; J = [j for i, j in enumerate(J) if i % n == shard]; root = os.environ["VMMU_ROOT"]; recs = {}; tk = AutoTokenizer.from_pretrained(MODEL); m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    L = m.config.num_hidden_layers; keep = [L // 4, L // 2, 5 * L // 8, 3 * L // 4, 7 * L // 8, L]; yes = [tk.encode(x, add_special_tokens=False)[0] for x in ("Yes", " Yes")]; no = [tk.encode(x, add_special_tokens=False)[0] for x in ("No", " No")]; print(json.dumps(dict(layers=L, keep=keep, yes=yes, no=no)), flush=True); t0, done = time.time(), 0
    for j in J:
        tag = j["run"].replace("/", "__"); dst = f"{out}/{tag}/{j['sid']}.npz"
        if os.path.exists(dst):
            continue
        if j["run"] not in recs:
            recs[j["run"]] = {json.loads(l)["sample_id"]: json.loads(l) for l in open(f"{root}/results/thesis/runs/{j['run']}/predictions.jsonl")}
        r = recs[j["run"]][j["sid"]]; t = r.get("reasoning_content") or ""; t = t if len(t) <= 6800 else t[:800] + "\n...\n" + t[-6000:]
        try:
            ids = tk.apply_chat_template([{"role": "user", "content": ASK.format(t=t, a=(r.get("parsed_answer") or "none").strip())}], add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].to("cuda")
            with torch.no_grad():
                o = m(input_ids=ids, output_hidden_states=True, use_cache=False)
            p = o.logits[0, -1].float().softmax(-1); py, pn = float(p[yes].sum()), float(p[no].sum()); H = torch.stack([o.hidden_states[k][0, -1].float() for k in keep]).half().cpu().numpy()
        except Exception as e:
            torch.cuda.empty_cache(); print(json.dumps(dict(sid=j["sid"], error=repr(e)[:200])), flush=True); continue
        os.makedirs(os.path.dirname(dst), exist_ok=True); tmp = dst + ".part"
        with open(tmp, "wb") as fh:
            np.savez(fh, ptrue=py / (py + pn + 1e-12), mass=py + pn, H=H, n=ids.shape[1])
        os.replace(tmp, dst); done += 1
        if done % 50 == 0 or done <= 3:
            print(json.dumps(dict(done=done, of=len(J), item_per_s=round(done / (time.time() - t0), 2), ptrue=round(py / (py + pn + 1e-12), 3), mass=round(py + pn, 3))), flush=True)
    print(json.dumps(dict(JUDGE_DONE=done)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
