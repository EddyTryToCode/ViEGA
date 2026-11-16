"""Multi-model check (docs/plan_da_mo_hinh.md), step 2: read the states of the new traces with the same reader as the 8B test sets
(one forward per trace, self-grade frame, "{" position), fp16 on transformers.
  Qwen3-VL-4B-Thinking: E20/thinking4b/SC1, two shards (one per T4)
  Qwen3-VL-8B-Instruct: E21/instruct/SC1, one shard over both T4s; no thinking tags, so the "trace" is the answer text before the answer line
Sanity gate per model on 30 items: at least 90% of the files must have the "{" token at the answer position, otherwise that model stops.
python scripts/make_kaggle_states_mm_08_11.py m4b|mins -> kaggle_bundle_mms_<tag>/, kaggle_kernel_mms_<tag>/   (nothing is pushed)
"""
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import make_gpu_bundles_01_11 as g  # noqa: E402
import make_modal_ask_02_11 as K  # noqa: E402

ASK = K.ASK[0]
FRAME = {"think": lambda a: f"Đáp án: {{{a}}}<|im_end|>\n<|im_start|>user\n{ASK}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
         "ins": lambda a: f"Đáp án: {{{a}}}<|im_end|>\n<|im_start|>user\n{ASK}<|im_end|>\n<|im_start|>assistant\n"}
RUNS = {"m4b": ("E20/thinking4b/SC1", "Qwen/Qwen3-VL-4B-Thinking", "think"), "mins": ("E21/instruct/SC1", "Qwen/Qwen3-VL-8B-Instruct", "ins")}


def trace(r, kind):
    if kind == "think":
        return (r.get("reasoning_content") or "").strip()
    text = (r.get("reasoning_content") or "").strip() or (r.get("raw_output") or "").strip(); lines = text.splitlines()
    idx = max([i for i, ln in enumerate(lines) if "{" in ln], default=len(lines))  # drop the answer line; the frame writes it back
    return "\n".join(lines[:idx]).strip()


def cell(tag, run, model, kind, n_shards):
    env = 'VIEGA_THINK_CLOSE="\\n" ' if kind == "ins" else ""
    if n_shards == 2:
        cmd = " & ".join(f"{env}CUDA_VISIBLE_DEVICES={k} python scripts/extract_full_02_11.py jobs_{tag}.jsonl /tmp/states_{tag} {k} 2 --model {model} --dtype float16 --device cuda" for k in (0, 1)) + " & wait"
        gate = f"{env}CUDA_VISIBLE_DEVICES=0 python scripts/extract_full_02_11.py gate_{tag}.jsonl /tmp/gate_{tag} 0 1 --model {model} --dtype float16 --device cuda"
    else:
        cmd = f"{env}python scripts/extract_full_02_11.py jobs_{tag}.jsonl /tmp/states_{tag} 0 1 --model {model} --dtype float16 --device auto"
        gate = f"{env}python scripts/extract_full_02_11.py gate_{tag}.jsonl /tmp/gate_{tag} 0 1 --model {model} --dtype float16 --device auto"
    return f"""# ---- {tag}: {run} ({model})
supervise('{gate}', '/tmp/gate_{tag}', 'gate_{tag}', 11.0, 900)
fs = glob.glob('/tmp/gate_{tag}/**/*.npz', recursive=True); toks = [json.loads(str(np.load(f)['meta']))['ans_tok'] for f in fs]
G = dict(n=len(fs), brace=sum(t.strip().endswith('{{') for t in toks), toks=sorted(set(toks))[:6]); G['ok'] = bool(G['n'] >= 27 and G['brace'] >= .9 * G['n']); print('{tag} gate', G, flush=True)
json.dump(G, open('/kaggle/working/gate_{tag}.json', 'w'))
if G['ok']:
    done = supervise('{cmd}', '/tmp/states_{tag}', 'states_{tag}', 11.3, 1800)
    zip_out('/tmp/states_{tag}', 'states_{tag}'); print('{tag} finished', done, len(glob.glob('/tmp/states_{tag}/**/*.npz', recursive=True)), flush=True)"""


def main(tags):
    B = ROOT / f"kaggle_bundle_mms_{'_'.join(tags)}"
    if B.exists():
        shutil.rmtree(B)
    shutil.copytree(ROOT / "src", B / "src", ignore=shutil.ignore_patterns("__pycache__", "notebook_generators")); (B / "configs").mkdir(); shutil.copy(ROOT / "configs/thesis_models.yaml", B / "configs/thesis_models.yaml")
    (B / "scripts").mkdir(); [shutil.copy(ROOT / "scripts" / f, B / "scripts" / f) for f in ("extract_full_02_11.py", "extract_states.py")]
    (B / "data/data").mkdir(parents=True); shutil.copy(ROOT / "kaggle_bundle_mm/data/data/full_vqa-00001-of-00002.parquet", B / "data/data/full_vqa-00001-of-00002.parquet")
    cells = [g.setup(f"jobs_{tags[0]}.jsonl")]
    for tag in tags:
        run, model, kind = RUNS[tag]
        recs = {json.loads(l)["sample_id"]: json.loads(l) for l in open(ROOT / "results/thesis/runs" / run / "predictions.jsonl")}
        d = B / "results/thesis/runs" / run; d.mkdir(parents=True)
        with open(d / "predictions.jsonl", "w") as w:
            for s, r in recs.items():
                w.write(json.dumps(dict({k: r.get(k) for k in ("sample_id", "parsed_answer", "prompt_tokens", "completion_tokens", "is_correct", "subject")}, reasoning_content=trace(r, kind)), ensure_ascii=False) + "\n")
        jobs = [{"run": run, "sid": s, "frame": FRAME[kind]((r.get("parsed_answer") or "?").strip() or "?"), "tag": tag, "ans_pos": True} for s, r in recs.items() if kind == "ins" or trace(r, kind)]
        random.Random(2026).shuffle(jobs); g.b.jobs_file(B / f"jobs_{tag}.jsonl", jobs); g.b.jobs_file(B / f"gate_{tag}.jsonl", [dict(j, tag=f"gate_{tag}") for j in jobs[:30]])
        cells.append(cell(tag, run, model, kind, 2 if tag == "m4b" else 1)); print(tag, len(recs), "traces,", len(jobs), "jobs")
    slug = f"vmmu-mms-{'-'.join(tags)}"; json.dump({"title": slug + "-bundle", "id": f"hongminhquyn/{slug}-bundle", "licenses": [{"name": "other"}]}, open(B / "dataset-metadata.json", "w"))
    g.nb(slug, "# Multi-model states (docs/plan_da_mo_hinh.md)\nOne sanity gate per model, then the full read.", cells, ROOT / f"kaggle_kernel_mms_{'_'.join(tags)}", [f"hongminhquyn/{slug}-bundle"])


if __name__ == "__main__":
    main(sys.argv[1:] or ["m4b", "mins"])
