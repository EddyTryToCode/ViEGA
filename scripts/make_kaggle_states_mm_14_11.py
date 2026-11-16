"""Other-family check (docs/plan_khac_ho_14_11.md), step 2: read the states of the new traces.
  glm   E23/glm46v/SC1   zai-org/GLM-4.6V-Flash, fp16 over both T4 (extract_any_14_11.py, VIEGA_FAMILY=glm);
        if the gate sees non-finite values, the same gate is rerun with 4-bit NF4 weights and fp32 compute, which then reads everything
  gem   E24/gemma4/SC1   google/gemma-4-12B-it, NF4 weights + fp32 compute (extract_any_14_11.py, VIEGA_FAMILY=gemma); trace = answer text before the answer line
  m4r   E20/thinking4b/SC1, only the items without states from 08/11; same reader as 08/11 (extract_full_02_11.py, Qwen frame), two shards
Gate per model on 30 items: at least 90% of the files have "{" at the answer position and all values finite, otherwise that model stops.
python scripts/make_kaggle_states_mm_14_11.py glm | gem m4r -> kaggle_bundle_mms14_<tags>/, kaggle_kernel_mms14_<tags>/   (nothing is pushed)
"""
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import make_gpu_bundles_01_11 as g  # noqa: E402
import make_kaggle_states_mm_08_11 as old  # noqa: E402
import score_mm_14_11 as score14  # noqa: E402

RUNS = {"glm": ("E23/glm46v/SC1", "zai-org/GLM-4.6V-Flash", "glm"), "gem": ("E24/gemma4/SC1", "google/gemma-4-12B-it", "gemma"), "m4r": ("E20/thinking4b/SC1", "Qwen/Qwen3-VL-4B-Thinking", "qwen"),
        "mis": ("E25/ministral/SC1", "mistralai/Ministral-3-8B-Instruct-2512-BF16", "plain")}
HAVE_4B = ROOT / "results/thesis/viega/probe/states_mm/states_m4b"


def trace(r, fam):
    return old.trace(r, "think" if fam in ("glm", "qwen") else "ins")  # gemma / plain: answer text before the answer line


def cell(tag, run, model, fam):
    if fam == "qwen":  # unchanged 08/11 reader
        x = lambda jobs, out, k, n: f"CUDA_VISIBLE_DEVICES={k} python scripts/extract_full_02_11.py {jobs} {out} {k} {n} --model {model} --dtype float16 --device cuda"
        gate = x(f"gate_{tag}.jsonl", f"/tmp/gate_{tag}", 0, 1); full = " & ".join(x(f"jobs_{tag}.jsonl", f"/tmp/states_{tag}", k, 2) for k in (0, 1)) + " & wait"
        return f"""# ---- {tag}: {run} ({model})
supervise('{gate}', '/tmp/gate_{tag}', 'gate_{tag}', 11.0, 900); G = gate_check('{tag}')
if G['ok']:
    done = supervise('{full}', '/tmp/states_{tag}', 'states_{tag}', 11.3, 1800); zip_out('/tmp/states_{tag}', 'states_{tag}'); print('{tag} finished', done, flush=True)"""
    q = "VMMU_QUANT=nf4 " if fam == "gemma" else ""; dt = "float32" if fam == "gemma" else "float16"
    x = lambda jobs, out, qq, d: f"VIEGA_FAMILY={fam} {qq}python scripts/extract_any_14_11.py {jobs} {out} 0 1 --model {model} --dtype {d} --device auto"
    return f"""# ---- {tag}: {run} ({model})
MODE = ('{q}', '{dt}')
supervise({x(f'gate_{tag}.jsonl', f'/tmp/gate_{tag}', '{MODE[0]}', '{MODE[1]}')!r}.format(MODE=MODE), '/tmp/gate_{tag}', 'gate_{tag}', 11.0, 1800); G = gate_check('{tag}')
if G['n'] >= 27 and G['brace_ok'] and not G['finite_ok'] and MODE[0] == '':
    print('{tag}: non-finite in fp16, retry with NF4 weights + fp32 compute', flush=True); shutil.rmtree('/tmp/gate_{tag}', ignore_errors=True); MODE = ('VMMU_QUANT=nf4 ', 'float32')
    supervise({x(f'gate_{tag}.jsonl', f'/tmp/gate_{tag}', '{MODE[0]}', '{MODE[1]}')!r}.format(MODE=MODE), '/tmp/gate_{tag}', 'gate_{tag}', 11.0, 1800); G = gate_check('{tag}')
json.dump(dict(G, mode=MODE), open('/kaggle/working/gate_{tag}.json', 'w'))
if G['ok']:
    done = supervise({x(f'jobs_{tag}.jsonl', f'/tmp/states_{tag}', '{MODE[0]}', '{MODE[1]}')!r}.format(MODE=MODE), '/tmp/states_{tag}', 'states_{tag}', 11.3, 2400)
    zip_out('/tmp/states_{tag}', 'states_{tag}'); print('{tag} finished', done, len(glob.glob('/tmp/states_{tag}/**/*.npz', recursive=True)), flush=True)"""


GATE = """
subprocess.run('pip install -q bitsandbytes 2>&1 | tail -1', shell=True)
def gate_check(tag):
    fs = glob.glob(f'/tmp/gate_{tag}/**/*.npz', recursive=True); ms = [json.loads(str(np.load(f)['meta'])) for f in fs]
    brace = sum((m.get('ans_tok') or '').strip().endswith('{') for m in ms); fin = sum(m.get('finite', True) for m in ms)
    G = dict(n=len(fs), brace=brace, finite=fin, toks=sorted({m.get('ans_tok') for m in ms})[:6]); G['brace_ok'] = brace >= .9 * max(len(fs), 1); G['finite_ok'] = fin == len(fs)
    G['ok'] = bool(G['n'] >= 27 and G['brace_ok'] and G['finite_ok']); print(tag, 'gate', G, flush=True); json.dump(G, open(f'/kaggle/working/gate_{tag}.json', 'w')); return G
print(open(LOG).read()[-3000:] if os.path.exists(LOG) else '')
"""


def main(tags):
    B = ROOT / f"kaggle_bundle_mms14_{'_'.join(tags)}"
    if B.exists():
        shutil.rmtree(B)
    shutil.copytree(ROOT / "src", B / "src", ignore=shutil.ignore_patterns("__pycache__", "notebook_generators")); (B / "configs").mkdir(); shutil.copy(ROOT / "configs/thesis_models.yaml", B / "configs/thesis_models.yaml")
    (B / "scripts").mkdir(); [shutil.copy(ROOT / "scripts" / f, B / "scripts" / f) for f in ("extract_full_02_11.py", "extract_states.py", "extract_any_14_11.py")]
    (B / "data/data").mkdir(parents=True); shutil.copy(ROOT / "kaggle_bundle_mm/data/data/full_vqa-00001-of-00002.parquet", B / "data/data/full_vqa-00001-of-00002.parquet")
    cells = [g.setup(f"jobs_{tags[0]}.jsonl") + GATE]
    for tag in tags:
        run, model, fam = RUNS[tag]
        recs = {json.loads(l)["sample_id"]: json.loads(l) for l in open(ROOT / "results/thesis/runs" / run / "predictions.jsonl")}
        have = {p.stem for p in HAVE_4B.rglob("*.npz")} if tag == "m4r" else set()
        d = B / "results/thesis/runs" / run; d.mkdir(parents=True)
        with open(d / "predictions.jsonl", "w") as w:
            for s, r in recs.items():
                w.write(json.dumps(dict({k: score14.lenient(r).get(k) for k in ("sample_id", "parsed_answer", "prompt_tokens", "completion_tokens", "is_correct", "subject")}, reasoning_content=trace(r, fam)), ensure_ascii=False) + "\n")  # parsed_answer in the state meta shows which rule the frame used
        ans = lambda r: (score14.lenient(r).get("parsed_answer") or "?").strip() or "?"
        if fam == "qwen":
            jobs = [{"run": run, "sid": s, "frame": old.FRAME["think"](ans(r)), "tag": tag, "ans_pos": True} for s, r in recs.items() if s not in have and trace(r, fam)]
        else:
            jobs = [{"run": run, "sid": s, "answer": ans(r), "tag": tag, "ans_pos": True} for s, r in recs.items() if fam in ("gemma", "plain") or trace(r, fam)]
        random.Random(2026).shuffle(jobs); g.b.jobs_file(B / f"jobs_{tag}.jsonl", jobs); g.b.jobs_file(B / f"gate_{tag}.jsonl", [dict(j, tag=f"gate_{tag}") for j in jobs[:30]])
        cells.append(cell(tag, run, model, fam)); print(tag, len(recs), "traces,", len(jobs), "jobs", f"(skipped {len(have & set(recs))} with states)" if have else "")
    slug = f"vmmu-mms14-{'-'.join(tags)}"; json.dump({"title": slug + "-bundle", "id": f"hongminhquyn/{slug}-bundle", "licenses": [{"name": "other"}]}, open(B / "dataset-metadata.json", "w"))
    g.nb(slug, "# Other-family states (docs/plan_khac_ho_14_11.md)\nOne gate per model, then the full read.", cells, ROOT / f"kaggle_kernel_mms14_{'_'.join(tags)}", [f"hongminhquyn/{slug}-bundle"])


if __name__ == "__main__":
    main(sys.argv[1:] or ["glm"])
