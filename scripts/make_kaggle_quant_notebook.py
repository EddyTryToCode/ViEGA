"""Kaggle notebook for docs/quant_prereg.md: pre-thinking (checkpoint 0) states of the fresh-test items from Qwen3-VL-8B-Thinking
loaded in 4-bit NF4 (VMMU_QUANT=nf4; vision tower + lm_head fp16), one process per T4.
Inputs: vmmu-fresh-bundle (src/, configs/, parquets of exactly these items) + vmmu-quant-bundle (jobs + stored E4/E3 records).
Output: /kaggle/working/states_q4.zip (states_q4/<run-tag>/<sid>.npz) + logs.
Run: python scripts/make_kaggle_quant_notebook.py
"""
from __future__ import annotations

import base64
import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results/thesis/runs"
SLUG = "vmmu-quant"
B = ROOT / "kaggle_bundle_quant"
KD = ROOT / "kaggle_kernel_quant"
KEEP = ("sample_id", "id", "subject", "ground_truth", "parsed_answer", "is_correct", "correct", "prompt_tokens",
        "completion_tokens", "reasoning_content", "condition", "set", "exp")


def jl(run):
    return {json.loads(l)["sample_id"]: json.loads(l) for l in open(RUNS / run / "predictions.jsonl", encoding="utf-8") if l.strip()}


def main() -> None:
    if B.exists():
        shutil.rmtree(B)
    e11 = jl("E11/thinking/SC1"); old = set(jl("E9/thinking/SC1")) | set(jl("E10/thinking/SC1"))
    mm = [s for s in e11 if s.startswith("MMMUPro_") and s not in old]
    vn = [s for s in e11 if not s.startswith("MMMUPro_")]
    jobs = []
    for run, ids in (("E4/thinking/C0", mm), ("E3/thinking/C0", vn)):
        recs = jl(run); d = B / "results/thesis/runs" / run; d.mkdir(parents=True)
        with open(d / "predictions.jsonl", "w", encoding="utf-8") as f:
            for s in ids:
                f.write(json.dumps({k: v for k, v in recs[s].items() if k in KEEP}, ensure_ascii=False) + "\n")
        jobs += [{"run": run, "sid": s} for s in ids]
        print(run, len(ids))
    random.Random(0).shuffle(jobs)
    with open(B / "jobs_q4.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs)
    json.dump({"title": "vmmu-quant-bundle", "id": "hongminhquyn/vmmu-quant-bundle", "licenses": [{"name": "other"}]},
              open(B / "dataset-metadata.json", "w"))
    print("bundle", B, len(jobs), "jobs", sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6, "MB")

    emb = {n: base64.b64encode((ROOT / "scripts" / n).read_bytes()).decode() for n in ("extract_states.py", "extract_checkpoints.py")}
    cells = []
    code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
    cells.append({"cell_type": "markdown", "metadata": {}, "source": "# Probe on 4-bit states (docs/quant_prereg.md)\n"
                  "NF4 (bitsandbytes), mốc 0, mỗi T4 một tiến trình. Kết quả: `/kaggle/working/states_q4.zip`."})
    code(f"EMB = {json.dumps(emb)}\n" + """import os, glob, json, shutil, subprocess, time, signal, zipfile, base64
T0 = time.time(); DEADLINE_H = 1.9
src = glob.glob('/kaggle/input/**/src/thesis/cli.py', recursive=True); jb = glob.glob('/kaggle/input/**/jobs_q4.jsonl', recursive=True)
assert src and jb, (src, jb)
WORK = '/tmp/vmmu'
shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(src[0]))), WORK, dirs_exist_ok=True)
shutil.copytree(os.path.dirname(jb[0]), WORK, dirs_exist_ok=True); os.chdir(WORK)
os.makedirs('scripts', exist_ok=True)
for n, b in EMB.items():
    open(f'scripts/{n}', 'wb').write(base64.b64decode(b))
os.environ['HF_HOME'] = '/tmp/hf'
print(subprocess.run('nvidia-smi --query-gpu=index,name,memory.total --format=csv; ls data/data', shell=True, capture_output=True, text=True).stdout)
print(subprocess.run('pip install -q "transformers==5.16.1" accelerate bitsandbytes 2>&1 | tail -2', shell=True, capture_output=True, text=True).stdout)
subprocess.run('python -c "from huggingface_hub import snapshot_download; snapshot_download(\\'Qwen/Qwen3-VL-8B-Thinking\\')"', shell=True, env=dict(os.environ))""")
    code("""CMD = 'python scripts/extract_checkpoints.py {jf} /tmp/states_q4 --model Qwen/Qwen3-VL-8B-Thinking --dtype float16 --device auto --ckpts 0'
env0 = dict(os.environ, VMMU_ROOT=WORK, VMMU_QUANT='nf4', CUDA_VISIBLE_DEVICES='0')
r = subprocess.run(CMD.format(jf='jobs_q4.jsonl') + ' --selftest 3', shell=True, env=env0, capture_output=True, text=True, timeout=3600)
log = r.stdout + r.stderr; open('/kaggle/working/selftest.log', 'w').write(log); print(log[-2500:])
GATE_OK = '"SELFTEST": "OK"' in log
json.dump({'ok': GATE_OK, 'minutes': (time.time() - T0) / 60}, open('/kaggle/working/gate.json', 'w')); print('GATE_OK' if GATE_OK else 'GATE_FAIL')""")
    code("""jobs = [json.loads(l) for l in open('jobs_q4.jsonl')]
have = lambda: {os.path.basename(f)[:-4] for f in glob.glob('/tmp/states_q4/*/*.npz')}
for attempt in range(3):
    if not GATE_OK: break
    rest = [j for j in jobs if j['sid'] not in have()]
    if not rest or time.time() - T0 > DEADLINE_H * 3600: break
    procs = []
    for g in (0, 1):
        jf = f'/tmp/q4_{g}.jsonl'; open(jf, 'w').writelines(json.dumps(j, ensure_ascii=False) + '\\n' for j in rest[g::2])
        procs.append(subprocess.Popen(CMD.format(jf=jf), shell=True, start_new_session=True, env=dict(env0, CUDA_VISIBLE_DEVICES=str(g)),
                                      stdout=open(f'/kaggle/working/extract_{g}.log', 'a'), stderr=subprocess.STDOUT))
    while any(p.poll() is None for p in procs):
        time.sleep(60); print(f'{len(have())}/{len(jobs)} | {(time.time()-T0)/60:.0f} min', flush=True)
        if time.time() - T0 > DEADLINE_H * 3600:
            for p in procs:
                if p.poll() is None: os.killpg(p.pid, signal.SIGKILL)
            print('deadline'); break
print(len(have()), 'of', len(jobs))
for g in (0, 1):
    if os.path.exists(f'/kaggle/working/extract_{g}.log'): print(open(f'/kaggle/working/extract_{g}.log').read()[-1200:])
with zipfile.ZipFile('/kaggle/working/states_q4.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in glob.glob('/tmp/states_q4/*/*.npz'):
        zf.write(f, os.path.relpath(f, '/tmp'))
print('zip', os.path.getsize('/kaggle/working/states_q4.zip') / 1e6, 'MB; total', (time.time() - T0) / 60, 'min')""")
    KD.mkdir(exist_ok=True)
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(KD / f"{SLUG}.ipynb", "w"), ensure_ascii=False, indent=1)
    json.dump({"id": f"hongminhquyn/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
               "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
               "dataset_sources": ["hongminhquyn/vmmu-fresh-bundle", "hongminhquyn/vmmu-quant-bundle"], "kernel_sources": [], "competition_sources": []},
              open(KD / "kernel-metadata.json", "w"), indent=1)
    print("wrote", KD)


if __name__ == "__main__":
    main()
