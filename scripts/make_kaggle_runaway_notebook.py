"""Bundle + Kaggle notebook for the E7 (English instruction) checkpoint extraction (docs/runaway_prereg.md); same code path as
make_kaggle_ckpt_notebook.py with only the run list, names and deadline changed.

Bundle (kaggle_bundle_ckpt/): src/, configs/, the stored traces (predictions with reasoning) of runs E4 (MMMU-Pro 1.730),
E1 (Phát triển), E5 (Cạn ngân sách), E3 (Kiểm tra), E1F (Câu sai, only items not in E5/E3), the page images of those
items, and the job list (shuffled, seed 0). Notebook (kaggle_kernel_ckpt/): HF fp16 over both T4s, self-test gate on 6 jobs,
then the full run with a stall watchdog and a deadline; output is one zip of states plus logs.
Run: python scripts/make_kaggle_ckpt_notebook.py
"""
from __future__ import annotations

import base64
import json
import random
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.thesis import data, paths  # noqa: E402

SLUG = "vmmu-runaway"
B = ROOT / "kaggle_bundle_runaway"
KD = ROOT / "kaggle_kernel_runaway"
RUNS = [("E7/thinking/EN", None)]
KEEP = ("sample_id", "id", "subject", "ground_truth", "parsed_answer", "is_correct", "correct", "prompt_tokens",
        "completion_tokens", "reasoning_content", "condition", "set", "exp")


def jl(p):
    return {json.loads(l)["sample_id"]: json.loads(l) for l in open(p, encoding="utf-8") if l.strip()}


def main() -> None:
    if B.exists():
        shutil.rmtree(B)
    jobs, seen = [], set()
    for run, set_name in RUNS:
        recs = jl(paths.RUNS_DIR / run / "predictions.jsonl")
        ids = list(recs) if set_name is None else [r["sample_id"] for r in data.read_set(set_name)]
        ids = [s for s in ids if s in recs and (recs[s].get("reasoning_content") or "").strip() and s not in seen]
        seen |= set(ids)
        d = B / "results/thesis/runs" / run
        d.mkdir(parents=True)
        with open(d / "predictions.jsonl", "w", encoding="utf-8") as f:
            for s in ids:
                f.write(json.dumps({k: v for k, v in recs[s].items() if k in KEEP}, ensure_ascii=False) + "\n")
        jobs += [{"run": run, "sid": s} for s in ids]
        print(run, len(ids))
    random.Random(0).shuffle(jobs)

    shutil.copytree(ROOT / "src", B / "src", ignore=shutil.ignore_patterns("__pycache__", "notebook_generators"))
    (B / "configs").mkdir()
    shutil.copy(paths.MODELS_CONFIG, B / "configs/thesis_models.yaml")
    dd = B / "data/data"
    dd.mkdir(parents=True)
    vm = [j["sid"] for j in jobs if not j["sid"].startswith(data.MMMU_PRO_PREFIX)]
    mm = [j["sid"] for j in jobs if j["sid"].startswith(data.MMMU_PRO_PREFIX)]
    pq.write_table(pa.concat_tables([pq.read_table(f, filters=[("ID", "in", vm)]) for f in data.parquet_files("full_vqa")]),
                   dd / "full_vqa-00000-of-00001.parquet")
    pq.write_table(pa.concat_tables([pq.read_table(f, filters=[("ID", "in", mm)]) for f in data.parquet_files(data.MMMU_PRO_SPLIT)]),
                   dd / f"{data.MMMU_PRO_SPLIT}-00000-of-00001.parquet")
    with open(B / "jobs_ckpt.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs)
    json.dump({"title": "vmmu-runaway-bundle", "id": "hongminhquyn/vmmu-runaway-bundle", "licenses": [{"name": "other"}]},
              open(B / "dataset-metadata.json", "w"))
    size = sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6
    print(f"bundle {B}: {len(jobs)} jobs (VMMU {len(vm)}, MMMU-Pro {len(mm)}), {size:.0f} MB")

    emb = {n: base64.b64encode((ROOT / "scripts" / n).read_bytes()).decode() for n in ("extract_states.py", "extract_checkpoints.py")}
    cells = []
    code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
    cells.append({"cell_type": "markdown", "metadata": {}, "source": "# Runaway replication: E7 checkpoints (docs/runaway_prereg.md)\n"
                  "HF fp16 trên 2×T4. Cổng tự kiểm 6 câu, rồi chạy hết. Kết quả: `/kaggle/working/states_ckpt.zip`."})
    code(f"EMB = {json.dumps(emb)}\n" + """import os, glob, json, shutil, subprocess, time, signal, zipfile, base64
T0 = time.time(); DEADLINE_H = 6.0; STALL_S = 900
cands = glob.glob('/kaggle/input/**/jobs_ckpt.jsonl', recursive=True)
assert cands, 'bundle not found'
BUNDLE = os.path.dirname(cands[0]); WORK = '/tmp/vmmu'
shutil.copytree(BUNDLE, WORK, dirs_exist_ok=True); os.chdir(WORK)
os.makedirs('scripts', exist_ok=True)
for n, b in EMB.items():
    open(f'scripts/{n}', 'wb').write(base64.b64decode(b))
os.environ['HF_HOME'] = '/tmp/hf'
print(subprocess.run('nvidia-smi --query-gpu=index,name,memory.total --format=csv; df -h /tmp | tail -1', shell=True, capture_output=True, text=True).stdout)
print(subprocess.run('pip install -q "transformers==5.16.1" accelerate 2>&1 | tail -2', shell=True, capture_output=True, text=True).stdout)""")
    code("""env = dict(os.environ, VMMU_ROOT=WORK)
CMD = 'python scripts/extract_checkpoints.py {jf} {out} --model Qwen/Qwen3-VL-8B-Thinking --dtype float16 --device auto'
r = subprocess.run(CMD.format(jf='jobs_ckpt.jsonl', out='/tmp/selftest') + ' --selftest 6', shell=True, env=env, capture_output=True, text=True, timeout=3600)
log = r.stdout + r.stderr; open('/kaggle/working/selftest.log', 'w').write(log)
print(log[-3000:])
GATE_OK = '"SELFTEST": "OK"' in log
json.dump({'ok': GATE_OK, 'minutes': (time.time() - T0) / 60}, open('/kaggle/working/gate.json', 'w'))
print('GATE_OK' if GATE_OK else 'GATE_FAIL')""")
    code("""def run_watched(jobs_file, out, tag):
    jobs = [json.loads(l) for l in open(jobs_file)]
    have = lambda: {os.path.basename(f)[:-4] for f in glob.glob(f'{out}/*/*.npz')}
    skipped = []
    while True:
        rest = [j for j in jobs if j['sid'] not in have() and j['sid'] not in skipped]
        if not rest or time.time() - T0 > DEADLINE_H * 3600: break
        jf = f'/tmp/{tag}_rest.jsonl'; open(jf, 'w').writelines(json.dumps(j, ensure_ascii=False) + '\\n' for j in rest)
        p = subprocess.Popen(CMD.format(jf=jf, out=out), shell=True, start_new_session=True, env=env,
                             stdout=open(f'/kaggle/working/extract_{tag}.log', 'a'), stderr=subprocess.STDOUT)
        last_n, last_t = len(have()), time.time()
        while p.poll() is None:
            time.sleep(30); n = len(have())
            if n > last_n: last_n, last_t = n, time.time()
            if time.time() - T0 > DEADLINE_H * 3600 or (time.time() - last_t > STALL_S and n > 0):
                stuck = next((j['sid'] for j in rest if j['sid'] not in have()), None)
                os.killpg(p.pid, signal.SIGKILL); skipped.append(stuck); print('stall/deadline, skipped', stuck, flush=True); break
            if n % 100 == 0 and n: print(f'{tag}: {n}/{len(jobs)} | {(time.time()-T0)/60:.0f} min', flush=True)
        if p.poll() is not None and p.returncode not in (0, None) and len(have()) == last_n: break
    print(f'{tag}: {len(have())}/{len(jobs)} files, skipped {skipped}')
    print(open(f'/kaggle/working/extract_{tag}.log').read()[-1500:])

if GATE_OK:
    run_watched('jobs_ckpt.jsonl', '/tmp/states_ckpt', 'main')
with zipfile.ZipFile('/kaggle/working/states_ckpt.zip', 'w', zipfile.ZIP_DEFLATED) as zf:
    for f in glob.glob('/tmp/states_ckpt/*/*.npz'):
        zf.write(f, os.path.relpath(f, '/tmp'))
print('zip written', os.path.getsize('/kaggle/working/states_ckpt.zip') / 1e6, 'MB; total', (time.time() - T0) / 60, 'min')""")
    KD.mkdir(exist_ok=True)
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(KD / f"{SLUG}.ipynb", "w"), ensure_ascii=False, indent=1)
    json.dump({"id": f"hongminhquyn/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
               "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
               "dataset_sources": ["hongminhquyn/vmmu-runaway-bundle"], "kernel_sources": [], "competition_sources": []},
              open(KD / "kernel-metadata.json", "w"), indent=1)
    print("wrote", KD)


if __name__ == "__main__":
    main()
