"""Build the Kaggle notebook + kernel metadata for the second-model run (docs/second_model_plan_FROZEN.md).

Reuses the setup cells of notebooks/Thesis_Kaggle_Runner.ipynb (bundle unpack, merge previous outputs, llama.cpp,
servers, helpers) and adds: 4B generation (E8/thinking4b/C0 on set M4) -> p_after/p_direct (logprob_signal.py)
-> HF fp16 hidden-state extraction on both T4s (extract_states.py) with the corrected smoke gate.
Usage: python scripts/make_kaggle_4b_notebook.py [--session 2]   (session 2 adds the previous output as input)
"""
import argparse
import copy
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--session", type=int, default=1)
ap.add_argument("--hours", type=float, default=11.3)  # session deadline (capped by remaining weekly quota)
ap.add_argument("--gen-stop", type=float, default=None)  # hours; default hours - 2.7
ap.add_argument("--skip-smoke", action="store_true")  # gate applied to all new files instead (it passed in session 3)
ap.add_argument("--extract-hours", type=float, default=2.5)  # hours reserved at the end for extraction
a = ap.parse_args()
ROOT = Path(__file__).resolve().parent.parent
base = json.load(open(ROOT / "notebooks/Thesis_Kaggle_Runner.ipynb"))
SLUG = "vmmu-second-model-4b"


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


CONFIG = """# ===== CONFIG: second model (Qwen3-VL-4B-Thinking), docs/second_model_plan_FROZEN.md =====
PARALLEL = 3               # 4B Q4 (~2.5 GB) leaves room for 3 x 18k f16 KV on a 15 GB T4
KV_TYPE = 'f16'
SNAPSHOT_MIN = 10
CTX_PER_SLOT = 18432
DEADLINE_HOURS = {H}
GEN_STOP_HOURS = {G}       # stop generating here so p_after + extraction of the finished items fit in this session
LP_STOP_HOURS = {L}        # stop p_after here, leaving the rest of the session for hidden-state extraction
SMOKE_LIMIT = 12
SKIP_SMOKE = {S}
LLAMA_TAG = 'b11053'
HF_REPO = 'Qwen/Qwen3-VL-4B-Thinking-GGUF'
MODEL_FILE, MMPROJ_FILE = 'Qwen3VL-4B-Thinking-Q4_K_M.gguf', 'mmproj-Qwen3VL-4B-Thinking-F16.gguf'
HF_MODEL = 'Qwen/Qwen3-VL-4B-Thinking'
PORTS = [8080, 8081]
RUN = 'E8/thinking4b/C0'
GEN = 'run-condition --exp E8 --set M4 --condition C0 --model thinking4b'
"""

MERGE_EXTRA = """# previous-session outputs via dataset hongminhquyn/vmmu-4b-prev (kernel_sources on itself is not mounted by Kaggle)
for f in glob.glob('/kaggle/input/**/predictions.jsonl', recursive=True) + glob.glob('/tmp/inputs/**/predictions.jsonl', recursive=True):
    if RUN in f:
        print('previous 4B answers merged:', merge_jsonl(f, f'results/thesis/runs/{RUN}/predictions.jsonl'), 'from', f)
for f in glob.glob('/kaggle/input/**/patch/*.py', recursive=True) + glob.glob('/tmp/inputs/**/patch/*.py', recursive=True):
    shutil.copy(f, 'scripts/'); print('patched scripts/' + os.path.basename(f))
for f in glob.glob('/kaggle/input/**/lp_4b.json', recursive=True) + glob.glob('/tmp/inputs/**/lp_4b.json', recursive=True):
    shutil.copy(f, '/kaggle/working/lp_4b.json'); print('previous lp_4b.json:', len(json.load(open(f))))
for d in glob.glob('/kaggle/input/**/states_4b', recursive=True) + glob.glob('/tmp/inputs/**/states_4b', recursive=True):
    shutil.copytree(d, '/kaggle/working/states_4b', dirs_exist_ok=True)
print('previous states:', len(glob.glob('/kaggle/working/states_4b/*/*.npz')))
"""

SMOKE = """from datetime import datetime, timezone
os.environ['THESIS_SERVER_TAG'] = f'kaggle-t4x2-{KV_TYPE}-p{PARALLEL}-{LLAMA_TAG}-4b'
since = datetime.now(timezone.utc).isoformat()
dt = cli(f'{GEN} --limit {SMOKE_LIMIT}')
f = f'results/thesis/runs/{RUN}/predictions.jsonl'
recs = [json.loads(l) for l in open(f)] if os.path.exists(f) else []
new = [r for r in recs if r['created_utc'] >= since]
tok = sum(r['completion_tokens'] for r in new)
print(f'{len(new)} new items, {tok} tokens, {dt/60:.1f} min -> {tok/max(dt,1):.0f} tok/s')
for r in new[:4]:
    print(r['sample_id'][:40], '| parsed', r['parsed_answer'], '| GT', r['ground_truth'], '| tokens', r['completion_tokens'], '| model', r['backend_model_id'])
save_outputs(verbose=False)
"""

GENERATE = """# generation (resumes from previous sessions); stop at GEN_STOP_HOURS to leave time for p_after + extraction
gen_budget = GEN_STOP_HOURS * 3600 - (time.time() - T0)
if gen_budget > 600:
    cli(GEN, timeout=gen_budget)
# cli() terminates only the /bin/sh wrapper; kill the python child too, or it keeps generating and competes with p_after (session 1 bug)
subprocess.run('pkill -f "src.thesis.cli run-condition"', shell=True); time.sleep(5)
save_outputs(verbose=False)
n_done = sum(1 for _ in open(f'results/thesis/runs/{RUN}/predictions.jsonl'))
print('4B answers so far:', n_done, '/ 800')
"""

LOGPROB = """# p_after / p_direct of the 4B model (same prefill framing as the 8B signal), resumable
env = dict(os.environ, VMMU_ROOT=os.getcwd())
# stop at LP_STOP_HOURS so extraction still runs in this session (session 1 hit the 12 h limit here); resumable
lp = subprocess.Popen(['python', 'scripts/logprob_signal.py', RUN, '/kaggle/working/lp_4b.json'], env=env,
                      stdout=open('/kaggle/working/logprob.log', 'a'), stderr=subprocess.STDOUT)
while lp.poll() is None and time.time() - T0 < LP_STOP_HOURS * 3600:
    time.sleep(30)
if lp.poll() is None:
    lp.kill(); print('p_after stopped at LP_STOP_HOURS (resumable)')
print(open('/kaggle/working/logprob.log').read()[-800:])
for p in procs: p.terminate()
time.sleep(5)
print(subprocess.run('nvidia-smi --query-gpu=index,memory.used --format=csv', shell=True, capture_output=True, text=True).stdout)
"""

EXTRACT = """# hidden states: HF fp16 on both T4s, corrected smoke gate first (docs/second_model_plan_FROZEN.md)
r = subprocess.run('pip install -q "transformers==5.16.1" accelerate 2>&1 | tail -2', shell=True, capture_output=True, text=True); print(r.stdout)
import random
from src.thesis import viega
recs = {json.loads(l)['sample_id']: json.loads(l) for l in open(f'results/thesis/runs/{RUN}/predictions.jsonl')}
done_st = {l.strip() for f in glob.glob('/kaggle/input/**/patch/states_done.txt', recursive=True) + glob.glob('/tmp/inputs/**/patch/states_done.txt', recursive=True) for l in open(f)}
jobs = [{'run': RUN, 'sid': s, 'frame': 'Đáp án: {'} for s in recs if s not in done_st]  # states already pulled locally are skipped
print('extraction jobs:', len(jobs), '(already done elsewhere:', len(done_st), ')')
open('/tmp/jobs_4b.jsonl', 'w').writelines(json.dumps(j, ensure_ascii=False) + '\\n' for j in jobs)
letter = [j for j in jobs if viega._norm(recs[j['sid']].get('parsed_answer')).strip('{} ') in list('ABCDEFGHIJ')]
smoke = random.Random(0).sample(letter, 20)
open('/tmp/jobs_smoke.jsonl', 'w').writelines(json.dumps(j, ensure_ascii=False) + '\\n' for j in smoke)
env = dict(os.environ, VMMU_ROOT=os.getcwd())
import numpy as np, signal

def gate(fs):  # corrected smoke gate (docs/second_model_plan_FROZEN.md)
    ok_l = ok_n = ok_f = 0
    for f in fs:
        z = np.load(f); m = json.loads(str(z['meta'])); L = json.loads(str(z['letters']))
        ok_l += max(L, key=L.get) == viega._norm(m['parsed_answer']).strip('{} ')
        ok_n += abs(m['n_pre'] - m['llama_prompt_tokens']) <= 0.02 * m['llama_prompt_tokens']
        ok_f += bool(np.isfinite(z['H'].astype(np.float32)).all())
    return ok_l, ok_n, ok_f

def run_watched(job_list, out, tag, stall_s=600):
    # extraction on both T4s; a shard with no new file for stall_s is killed, its current item skipped, and it is restarted
    sid_of = lambda f: os.path.basename(f)[:-4]
    have = lambda: {sid_of(f) for f in glob.glob(f'{out}/*/*.npz')}
    todo = {g: [j for k, j in enumerate(job_list) if k % 2 == g] for g in (0, 1)}
    skipped, procs = [], {}
    def start(g):
        rest = [j for j in todo[g] if j['sid'] not in have() and j['sid'] not in skipped]
        if not rest: return None
        jf = f'/tmp/jobs_{tag}_{g}.jsonl'; open(jf, 'w').writelines(json.dumps(j, ensure_ascii=False) + '\\n' for j in rest)
        p = subprocess.Popen(f'python scripts/extract_states.py {jf} {out} 0 1 --model {HF_MODEL} --dtype float16', shell=True, start_new_session=True,
                             env=dict(env, CUDA_VISIBLE_DEVICES=str(g)), stdout=open(f'/kaggle/working/extract_{tag}_{g}.log', 'a'), stderr=subprocess.STDOUT)
        return [p, rest, time.time(), len(have())]
    for g in (0, 1): procs[g] = start(g)
    while any(v and v[0].poll() is None for v in procs.values()):
        if remaining_s() < 300:
            for v in procs.values():
                if v and v[0].poll() is None: os.killpg(v[0].pid, signal.SIGKILL)
            print('extraction stopped at deadline (resumable)'); break
        time.sleep(30)
        n = len(have())
        for g, v in procs.items():
            if not v or v[0].poll() is not None: continue
            if n > v[3]: v[2], v[3] = time.time(), n  # any progress resets both watchdogs (cheap, conservative)
            elif time.time() - v[2] > stall_s:
                stuck = next((j['sid'] for j in v[1] if j['sid'] not in have()), None)
                os.killpg(v[0].pid, signal.SIGKILL); skipped.append(stuck); print(f'GPU{g} stalled {stall_s}s on {stuck}: skipped, restarting')
                procs[g] = start(g)
    print(f'{tag}: {len(have())} files; skipped after stall: {skipped}')
    return skipped

if SKIP_SMOKE:  # the gate already passed with identical code on Kaggle T4 (session 3, 10/10); applied to all new files below instead
    SMOKE_OK = True
else:
    run_watched(smoke, '/tmp/states_smoke', 'smoke')
    fs = glob.glob('/tmp/states_smoke/*/*.npz'); ok_l, ok_n, ok_f = gate(fs)
    print(f'smoke: n={len(fs)} top1={ok_l} prompt_len={ok_n} finite={ok_f}')
    SMOKE_OK = len(fs) >= 19 and ok_l >= 0.85 * len(fs) and ok_n >= 0.9 * len(fs) and ok_f == len(fs)
print('SMOKE_OK' if SMOKE_OK else 'SMOKE_FAIL - extraction skipped')
if SMOKE_OK:
    run_watched(jobs, '/kaggle/working/states_4b', 'states_4b')
    fs = [f for f in glob.glob('/kaggle/working/states_4b/*/*.npz') if os.path.basename(f)[:-4] not in done_st]
    letter_ids = {j['sid'] for j in letter}
    fl = [f for f in fs if os.path.basename(f)[:-4] in letter_ids]; ok_l, ok_n, ok_f = gate(fl)
    print(f'gate on all new letter-answer files: n={len(fl)} top1={ok_l} prompt_len={ok_n} finite={ok_f}')
    print('states (new):', len(fs), '/', len(jobs))
save_outputs(verbose=False)
"""

CONFIG = (CONFIG.replace("{H}", f"{a.hours:.2f}").replace("{G}", f"{a.gen_stop or max(0.5, a.hours - 2.7):.2f}")
                .replace("{L}", f"{a.hours - a.extract_hours:.2f}").replace("{S}", str(a.skip_smoke)))
cells = [md("# ViEGA — second model (Qwen3-VL-4B-Thinking) on Kaggle T4×2\n\nPre-registered in `docs/second_model_plan_FROZEN.md`. "
            "Generation → p_after → hidden states. Everything resumes across sessions (add this notebook's previous output as input)."),
         code(CONFIG)]
for i in (2, 3, 4):
    cells.append(copy.deepcopy(base["cells"][i]))
cells.append(code(MERGE_EXTRA))
for i in (5, 6, 7, 8, 9, 10, 11):
    cells.append(copy.deepcopy(base["cells"][i]))
cells += [md("## Smoke"), code(SMOKE), md("## Generation"), code(GENERATE), md("## p_after / p_direct"), code(LOGPROB),
          md("## Hidden-state extraction"), code(EXTRACT)]
nb = {"cells": cells, "metadata": base["metadata"], "nbformat": 4, "nbformat_minor": 5}
kd = ROOT / "kaggle_kernel_4b"
kd.mkdir(exist_ok=True)
json.dump(nb, open(kd / f"{SLUG}.ipynb", "w"), ensure_ascii=False, indent=1)
json.dump(nb, open(ROOT / "notebooks/Thesis_Kaggle_4B.ipynb", "w"), ensure_ascii=False, indent=1)
meta = {"id": f"hongminhquyn/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": ["hongminhquyn/vmmu-second-model-bundle"] + (["hongminhquyn/vmmu-4b-prev"] if a.session > 1 else []),
        "kernel_sources": [], "competition_sources": []}
json.dump(meta, open(kd / "kernel-metadata.json", "w"), indent=1)
print("wrote", kd, "session", a.session)
