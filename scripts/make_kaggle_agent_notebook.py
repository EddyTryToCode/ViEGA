"""Kaggle notebook for docs/agent_live_prereg.md: the ViEGA agent run LIVE on Kaggle T4 x2 (scripts/run_agent_live.py).
Queue (fixed before the run): all 196 VMMU Kiểm tra items of the final test, then 204 MMMU-Pro items drawn from its 930
(seed 2027), each block shuffled (seed 2027). New sampled traces (seed 3410; E11 used 3408).
Inputs: vmmu-fresh-bundle (src/, configs/, parquets of these items) + vmmu-agent-bundle (agent, queue, Gemini answers, code).
Output: /kaggle/working/agent_live.zip (episodes.jsonl, qwen_records.jsonl, percepts.jsonl, states/, logs).
python scripts/make_kaggle_agent_notebook.py            # build bundle + kernel
python scripts/make_kaggle_agent_notebook.py --local D  # write queue/gemini/percepts (from states_q4) to D for a mock run
"""
from __future__ import annotations

import argparse
import base64
import json
import random
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
RUNS = ROOT / "results/thesis/runs"
SLUG = "vmmu-agent-live"
B = ROOT / "kaggle_bundle_agent"
KD = ROOT / "kaggle_kernel_agent"
N_MMMU, SEED, LIVE_SEED, DEADLINE_H = 204, 2027, 3410, 3.6
EMBED = {"src/thesis/agent.py": "src/thesis/agent.py", "src/thesis/agent_live.py": "src/thesis/agent_live.py",
         "scripts/agent_sensor.py": "scripts/agent_sensor.py", "scripts/run_agent_live.py": "scripts/run_agent_live.py",
         "scripts/extract_states.py": "scripts/extract_states.py", "scripts/extract_checkpoints.py": "scripts/extract_checkpoints.py"}


def jl(path):
    return {json.loads(l)["sample_id"]: json.loads(l) for l in open(path, encoding="utf-8") if l.strip()}


def queue_and_cache():
    e11 = jl(RUNS / "E11/thinking/SC1/predictions.jsonl")
    old = set(jl(RUNS / "E9/thinking/SC1/predictions.jsonl")) | set(jl(RUNS / "E10/thinking/SC1/predictions.jsonl"))
    vn = sorted(s for s in e11 if not s.startswith("MMMUPro_"))
    mm = sorted(s for s in e11 if s.startswith("MMMUPro_") and s not in old)
    assert len(vn) == 196 and len(mm) == 930, (len(vn), len(mm))
    rng = random.Random(SEED)
    rng.shuffle(vn); mm = rng.sample(mm, N_MMMU)
    ids = vn + mm
    e4, e3 = jl(RUNS / "E4/thinking/C0/predictions.jsonl"), jl(RUNS / "E3/thinking/C0/predictions.jsonl")
    ptok = {s: int((e4.get(s) or e3.get(s))["prompt_tokens"]) for s in ids}   # same llama image budget as the 4-bit test
    gm = jl(RUNS / "E4/gemini_flash/C0/predictions.jsonl"); gv = jl(ROOT / "results/frontier/gemini-3.8-flash/predictions.jsonl")
    cache = {}
    for s in ids:
        r = gm[s] if s.startswith("MMMUPro_") else gv[s]
        cache[s] = {"answer": r.get("parsed_answer"), "latency_s": (r.get("latency_ms") or 0) / 1000}
    return ids, ptok, cache


def write_inputs(d: Path, ids, ptok, cache):
    d.mkdir(parents=True, exist_ok=True)
    (d / "queue.tsv").write_text("".join(f"{s}\t{ptok[s]}\n" for s in ids), encoding="utf-8")
    json.dump(cache, open(d / "gemini_cache.json", "w", encoding="utf-8"), ensure_ascii=False)


def local(d: Path) -> None:
    """Inputs for a mock run: percepts computed from the stored 4-bit states (states_q4) with the exported probes."""
    ids, ptok, cache = queue_and_cache()
    write_inputs(d, ids, ptok, cache)
    agent_dir = ROOT / "results/thesis/viega/agent"
    pr = {}
    for n in ("loop", "wrong"):
        z = np.load(agent_dir / f"probe_{n}.npz"); pr[n] = (int(z["layer_idx"]), z["w"], float(z["b"]))
    from src.thesis.agent import SensorCalibration
    sc = json.load(open(agent_dir / "agent.json"))["sensor_calibration_nf4"]
    cal = {n: SensorCalibration(sc[n]["mu_src"], sc[n]["sd_src"], sc[n]["mu_ref"], sc[n]["sd_ref"]) for n in ("loop", "wrong")}
    out = d / "out"; out.mkdir(exist_ok=True)
    with open(out / "percepts.jsonl", "w") as f:
        for s in ids:
            tag = "E4__thinking__C0" if s.startswith("MMMUPro_") else "E3__thinking__C0"
            z = np.load(ROOT / "results/thesis/viega/probe/states_q4" / tag / f"{s}.npz")
            H = z["H"][0].astype(np.float32)
            sc = {n: float(1 / (1 + np.exp(-(H[li].astype(np.float64) @ w + b)))) for n, (li, w, b) in pr.items()}
            f.write(json.dumps({"sid": s, "r_loop": cal["loop"](sc["loop"]), "r_wrong": cal["wrong"](sc["wrong"]),
                                "r_loop_raw": sc["loop"], "r_wrong_raw": sc["wrong"], "ms": 0.0}) + "\n")
    print("local inputs in", d, len(ids))


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--local"); a = ap.parse_args()
    if a.local:
        return local(Path(a.local))
    if B.exists():
        shutil.rmtree(B)
    ids, ptok, cache = queue_and_cache()
    write_inputs(B, ids, ptok, cache)
    for f in (ROOT / "results/thesis/viega/agent").iterdir():   # flat: the Kaggle CLI skips sub-folders
        shutil.copy(f, B / f.name)
    json.dump({"title": "vmmu-agent-bundle", "id": "hongminhquyn/vmmu-agent-bundle", "licenses": [{"name": "other"}]},
              open(B / "dataset-metadata.json", "w"))
    print("bundle", B, len(ids), "items", round(sum(p.stat().st_size for p in B.rglob("*") if p.is_file()) / 1e6, 2), "MB")

    base = json.load(open(ROOT / "notebooks/Thesis_Kaggle_Runner.ipynb"))
    emb = {dst: base64.b64encode((ROOT / src).read_bytes()).decode() for dst, src in EMBED.items()}
    cells = []
    code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
    cells.append({"cell_type": "markdown", "metadata": {}, "source": "# ViEGA agent — live run (docs/agent_live_prereg.md)\n"
                  "GPU 1: perception (NF4) then a second llama-server; GPU 0: llama-server. Output: `/kaggle/working/agent_live.zip`."})
    code(f"LLAMA_TAG = 'b11053'\nHF_REPO = 'Qwen/Qwen3-VL-8B-Thinking-GGUF'\n"
         f"MODEL_FILE, MMPROJ_FILE = 'Qwen3VL-8B-Thinking-Q4_K_M.gguf', 'mmproj-Qwen3VL-8B-Thinking-F16.gguf'\nDEADLINE_H = {DEADLINE_H}\n"
         f"EMB = {json.dumps(emb)}\n" + """import os, glob, json, shutil, subprocess, time, pathlib, urllib.request, base64, zipfile, threading
T0 = time.time()
src = glob.glob('/kaggle/input/**/src/thesis/cli.py', recursive=True); qf = glob.glob('/kaggle/input/**/queue.tsv', recursive=True)
assert src and qf, (src, qf)
WORK = '/tmp/vmmu'
shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(src[0]))), WORK, dirs_exist_ok=True)
AG = os.path.dirname(qf[0]); os.chdir(WORK)
for dst, b in EMB.items():
    os.makedirs(os.path.dirname(dst), exist_ok=True); open(dst, 'wb').write(base64.b64decode(b))
os.environ['HF_HOME'] = '/tmp/hf'
print(subprocess.run('nvidia-smi --query-gpu=index,name,memory.total --format=csv', shell=True, capture_output=True, text=True).stdout)
print(subprocess.run('pip install -q "transformers==5.16.1" accelerate bitsandbytes pyyaml httpx 2>&1 | tail -2', shell=True, capture_output=True, text=True).stdout)
HF_DL = subprocess.Popen('python -c "from huggingface_hub import snapshot_download; snapshot_download(\\'Qwen/Qwen3-VL-8B-Thinking\\')"', shell=True,
                         env=dict(os.environ), stdout=open('/kaggle/working/hf_download.log', 'w'), stderr=subprocess.STDOUT)""")
    code("".join(base["cells"][6]["source"]))   # llama.cpp: prebuilt release, else build from source
    code("".join(base["cells"][7]["source"]))   # GGUF download
    code("""HF_DL.wait(); print('HF snapshot', HF_DL.returncode, round((time.time() - T0) / 60, 1), 'min')
OUT = '/tmp/agent_out'
SENSOR = f'python scripts/agent_sensor.py {AG}/queue.tsv {OUT} {AG} --model Qwen/Qwen3-VL-8B-Thinking'
def snap():
    while True:
        time.sleep(600)
        try: pack()
        except Exception as e: print('snapshot error', e)
def pack():
    with zipfile.ZipFile('/kaggle/working/agent_live.zip.tmp', 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in glob.glob(OUT + '/**', recursive=True):
            if os.path.isfile(f): zf.write(f, os.path.relpath(f, '/tmp'))
    os.replace('/kaggle/working/agent_live.zip.tmp', '/kaggle/working/agent_live.zip')
threading.Thread(target=snap, daemon=True).start()
left_h = DEADLINE_H - (time.time() - T0) / 3600
cmd = (f'python scripts/run_agent_live.py --queue {AG}/queue.tsv --agent-dir {AG} --gemini {AG}/gemini_cache.json --out {OUT} '
       f'--server-bin {server} --libpath "{LIBPATH}" --model {model_path} --mmproj {mmproj_path} --deadline-h {left_h:.3f} '
       f'--seed """ + str(LIVE_SEED) + """ --sensor-cmd "{SENSOR}"')
print(cmd)
env = dict(os.environ, VMMU_ROOT=WORK, PYTHONPATH=WORK)
p = subprocess.Popen(cmd, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end='', flush=True)
p.wait(); pack()
for f in ('sensor.log', 'server_8080.log', 'server_8081.log'):
    fp = os.path.join(OUT, f)
    if os.path.exists(fp): print('=====', f); print(open(fp).read()[-1500:])
print('total', round((time.time() - T0) / 60, 1), 'min')""")
    KD.mkdir(exist_ok=True)
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(KD / f"{SLUG}.ipynb", "w"), ensure_ascii=False, indent=1)
    json.dump({"id": f"hongminhquyn/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
               "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
               "dataset_sources": ["hongminhquyn/vmmu-fresh-bundle", "hongminhquyn/vmmu-agent-bundle"], "kernel_sources": [], "competition_sources": []},
              open(KD / "kernel-metadata.json", "w"), indent=1)
    print("wrote", KD)


if __name__ == "__main__":
    main()
