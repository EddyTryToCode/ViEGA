"""Generate notebooks/Thesis_Kaggle_Runner.ipynb (run: python scripts/make_kaggle_notebook.py).

Design for Kaggle (2x T4, 16 GB each, sessions <= 12 h, /kaggle/working kept only for committed runs):
- finds the bundle anywhere under /kaggle/input; merges results of previous runs found in other inputs
- one llama-server per GPU (same GGUF Q4_K_M + sampling as the 66.25% baseline)
- job queue with a global deadline; every job is resume-safe (append-only JSONL), so a killed job loses nothing
- results copied to /kaggle/working/thesis_runs (+ zip) so they survive as the notebook's Output
"""
import sys
from pathlib import Path

import nbformat as nbf

# optional: python scripts/make_kaggle_notebook.py <QUEUE_NAME> <out.ipynb>
QUEUE = sys.argv[1] if len(sys.argv) > 1 else "P5"

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# ViEGA — Kaggle runner (2× T4, $0)

Chạy các thí nghiệm E1/E2 bằng **llama.cpp + Qwen3-VL-8B-Thinking Q4_K_M**, cùng backend và tham số với baseline 66,25%.

**Cách dùng:**
1. Settings → Accelerator **GPU T4 x2**, Internet **On**, Persistence **Files only**.
2. Add Input → dataset bundle (`vmmu-thesis-bundle`). Từ phiên thứ 2: thêm Output của phiên trước làm Input.
3. Chạy thử từng cell (Interactive) đến cell **Smoke**. OK thì **Save Version → Save & Run All (Commit)** để chạy nền tới 12 giờ.
4. Kết quả được tự lưu mỗi 10 phút vào `/kaggle/working/thesis_runs.zip` — kể cả khi đang chạy, tải về được từ panel Output.

Kết quả nằm ở tab Output: `thesis_runs/` và `thesis_runs.zip`. Mọi job đều chạy tiếp được từ chỗ dừng."""),
    code("""# ===== CONFIG (chỉ sửa ở đây) =====
QUEUE_NAME = '""" + QUEUE + """'          # 'P5' = can thiệp ViEGA (I5 tự-mô tả, I2, I7) trên H; 'P1' = E1 trên H; 'P2'; 'P3' = H auto; 'P4' = F; 'I7'
# QUAN TRỌNG: mọi điều kiện của CÙNG một thí nghiệm phải chạy CÙNG cấu hình server (so sánh ghép cặp).
# P1 đã chạy một phần với f16 x 2 slot -> giữ nguyên cho toàn bộ E1/E2. Chỉ đổi cấu hình khi bắt đầu thí nghiệm mới.
PARALLEL = 2               # số slot mỗi GPU (f16: 2 là tối đa an toàn trên T4 15 GB)
KV_TYPE = 'f16'            # 'q8_0' cho phép 4 slot nhưng là cấu hình khác -> không trộn với dữ liệu f16
SNAPSHOT_MIN = 10          # cứ mỗi N phút tự lưu thesis_runs/ + thesis_runs.zip (tải về được bất cứ lúc nào)
CTX_PER_SLOT = 18432       # prompt (~2,5k) + output tối đa 16.384
DEADLINE_HOURS = 11.3      # dừng nhận job mới trước giới hạn 12 giờ của Kaggle
SMOKE_LIMIT = 16           # số câu chạy thử (≥ 2 vòng đầy slot để đo tốc độ đúng hơn)
LLAMA_TAG = 'b11053'
HF_REPO = 'Qwen/Qwen3-VL-8B-Thinking-GGUF'
MODEL_FILE, MMPROJ_FILE = 'Qwen3VL-8B-Thinking-Q4_K_M.gguf', 'mmproj-Qwen3VL-8B-Thinking-F16.gguf'
PORTS = [8080, 8081]"""),
    code("""import os, glob, json, shutil, subprocess, time, pathlib, urllib.request
T0 = time.time()
# Datasets uploaded via CLI may arrive as .zip/.tar files instead of folders -> unpack them to /tmp/inputs
import zipfile, tarfile
for a in glob.glob('/kaggle/input/**/*.zip', recursive=True) + glob.glob('/kaggle/input/**/*.tar', recursive=True):
    dst = os.path.join('/tmp/inputs', os.path.relpath(a, '/kaggle/input'))
    if not os.path.exists(dst):
        (zipfile.ZipFile(a) if a.endswith('.zip') else tarfile.open(a)).extractall(dst)
cands = [p for p in glob.glob('/kaggle/input/**/src/thesis/cli.py', recursive=True) + glob.glob('/tmp/inputs/**/src/thesis/cli.py', recursive=True)]
assert cands, 'Không tìm thấy bundle: hãy Add Input dataset chứa thư mục src/thesis'
BUNDLE = str(pathlib.Path(cands[0]).parents[2])
WORK = '/tmp/vmmu'   # NOT under /kaggle/working: everything there is uploaded as Output (slow)
shutil.copytree(BUNDLE, WORK, dirs_exist_ok=True)
os.chdir(WORK)
print('bundle:', BUNDLE)
!nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
!pip -q install pyyaml httpx tqdm 2>/dev/null | tail -1"""),
    md("## Gộp kết quả các phiên trước (nếu đã add Output cũ làm Input)"),
    code("""def merge_jsonl(src, dst):
    seen = set()
    if os.path.exists(dst):
        seen = {json.loads(l).get('sample_id') for l in open(dst, encoding='utf-8') if l.strip()}
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    n = 0
    with open(dst, 'a', encoding='utf-8') as out:
        for l in open(src, encoding='utf-8'):
            if not l.strip(): continue
            sid = json.loads(l).get('sample_id')
            if sid not in seen:
                out.write(l if l.endswith('\\n') else l + '\\n'); seen.add(sid); n += 1
    return n

added = 0
for prev in glob.glob('/kaggle/input/**/thesis_runs', recursive=True) + glob.glob('/tmp/inputs/**/thesis_runs', recursive=True):
    for f in glob.glob(prev + '/**/*.jsonl', recursive=True):
        if f.endswith('errors.jsonl'): continue
        rel = os.path.relpath(f, prev)
        added += merge_jsonl(f, os.path.join('results/thesis/runs', rel))
    for f in glob.glob(prev + '/**/run_config.yaml', recursive=True):
        dst = os.path.join('results/thesis/runs', os.path.relpath(f, prev))
        os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(f, dst) if not os.path.exists(dst) else None
print('records merged from previous runs:', added)"""),
    md("## llama.cpp: chẩn đoán → bản dựng sẵn (cần GLIBC ≥ 2.38 + gói cudart) → nếu không được thì build từ source (~25–40 phút)"),
    code(r"""LL = pathlib.Path('/tmp/llama'); LL.mkdir(exist_ok=True)
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True); return (r.stdout + r.stderr).strip()
print('glibc  :', sh('ldd --version | head -1'))
print('driver :', sh('nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1'))
print('nvcc   :', sh('which nvcc; nvcc --version | tail -1'))
print('libcuda:', sh('ldconfig -p | grep libcuda.so | head -3'))

def works(binary, libpath):
    env = dict(os.environ, LD_LIBRARY_PATH=libpath + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
    r = subprocess.run([binary, '--list-devices'], capture_output=True, text=True, timeout=180, env=env)
    out = r.stdout + r.stderr; print(out[-1500:])
    return 'CUDA0' in out

server, LIBPATH = None, ''
# --- A: prebuilt release + cudart runtime libs (needs GLIBC >= 2.38) ---
try:
    base = f'https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}'
    for asset in (f'llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz', f'cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz'):
        subprocess.run(f'cd {LL} && wget -q {base}/{asset} -O a.tgz && tar xzf a.tgz && rm a.tgz', shell=True, check=True)
    cand = str(next(LL.rglob('llama-server')))
    libs = sorted({str(p.parent) for pat in ('llama-server', 'libcudart.so.12', 'libcublas.so.12') for p in LL.rglob(pat)})
    if works(cand, ':'.join(libs)):
        server, LIBPATH = cand, ':'.join(libs)
    else:
        print('prebuilt: không thấy GPU (xem lỗi ở trên, thường là GLIBC_2.38)')
except Exception as e:
    print('prebuilt error:', e)

# --- B: build from source for sm_75, pointing CMake at the real libcuda ---
if server is None:
    libcuda = sh("ldconfig -p | grep -oE '/[^ ]*libcuda\.so\.1$' | head -1") or sh("find / -name 'libcuda.so.1' 2>/dev/null | head -1")
    nvcc = sh('which nvcc') or '/usr/local/cuda/bin/nvcc'
    print('build: libcuda =', libcuda, '| nvcc =', nvcc)
    cmd = (f"cd /tmp && rm -rf llama.cpp && git clone -q --depth 1 --branch {LLAMA_TAG} https://github.com/ggml-org/llama.cpp && cd llama.cpp && "
           f"cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release "
           f"-DCMAKE_CUDA_COMPILER={nvcc} -DCUDA_cuda_driver_LIBRARY={libcuda} -DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64/stubs "
           f"> /kaggle/working/cmake.log 2>&1 && cmake --build build -j 4 --target llama-server >> /kaggle/working/cmake.log 2>&1")
    if subprocess.run(cmd, shell=True).returncode:
        print(sh('tail -60 /kaggle/working/cmake.log'))
        raise RuntimeError('build failed — gửi 60 dòng log ở trên cho Claude')
    server, LIBPATH = '/tmp/llama.cpp/build/bin/llama-server', '/tmp/llama.cpp/build/bin'
    assert works(server, LIBPATH), 'build xong nhưng không thấy GPU'

os.environ['LD_LIBRARY_PATH'] = LIBPATH + ':' + os.environ.get('LD_LIBRARY_PATH', '')
print('llama-server:', server)"""),
    code("""from huggingface_hub import hf_hub_download
model_path = hf_hub_download(HF_REPO, MODEL_FILE, local_dir='/tmp/models')
mmproj_path = hf_hub_download(HF_REPO, MMPROJ_FILE, local_dir='/tmp/models')
print(model_path, mmproj_path)"""),
    md("## Khởi động 2 server (mỗi GPU một server)"),
    code("""procs = []
def start_servers(parallel=PARALLEL, ctx_per_slot=CTX_PER_SLOT, kv=KV_TYPE, n_predict=16384):
    for p in procs: p.terminate()
    procs.clear(); time.sleep(3)
    for gpu, port in enumerate(PORTS):
        cmd = [server, '-m', model_path, '--mmproj', mmproj_path, '-ngl', '99', '-fa', 'on',
               '--ctx-size', str(parallel * ctx_per_slot), '--parallel', str(parallel),
               '-ctk', kv, '-ctv', kv, '--host', '127.0.0.1', '--port', str(port),
               '-n', str(n_predict), '--seed', '3407', '--temp', '0']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        procs.append(subprocess.Popen(cmd, env=env, stdout=open(f'/kaggle/working/server_{port}.log', 'w'), stderr=subprocess.STDOUT))
    for port in PORTS:
        for _ in range(400):
            try:
                if urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2).status == 200: break
            except Exception: time.sleep(2)
        else:
            raise RuntimeError(open(f'/kaggle/working/server_{port}.log').read()[-3000:])
        print('server', port, 'ready')
    os.environ['LLAMA_THINKING_URL'] = ','.join(f'http://127.0.0.1:{p}' for p in PORTS)
    os.environ['THESIS_SERVER_TAG'] = f'kaggle-t4x2-{kv}-p{parallel}-{LLAMA_TAG}' + ('' if n_predict == 16384 else f'-n{n_predict}')
    # client concurrency per server must equal --parallel
    import yaml
    cfg = yaml.safe_load(open('configs/thesis_models.yaml'))
    cfg['backends']['llama_thinking']['max_concurrency'] = parallel
    yaml.safe_dump(cfg, open('configs/thesis_models.yaml', 'w'), sort_keys=False, allow_unicode=True)

start_servers()
!nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv"""),
    md("## Helpers: thanh tiến độ %, deadline, tự lưu định kỳ"),
    code(r"""import threading
from tqdm.auto import tqdm
os.environ['THESIS_SERVER_TAG'] = f'kaggle-t4x2-{KV_TYPE}-p{PARALLEL}-{LLAMA_TAG}'
PROGRESS = 'results/thesis/progress.json'
LOG_EVERY_S = 300   # in một dòng tiến độ ra log mỗi 5 phút (thấy được cả khi chạy Commit)

def _hms(sec):
    sec = int(sec); return f'{sec//3600}:{sec%3600//60:02d}'

def remaining_s():
    return DEADLINE_HOURS * 3600 - (time.time() - T0)

def save_outputs(verbose=True):
    dst = '/kaggle/working/thesis_runs'
    if os.path.exists('results/thesis/runs'):
        shutil.copytree('results/thesis/runs', dst, dirs_exist_ok=True)
        shutil.make_archive('/kaggle/working/thesis_runs', 'zip', root_dir='/kaggle/working', base_dir='thesis_runs')
    if verbose:
        print(subprocess.run('python -m src.thesis.cli status', shell=True, capture_output=True, text=True).stdout)

def _snapshot_loop():
    while True:
        time.sleep(SNAPSHOT_MIN * 60)
        try: save_outputs(verbose=False)
        except Exception as e: print('snapshot error:', e)
if not any(t.name == 'snapshot' for t in threading.enumerate()):
    threading.Thread(target=_snapshot_loop, name='snapshot', daemon=True).start()

def cli(args, timeout=None):
    # Chạy 1 job; hiện thanh tqdm theo số câu đã xong (đọc progress.json do runner ghi). Dừng an toàn ở deadline.
    t0 = time.time(); timeout = timeout or max(60, remaining_s())
    if os.path.exists(PROGRESS): os.remove(PROGRESS)
    log = open('/kaggle/working/cli.log', 'a'); log.write(f'\n>>> {args}\n'); log.flush()
    proc = subprocess.Popen(f'python -m src.thesis.cli {args}', shell=True, stdout=log, stderr=subprocess.STDOUT)
    bar, desc, last_log, start_done = None, None, 0.0, None
    while True:
        finished = proc.poll() is not None
        try: pr = json.load(open(PROGRESS))
        except Exception: pr = None
        if pr and pr['total'] > 0:
            if pr['desc'] != desc:
                if bar: bar.close()
                desc = pr['desc']; bar = tqdm(total=max(pr['total'], 1), desc=desc, unit='câu', mininterval=5)
            bar.n = pr['done']; bar.refresh()
            if start_done is None: start_done = pr['done']
            if time.time() - last_log >= LOG_EVERY_S:
                last_log = time.time(); el = time.time() - t0; new = pr['done'] - start_done
                eta = _hms(el / new * (pr['total'] - pr['done'])) if new > 0 else '?'
                print(f"[{pr['desc']}] {pr['done']}/{pr['total']} ({100*pr['done']/pr['total']:.0f}%) | đã chạy {_hms(el)} | còn ~{eta} | tổng thời gian phiên {_hms(time.time()-T0)}", flush=True)
        if finished: break
        if time.time() - t0 > timeout:
            proc.terminate(); print('\njob dừng ở deadline (chạy tiếp được):', args); break
        time.sleep(5)
    if bar: bar.close()
    if pr and pr.get('start') == pr['total']:
        print('(điều kiện này đã xong từ trước — bỏ qua)')
    print(open('/kaggle/working/cli.log').read()[-300:].split('>>>')[-1].strip()[-300:])
    return time.time() - t0"""),
    md("## Smoke + đo throughput (dữ liệu thật của E1, không lãng phí)"),
    code("""from datetime import datetime, timezone
since = datetime.now(timezone.utc).isoformat()
# P6 has no E1 data in its bundle -> smoke on the first P6 job instead (real data, resumed by the queue)
if QUEUE_NAME == 'P6':
    dt = cli(f'run-intervention --exp E2 --set H --name I1 --model thinking --failures-only --limit {SMOKE_LIMIT}')
    f = 'results/thesis/runs/E2/thinking/I1/predictions.jsonl'
else:
    dt = cli(f'run-condition --exp E1 --set H --condition C0 --model thinking --limit {SMOKE_LIMIT}')
    f = 'results/thesis/runs/E1/thinking/C0/predictions.jsonl'
recs = [json.loads(l) for l in open(f)] if os.path.exists(f) else []
new = [r for r in recs if r['created_utc'] >= since]
if not new: print('Smoke: các câu này đã có kết quả từ phiên trước -> bỏ qua đo tốc độ')
tok = sum(r['completion_tokens'] for r in new)
print(f'{len(new)} câu, {tok} token output, {dt/60:.1f} phút -> {tok/max(dt,1):.0f} token/s tổng (mẫu nhỏ nên thấp hơn khi chạy đầy tải)')
dec = [r['timings']['predicted_per_second'] for r in new if r.get('timings')]
if dec: print(f'tốc độ decode mỗi chuỗi: {sum(dec)/len(dec):.1f} tok/s  -> ước tính đầy tải ≈ {sum(dec)/len(dec)*PARALLEL*len(PORTS):.0f} tok/s (cận trên)')
for r in new[:3]:
    print(r['sample_id'][:40], '| parsed', r['parsed_answer'], '| GT', r['ground_truth'], '| tokens', r['completion_tokens'],
          '| finish', r['finish_reason'], '| reasoning chars', len(r.get('reasoning_content') or ''))
save_outputs()"""),
    md("## Hàng đợi chính (chạy khi Commit). Dừng an toàn ở deadline."),
    code("""QUEUES = {
  'P1': ['run-condition --exp E1 --set H --condition C0 --model thinking',
         'run-condition --exp E1 --set H --condition C1 --source human --model thinking',
         'run-condition --exp E1 --set H --condition C3 --source human --model thinking',
         'run-condition --exp E1 --set H --condition C2 --source human --model thinking',
         'run-condition --exp E1 --set H --condition C4 --source human --model thinking'],
  'P2': ['run-intervention --exp E2 --set H --name I2 --model thinking',
         'run-intervention --exp E2 --set H --name I1 --model thinking --failures-only'],
  'P3': [f'run-condition --exp E1 --set H --condition {c} --source auto --model thinking' for c in ('C1', 'C3', 'C2', 'C4')],
  'P4': ['run-condition --exp E1 --set F --condition C0 --model thinking'] +
        [f'run-condition --exp E1 --set F --condition {c} --source auto --model thinking' for c in ('C1', 'C3', 'C2', 'C4')],
  'I7': ['run-intervention --exp E2 --set H+F --name I7 --model thinking --failures-only --budget-exhausted-only'],
  # P5 (03/10, 14 giờ GPU cuối): theo thứ tự ưu tiên; chạy lại cùng queue ở commit sau sẽ tiếp từ chỗ dừng.
  #  1-2. I5 tự-mô tả (Thinking tự OCR+mô tả ảnh, rồi tự suy luận KHÔNG ảnh) = phiên bản thật của C3 (+7,6 điểm, p=0,023)
  #       trên 65 câu sai + 40 câu đúng (đối chứng gây hại)
  #  3.   I2 (P2 structured reasoning) trên 65 câu sai
  #  4.   I7 (thinking budget 24k) trên 30 câu sai đã cạn budget 12k -> tự đổi cấu hình server
  'P5': ['run-intervention --exp E2 --set H --name I5 --model thinking --tool-model thinking --failures-only',
         'run-intervention --exp E2 --set H --name I5 --model thinking --tool-model thinking --correct-only --limit 40',
         'run-intervention --exp E2 --set H --name I2 --model thinking --failures-only',
         'run-intervention --exp E2 --set H --name I7 --model thinking --failures-only --budget-exhausted-only'],
  # P6 (19/10): the 3 planned interventions never run (I1 answer-commitment control, I3 self-OCR, I4 self-zoom)
  # on the same 65 baseline failures as I2/I5/I7, same server config. I3 reuses the cached OCR of I5.
  # Then the 40-item harm control for I3/I4 if time is left.
  'P6': ['run-intervention --exp E2 --set H --name I1 --model thinking --failures-only',
         'run-intervention --exp E2 --set H --name I3 --model thinking --tool-model thinking --failures-only',
         'run-intervention --exp E2 --set H --name I4 --model thinking --tool-model thinking --failures-only',
         'run-intervention --exp E2 --set H --name I3 --model thinking --tool-model thinking --correct-only --limit 40',
         'run-intervention --exp E2 --set H --name I4 --model thinking --tool-model thinking --correct-only --limit 40'],
}
def start_i7_servers():
    # I7: thinking budget 24k + max_tokens 28.672 -> mỗi slot cần ~31k context và -n 28672
    # (nếu giữ -n 16384, llama-server tự cắt max_tokens xuống 16.384 -> I7 vô nghĩa).
    try:
        start_servers(parallel=2, ctx_per_slot=31744, n_predict=28672)
    except RuntimeError as e:
        print('2 slot x 31k không đủ VRAM -> dùng 1 slot/GPU (ghi nhận trong server_tag)'); start_servers(parallel=1, ctx_per_slot=31744, n_predict=28672)
    print(subprocess.run('nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv', shell=True, capture_output=True, text=True).stdout)

if QUEUE_NAME == 'I7':
    start_i7_servers()
jobs = QUEUES[QUEUE_NAME]
i7_started = QUEUE_NAME == 'I7'
for i, job in enumerate(jobs, 1):
    if remaining_s() < 600: print('deadline reached'); break
    if '--name I7' in job and not i7_started:
        start_i7_servers(); i7_started = True
    print(f'=== Job {i}/{len(jobs)} ({100*(i-1)/len(jobs):.0f}% hàng đợi) | còn {remaining_s()/3600:.1f} giờ ===', job)
    cli(job); save_outputs()
save_outputs()"""),
]
nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "notebooks" / "Thesis_Kaggle_Runner.ipynb"
nbf.write(nb, out)
print("wrote", out)
