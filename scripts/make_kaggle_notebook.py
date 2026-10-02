"""Generate notebooks/Thesis_Kaggle_Runner.ipynb (run: python scripts/make_kaggle_notebook.py).

Design for Kaggle (2x T4, 16 GB each, sessions <= 12 h, /kaggle/working kept only for committed runs):
- finds the bundle anywhere under /kaggle/input; merges results of previous runs found in other inputs
- one llama-server per GPU (same GGUF Q4_K_M + sampling as the 66.25% baseline)
- job queue with a global deadline; every job is resume-safe (append-only JSONL), so a killed job loses nothing
- results copied to /kaggle/working/thesis_runs (+ zip) so they survive as the notebook's Output
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# ViEGA — Kaggle runner (2× T4, $0)

Chạy các thí nghiệm E1/E2 bằng **llama.cpp + Qwen3-VL-8B-Thinking Q4_K_M**, cùng backend và tham số với baseline 66,25%.

**Cách dùng:**
1. Settings → Accelerator **GPU T4 x2**, Internet **On**, Persistence **Files only**.
2. Add Input → dataset bundle (`vmmu-thesis-bundle`). Từ phiên thứ 2: thêm Output của phiên trước làm Input.
3. Chạy thử từng cell (Interactive) đến cell **Smoke**. OK thì **Save Version → Save & Run All (Commit)** để chạy nền tới 12 giờ.

Kết quả nằm ở tab Output: `thesis_runs/` và `thesis_runs.zip`. Mọi job đều chạy tiếp được từ chỗ dừng."""),
    code("""# ===== CONFIG (chỉ sửa ở đây) =====
QUEUE_NAME = 'P1'          # 'P1' = E1 trên H (bản người làm); 'P2' = can thiệp trên H; 'P3' = H bản tự động; 'P4' = F; 'I7'
PARALLEL = 4               # số slot mỗi GPU. Với KV q8_0: 4 slot ≈ cùng VRAM với 2 slot f16 (~13 GB/T4). Hết VRAM → 3
KV_TYPE = 'q8_0'           # deviation đã ghi trong prereg §7 (mọi so sánh ghép cặp với C0′ cùng cấu hình)
CTX_PER_SLOT = 18432       # prompt (~2,5k) + output tối đa 16.384
DEADLINE_HOURS = 11.3      # dừng nhận job mới trước giới hạn 12 giờ của Kaggle
SMOKE_LIMIT = 16           # số câu chạy thử (≥ 2 vòng đầy slot để đo tốc độ đúng hơn)
LLAMA_TAG = 'b11053'
HF_REPO = 'Qwen/Qwen3-VL-8B-Thinking-GGUF'
MODEL_FILE, MMPROJ_FILE = 'Qwen3VL-8B-Thinking-Q4_K_M.gguf', 'mmproj-Qwen3VL-8B-Thinking-F16.gguf'
PORTS = [8080, 8081]"""),
    code("""import os, glob, json, shutil, subprocess, time, pathlib, urllib.request
T0 = time.time()
cands = [p for p in glob.glob('/kaggle/input/**/src/thesis/cli.py', recursive=True)]
assert cands, 'Không tìm thấy bundle: hãy Add Input dataset chứa thư mục src/thesis'
BUNDLE = str(pathlib.Path(cands[0]).parents[2])
WORK = '/kaggle/working/vmmu'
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
for prev in glob.glob('/kaggle/input/**/thesis_runs', recursive=True):
    for f in glob.glob(prev + '/**/*.jsonl', recursive=True):
        if f.endswith('errors.jsonl'): continue
        rel = os.path.relpath(f, prev)
        added += merge_jsonl(f, os.path.join('results/thesis/runs', rel))
    for f in glob.glob(prev + '/**/run_config.yaml', recursive=True):
        dst = os.path.join('results/thesis/runs', os.path.relpath(f, prev))
        os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(f, dst) if not os.path.exists(dst) else None
print('records merged from previous runs:', added)"""),
    md("## llama.cpp: chẩn đoán → bản dựng sẵn (cần GLIBC ≥ 2.38 + gói cudart) → nếu không được thì build từ source (~25–40 phút)"),
    code(r"""LL = pathlib.Path('/kaggle/working/llama'); LL.mkdir(exist_ok=True)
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
    cmd = (f"cd /kaggle/working && rm -rf llama.cpp && git clone -q --depth 1 --branch {LLAMA_TAG} https://github.com/ggml-org/llama.cpp && cd llama.cpp && "
           f"cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release "
           f"-DCMAKE_CUDA_COMPILER={nvcc} -DCUDA_cuda_driver_LIBRARY={libcuda} -DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64/stubs "
           f"> /kaggle/working/cmake.log 2>&1 && cmake --build build -j 4 --target llama-server >> /kaggle/working/cmake.log 2>&1")
    if subprocess.run(cmd, shell=True).returncode:
        print(sh('tail -60 /kaggle/working/cmake.log'))
        raise RuntimeError('build failed — gửi 60 dòng log ở trên cho Claude')
    server, LIBPATH = '/kaggle/working/llama.cpp/build/bin/llama-server', '/kaggle/working/llama.cpp/build/bin'
    assert works(server, LIBPATH), 'build xong nhưng không thấy GPU'

os.environ['LD_LIBRARY_PATH'] = LIBPATH + ':' + os.environ.get('LD_LIBRARY_PATH', '')
print('llama-server:', server)"""),
    code("""from huggingface_hub import hf_hub_download
model_path = hf_hub_download(HF_REPO, MODEL_FILE, local_dir='/kaggle/working/models')
mmproj_path = hf_hub_download(HF_REPO, MMPROJ_FILE, local_dir='/kaggle/working/models')
print(model_path, mmproj_path)"""),
    md("## Khởi động 2 server (mỗi GPU một server)"),
    code("""procs = []
def start_servers(parallel=PARALLEL, ctx_per_slot=CTX_PER_SLOT, kv=KV_TYPE):
    for p in procs: p.terminate()
    procs.clear(); time.sleep(3)
    for gpu, port in enumerate(PORTS):
        cmd = [server, '-m', model_path, '--mmproj', mmproj_path, '-ngl', '99', '-fa', 'on',
               '--ctx-size', str(parallel * ctx_per_slot), '--parallel', str(parallel),
               '-ctk', kv, '-ctv', kv, '--host', '127.0.0.1', '--port', str(port),
               '-n', '16384', '--seed', '3407', '--temp', '0']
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
    # client concurrency per server must equal --parallel
    import yaml
    cfg = yaml.safe_load(open('configs/thesis_models.yaml'))
    cfg['backends']['llama_thinking']['max_concurrency'] = parallel
    yaml.safe_dump(cfg, open('configs/thesis_models.yaml', 'w'), sort_keys=False, allow_unicode=True)

start_servers()
!nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv"""),
    md("## Helpers: chạy job có deadline, lưu kết quả ra Output"),
    code("""def remaining_s():
    return DEADLINE_HOURS * 3600 - (time.time() - T0)

def cli(args, timeout=None):
    t = time.time(); timeout = timeout or max(60, remaining_s())
    try:
        r = subprocess.run(f'python -m src.thesis.cli {args}', shell=True, capture_output=True, text=True, timeout=timeout)
        print(r.stdout[-800:], r.stderr[-800:] if r.returncode else '')
    except subprocess.TimeoutExpired:
        print('job stopped at deadline (resume-safe):', args)
    return time.time() - t

def save_outputs():
    dst = '/kaggle/working/thesis_runs'
    if os.path.exists('results/thesis/runs'):
        shutil.copytree('results/thesis/runs', dst, dirs_exist_ok=True)
        shutil.make_archive('/kaggle/working/thesis_runs', 'zip', dst)
    print(subprocess.run('python -m src.thesis.cli status', shell=True, capture_output=True, text=True).stdout)"""),
    md("## Smoke + đo throughput (dữ liệu thật của E1, không lãng phí)"),
    code("""from datetime import datetime, timezone
since = datetime.now(timezone.utc).isoformat()
dt = cli(f'run-condition --exp E1 --set H --condition C0 --model thinking --limit {SMOKE_LIMIT}')
recs = [json.loads(l) for l in open('results/thesis/runs/E1/thinking/C0/predictions.jsonl')]
new = [r for r in recs if r['created_utc'] >= since]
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
}
if QUEUE_NAME == 'I7':
    start_servers(parallel=2, ctx_per_slot=28672)   # I7 cần ~28k context mỗi slot
for job in QUEUES[QUEUE_NAME]:
    if remaining_s() < 600: print('deadline reached'); break
    print('>>>', job, f'(còn {remaining_s()/3600:.1f} giờ)'); cli(job); save_outputs()
save_outputs()"""),
]
nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parent.parent / "notebooks" / "Thesis_Kaggle_Runner.ipynb"
nbf.write(nb, out)
print("wrote", out)
