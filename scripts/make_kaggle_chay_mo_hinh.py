"""Notebook Kaggle: tác tử ViEGA chạy thật trên GPU, từ đọc đề đến giữ, chuyển lên hoặc từ chối, bằng chính mã dự án.

Mỗi câu đi qua đúng ViEGAAgent.solve của src/thesis/agent.py:
  - tầng giám sát trước khi nghĩ: r_cạn, r_sai đọc từ nhật ký lần chạy thật thứ hai, vì cần trạng thái ẩn lớp 24 mà
    llama-server bản thường không trả ra;
  - tầng điều khiển trước khi nghĩ: Planner.plan chạy trên Kaggle với bộ nhớ của tác tử (agent_native/fold0, fold1);
  - tầng giải bài: Qwen3-VL-8B-Thinking Q4_K_M nghĩ thật trên GPU T4 qua LiveTools.think, trong ngân sách vừa cấp;
  - tự kiểm: Planner.keep chạy trên Kaggle với số token vừa sinh;
  - chuyển lên: câu trả lời Gemini đọc từ nhật ký, vì notebook không có khóa API;
  - ba chế độ sau khi trả lời: p̂ của năm công cụ đọc từ tệp điểm bộ chuẩn, ngưỡng ĝ, k%, τ_α tính lại trên Kaggle
    bằng binfit và cp_threshold chép nguyên văn.
Tám câu mặc định là tám trường hợp của mục 2.5a trong DEMO/kiem_tra_chuong_trinh.ipynb (DEMO/_mot_cau.chon_truong_hop).

python scripts/make_kaggle_chay_mo_hinh.py        # viết DEMO/kaggle/viega-chay-mo-hinh.ipynb và kernel-metadata.json
kaggle kernels push -p DEMO/kaggle                 # đưa lên Kaggle, Kaggle chạy một lần trên GPU T4
"""
from __future__ import annotations

import ast
import base64
import inspect
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SLUG = "viega-chay-mo-hinh"
KD = ROOT / "DEMO/kaggle"
LIVE2 = ROOT / "results/thesis/agent_live2"
FOLDS = "results/thesis/viega/agent_native"
HAT_GIONG, C_G, K, ALPHA = 2026, 0.10, 0.30, 0.20   # giống ô tám trường hợp của mục 2.5a
NAM_CONG_CU = ["tool_pre", "tool_entropy", "tool_text", "tool_end", "tool_self"]


def import_closure(starts):
    """Các tệp src/ mà các module khởi đầu import tới (kể cả __init__.py của gói)."""
    def modfile(m):
        p = ROOT / (m.replace(".", "/") + ".py")
        if p.exists():
            return p
        p = ROOT / m.replace(".", "/") / "__init__.py"
        return p if p.exists() else None

    seen = {}

    def visit(m):
        if m in seen:
            return
        f = modfile(m)
        if f is None:
            return
        seen[m] = f
        parts = m.split(".")
        for i in range(1, len(parts)):
            visit(".".join(parts[:i]))
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("src"):
                visit(n.module)
                for a in n.names:
                    visit(n.module + "." + a.name)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.startswith("src"):
                        visit(a.name)
    for s in starts:
        visit(s)
    return sorted({str(f.relative_to(ROOT)) for f in seen.values()})


def dieu_khien_sau_py() -> str:
    """Module nhỏ chứa nguyên văn binfit và cp_threshold, vì hai tệp gốc import cả bộ chấm điểm."""
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
    from agent_vs_rules_21_11 import binfit
    from score_reserve_07_11 import cp_threshold
    out = ['"""Tầng điều khiển sau khi trả lời: hai hàm chép nguyên văn từ mã dự án.']
    for f in (binfit, cp_threshold):
        dong, dau = inspect.getsourcelines(f)
        out.append(f"{f.__name__}: {Path(inspect.getsourcefile(f)).resolve().relative_to(ROOT)}, dòng {dau}-{dau + len(dong) - 1}")
    out += ['"""', "import numpy as np", "from scipy.stats import beta", "", ""]
    out += [inspect.getsource(binfit), "", inspect.getsource(cp_threshold)]
    return "\n".join(out)


def code_zip(files, extra):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f, b in [(f, (ROOT / f).read_bytes()) for f in files] + list(extra.items()):
            zi = zipfile.ZipInfo(f, date_time=(2026, 12, 11, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, b)
    return base64.b64encode(buf.getvalue()).decode()


def params_lan_chay():
    params = None
    for l in open(LIVE2 / "qwen_records.jsonl", encoding="utf-8"):
        r = json.loads(l)
        assert params is None or r["params"] == params, "tham số lấy mẫu không đồng nhất"
        params = r["params"]
    return params


def du_lieu_tac_tu():
    """Mọi số cần cho notebook, đọc từ nhật ký và tệp điểm bằng chính các hàm của DEMO/_mot_cau.py."""
    sys.path[:0] = [str(ROOT / "DEMO"), str(ROOT / "scripts"), str(ROOT)]
    import _mot_cau as mc
    from _chung import TEN_CONG_CU, dap_an
    D = mc.du_lieu()
    tap, gem, nua, d, vt, qb, gb, qwen = D["tap"], D["gem"], D["nua"], D["d"], D["vt"], D["qb"], D["gb"], D["qwen"]
    cau = {}
    for sid, ep in tap.items():
        tk = next((b for b in ep["steps"] if b["kind"] == "tự kiểm sau khi trả lời"), None)
        q = qwen.get(sid) or {}
        cau[sid] = {"r_loop": ep["percept"]["r_loop"], "r_wrong": ep["percept"]["r_wrong"], "ms": ep["percept"].get("ms", 0.0),
                    "nua": int(nua[sid]),
                    "nk": {"budget": int(ep["budget"]), "source": ep["source"], "answer": ep["answer"], "duong": mc.duong_giai(ep),
                           "tokens": int(q.get("completion_tokens") or 0), "qwen_answer": q.get("parsed_answer"),
                           "p_correct": tk["p_correct"] if tk else None, "eu": ep["plan"]["eu"]}}
    gem_nk = {sid: {"answer": g.get("parsed_answer"), "latency_s": round(float(g.get("latency_ms") or 0) / 1000, 2),
                    "raw": (g.get("raw_output") or "")[-500:]} for sid, g in gem.items()}
    cung = d["set"] == "MMMU-Pro"
    bc = {}
    for sid in D["co_du"]:
        i = vt[sid]
        cc = []
        for k in NAM_CONG_CU:
            v = float(d[k][i])
            if np.isfinite(v):
                cc.append([TEN_CONG_CU[k], round(v, 4), round(float(np.mean(d[k][cung & np.isfinite(d[k])] < v)), 3)])
        bc[sid] = {"qwen": dap_an(qb.get(sid)), "qwen_tokens": int((qb.get(sid) or {}).get("completion_tokens") or 0),
                   "y": int(d["y"][i]), "gem": dap_an(gb.get(sid)), "gw": None if not np.isfinite(d["gw"][i]) else int(d["gw"][i]),
                   "P1": float(d["P1"][i]), "cong_cu": cc}
    m = cung & np.isfinite(d["P1"]) & np.isfinite(d["gw"])
    bang = {"sid": [str(s) for s in d["sid"][m]], "P1": [float(x) for x in d["P1"][m]], "y": [int(x) for x in d["y"][m]],
            "gw": [int(x) for x in d["gw"][m]]}
    ca = mc.chon_truong_hop(HAT_GIONG, C_G, K, ALPHA)
    truong_hop = [[ten, kq["sid"]] for ten, kq in ca]
    ky_vong = {kq["sid"]: {m_: mc.dieu_khien(vt[kq["sid"]], m_, t)["quyet"] for m_, t in (("chi phí", C_G), ("ngân sách k%", K), ("mức sai α", ALPHA))}
               for _, kq in ca}
    return cau, gem_nk, bc, bang, truong_hop, ky_vong


def vn(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def main():
    files = import_closure(["src.thesis.agent_live", "src.thesis.data", "src.thesis.agent"]) + ["scripts/run_agent_live.py"]
    files += sorted(str(p.relative_to(ROOT)) for f in (0, 1) for p in (ROOT / FOLDS / f"fold{f}").glob("*") if p.is_file())
    cau, gem_nk, bc, bang, truong_hop, ky_vong = du_lieu_tac_tu()
    extra = {"scripts/dieu_khien_sau.py": dieu_khien_sau_py().encode(),
             "du_lieu_tac_tu.json": json.dumps({"CAU": cau, "GEM_NK": gem_nk, "BC": bc, "BANG": bang, "TRUONG_HOP": truong_hop,
                                                "KY_VONG": ky_vong}, ensure_ascii=False, separators=(",", ":")).encode()}
    emb = code_zip(files, extra)
    params = params_lan_chay()
    sids = list(dict.fromkeys(s for _, s in truong_hop))
    n_vn = sum(not s.startswith("MMMUPro_") for s in cau); n_en = len(cau) - n_vn
    base = json.load(open(ROOT / "notebooks/Thesis_Kaggle_Runner.ipynb", encoding="utf-8"))
    cells = []

    def md(s):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": s})

    def code(s, gpu=False):
        cells.append({"cell_type": "code", "metadata": {"tags": ["gpu"] if gpu else []}, "execution_count": None, "outputs": [], "source": s})

    md(f"""# Tác tử ViEGA chạy thật trên GPU: đọc đề, cấp ngân sách, nghĩ, tự kiểm, rồi giữ, chuyển lên hoặc từ chối

Notebook này là mục 2.5c của biên bản và của DEMO/kiem_tra_chuong_trinh.ipynb. Mỗi câu đi qua đúng hàm `ViEGAAgent.solve` của `src/thesis/agent.py`, với tầng giải bài là Qwen3-VL-8B-Thinking chạy thật trên GPU T4. Mã dự án được nhúng nguyên văn; ô 2 in mã băm từng tệp để so với repo.

Luồng của tác tử cho một câu, theo Hình 3.2 của khóa luận:

| Bước | Tầng | Việc làm | Ở notebook này |
|---|---|---|---|
| 1 | Giám sát, trước khi nghĩ | Hai bộ dò đọc trạng thái ẩn lớp 24 khi mô hình vừa đọc xong đề, ra r_cạn và r_sai | Đọc từ nhật ký lần chạy thật thứ hai, vì llama-server bản thường không trả trạng thái ẩn |
| 2 | Điều khiển, trước khi nghĩ | `Planner.plan` tính lợi ích kỳ vọng của 13 hành động: chuyển lên ngay, hoặc nghĩ tối đa 1.000 đến 12.000 token | Chạy thật, bằng bộ nhớ của tác tử |
| 3 | Giải bài | Qwen đọc ảnh đề và nghĩ trong ngân sách vừa cấp | Chạy thật trên GPU |
| 4 | Giám sát và điều khiển, sau khi trả lời | `Planner.keep` tính xác suất đúng từ số token vừa sinh, rồi giữ đáp án hoặc chuyển lên | Chạy thật |
| 5 | Ngoài tác tử | Gemini trả lời câu được chuyển lên | Đọc từ nhật ký, vì notebook không có khóa API |
| 6 | Điều khiển, sau khi trả lời | Năm công cụ gộp thành xác suất sai p̂, rồi ba chế độ quyết định: chi phí và ngân sách k% thì giữ hoặc chuyển lên, mức sai α thì giữ hoặc từ chối | p̂ đọc từ tệp điểm của bộ chuẩn; ngưỡng tính lại ở đây |

Bước 6 dùng lời giải của bộ chuẩn cho cùng câu, không dùng lời giải vừa sinh, vì năm công cụ cần trạng thái ẩn của bản fp16 và một lượt tự chấm. Như cuối Mục 3.5, tầng này được đánh giá riêng.

Dữ liệu:

- Tập thử của tác tử có {vn(len(cau))} câu, gồm {n_vn} câu VMMU và {n_en} câu MMMU-Pro, theo Mục 4.4.3. {n_vn} câu VMMU là các câu có đủ lời giải trong tập kiểm tra giữ riêng 200 câu; {n_en} câu MMMU-Pro là các câu chưa từng được chạy. Lần chạy thật thứ hai chạy cả {vn(len(cau))} câu và cho các số 27,1%, 1.948 token, 66,9%.
- Bước 6 cần p̂, nên chỉ làm được trên {len(bc)} câu, là phần chung của tập thử và bộ chuẩn, toàn bộ là câu MMMU-Pro.
- Tám câu mặc định là tám trường hợp của mục 2.5a. Mỗi câu rút ngẫu nhiên với hạt {HAT_GIONG} trong nhóm có cùng đường đi trong nhật ký, không chọn theo đúng sai.

Lần chạy thật chạy trên GPU L4 với máy chủ đã vá và hai câu song song; ở đây là T4, một câu một lúc. Vì vậy dù cùng hạt giống, lời giải mới khác lần chạy thật; chạy lại notebook này trên T4 thì ra trùng từng token. Bước 1, 2 và 6 không phụ thuộc lời giải mới nên phải trùng nhật ký. Bước 3 và 4 có thể đi đường khác; notebook in cả hai để đối chiếu. Thời gian: cài đặt khoảng 5 phút, tám câu khoảng 10 đến 30 phút.
""")
    code(f"""# Ô 1. Các câu sẽ chạy và tham số của ba chế độ sau khi trả lời.
# Có thể thay bằng mã câu bất kỳ trong {vn(len(cau))} câu của tập thử; ô 5 in vài mã để chọn. Bước 6 chỉ chạy với câu có p̂.
SIDS = {json.dumps(sids, ensure_ascii=False)}
C_G, K, ALPHA = {C_G}, {K}, {ALPHA}   # chi phí: chuyển lên khi p̂ − ĝ > C_G; ngân sách: chuyển lên K câu rủi ro nhất; mức sai: từ chối khi p̂ > τ_α""")
    code(f"""# Ô 2. Giải nén mã dự án, bộ nhớ tác tử, dữ liệu nhật ký; nối dữ liệu đề; in mã băm từng tệp.
LLAMA_TAG = 'b11053'
HF_REPO = 'Qwen/Qwen3-VL-8B-Thinking-GGUF'
MODEL_FILE, MMPROJ_FILE = 'Qwen3VL-8B-Thinking-Q4_K_M.gguf', 'mmproj-Qwen3VL-8B-Thinking-F16.gguf'
PARAMS = {json.dumps(params)}   # results/thesis/agent_live2/qwen_records.jsonl
MA_DU_AN = '{emb}'
import os, sys, glob, io, json, time, base64, hashlib, zipfile, pathlib, subprocess, shutil
WORK = '/tmp/vmmu'
shutil.rmtree(WORK, ignore_errors=True); os.makedirs(WORK)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(MA_DU_AN))) as z:
    z.extractall(WORK); ten = sorted(z.namelist())
print('Tệp nhúng trong notebook, SHA-256 16 ký tự đầu (so bằng: sha256sum <tệp> | cut -c1-16):')
for f in ten:
    b = open(os.path.join(WORK, f), 'rb').read(); n = b.count(b'\\n')
    print(f'  {{hashlib.sha256(b).hexdigest()[:16]}}  {{n:6d}} dòng  {{f}}')
print('scripts/dieu_khien_sau.py chép nguyên văn binfit và cp_threshold; du_lieu_tac_tu.json do scripts/make_kaggle_chay_mo_hinh.py đọc từ nhật ký và tệp điểm')
DL = json.load(open(f'{{WORK}}/du_lieu_tac_tu.json', encoding='utf-8'))
CAU, GEM_NK, BC, BANG, TRUONG_HOP, KY_VONG = (DL[k] for k in ('CAU', 'GEM_NK', 'BC', 'BANG', 'TRUONG_HOP', 'KY_VONG'))
pq = sorted(glob.glob('/kaggle/input/**/data/data/*.parquet', recursive=True))
assert pq, 'Chưa gắn bộ dữ liệu vmmu-fresh-bundle (Add Input > Your Datasets)'
os.makedirs(f'{{WORK}}/data/data')
for f in pq:
    os.symlink(f, f'{{WORK}}/data/data/{{os.path.basename(f)}}')
print('Dữ liệu đề:', *[os.path.basename(f) for f in pq])
sys.path[:0] = [WORK, f'{{WORK}}/scripts']; os.chdir(WORK)
print(subprocess.run('nvidia-smi --query-gpu=index,name,memory.total --format=csv', shell=True, capture_output=True, text=True).stdout)""")
    code("# Ô 3. llama-server bản b11053: bản dựng sẵn, nếu không chạy được thì dựng từ mã nguồn (ô dùng chung với các lượt chạy trước)\n"
         "import os, subprocess, pathlib\n" + "".join(base["cells"][6]["source"]), gpu=True)
    code("# Ô 4. Tải trọng số mô hình, bật máy chủ bằng start_server của scripts/run_agent_live.py, cùng cờ như lần chạy thật\n"
         + "".join(base["cells"][7]["source"]) + """
import argparse
import run_agent_live as ral   # scripts/run_agent_live.py
OUT = pathlib.Path('/kaggle/working/nhat_ky'); OUT.mkdir(parents=True, exist_ok=True)
a = argparse.Namespace(server_bin=server, model=model_path, mmproj=mmproj_path, parallel=1, ctx=18432, libpath=LIBPATH)
t0 = time.time(); proc = ral.start_server(a, 0, 8080, OUT)
try:
    ral.wait_health(8080, proc)
except Exception:
    print(open(OUT / 'server_8080.log').read()[-3000:]); raise
URL = 'http://127.0.0.1:8080'
print('Máy chủ sẵn sàng sau', round(time.time() - t0), 'giây;', ' '.join(proc.args))""", gpu=True)
    md("""## Dữ liệu: tập thử, phần có p̂, tám câu được chọn

Ô dưới đếm lại từ dữ liệu vừa giải nén, không gõ tay con số nào.""")
    code("""# Ô 5. Dữ liệu
import random
import pandas as pd
from collections import Counter
bo = Counter('MMMU-Pro' if s.startswith('MMMUPro_') else 'VMMU' for s in CAU)
print(f"Tập thử của tác tử, lần chạy thật thứ hai: {len(CAU)} câu = {bo['VMMU']} câu VMMU + {bo['MMMU-Pro']} câu MMMU-Pro")
print('Đường đi của các câu trong nhật ký:')
for k, v in Counter(c['nk']['duong'] for c in CAU.values()).most_common():
    print(f'   {v:5d} câu  {k}')
print(f"Câu có cả nhật ký và p̂ của bộ chuẩn: {len(BC)}, toàn bộ là MMMU-Pro. Ngưỡng ở bước 6 tính trên {len(BANG['sid'])} câu MMMU-Pro có p̂ và nhãn của Gemini.")
print('\\nTám trường hợp của mục 2.5a, rút với hạt cố định trong nhóm cùng đường đi:')
display(pd.DataFrame([{'Trường hợp': t, 'Câu': s, 'Đường đi trong nhật ký': CAU[s]['nk']['duong']} for t, s in TRUONG_HOP]).style.hide(axis='index'))
print('Vài mã câu khác để thử ở ô 1:', *random.Random(0).sample(sorted(BC), 4), *random.Random(0).sample(sorted(s for s in CAU if not s.startswith('MMMUPro_')), 2), sep='\\n   ')""")
    md("""## Mã thật của luồng tác tử

In thẳng từ các tệp vừa giải nén. `ViEGAAgent.solve` là vòng lặp. `Planner.plan` và `Planner.keep` là hai quyết định của tầng điều khiển trong vòng lặp. `think_payload` và `LiveTools.think` gửi ảnh đề cho mô hình. `binfit` và `cp_threshold` dựng ngưỡng của ba chế độ sau khi trả lời.""")
    code("""# Ô 6. Mã thật
import inspect
from src.thesis import data
from src.thesis import agent as ag
from src.thesis.agent_live import LiveTools, think_payload
import dieu_khien_sau as dks   # scripts/dieu_khien_sau.py
def xem_ma(obj):
    lines, start = inspect.getsourcelines(obj)
    print(f'--- {os.path.relpath(inspect.getsourcefile(obj), WORK)}, dòng {start}-{start + len(lines) - 1}')
    print(''.join(lines))
for f in (ag.ViEGAAgent.solve, ag.Planner.plan, ag.Planner.keep, think_payload, LiveTools.think):
    xem_ma(f)
print('--- scripts/dieu_khien_sau.py'); print(open(dks.__file__, encoding='utf-8').read())""")
    md("""## Tác tử giải từng câu

Mỗi câu in theo đúng thứ tự tác tử làm: ảnh đề và lời dẫn, rồi bước 1 đến 5 trong lúc `ViEGAAgent.solve` chạy, rồi bước 6 và sơ đồ đường đi. Trong sơ đồ, đường màu cam là đường đi của lần chạy này. Hai lớp bọc `KeHoachInRa` và `CongCuKaggle` chỉ in thêm; mọi quyết định do `Planner.plan`, `Planner.keep` và `ViEGAAgent.solve` gốc đưa ra.""")
    code("""# Ô 7. Hai lớp bọc để in từng bước, ba chế độ sau khi trả lời, sơ đồ đường đi
import numpy as np, httpx
import matplotlib.pyplot as plt
from IPython.display import Image, display, Markdown
from src.evaluation.scorer import check_answer_correctness
TAC_TU = {f: ag.load_agent(pathlib.Path(WORK) / f'results/thesis/viega/agent_native/fold{f}')[1] for f in (0, 1)}
so = lambda x, k=3: f'{x:.{k}f}'.replace('.', ',')
pt = lambda x: f'{100 * x:.0f}%'
ng = lambda x: f'{x:,.0f}'.replace(',', '.')

class KeHoachInRa:
    # Bọc Planner thật của src/thesis/agent.py: gọi đúng plan và keep, chỉ in thêm.
    def __init__(self, pl, sid):
        self.pl, self.sid, self.ke_hoach, self.khop_eu = pl, sid, None, None
    def plan(self, p, exclude=None):
        k = self.pl.plan(p, exclude); self.ke_hoach = k
        nb = self.pl.mem.neighbours(p.r_loop, p.r_wrong, self.pl.k, exclude)
        T, q, g = self.pl.mem.T[nb], self.pl.mem.q[nb], self.pl.mem.g[nb]
        cu = CAU[self.sid]['nk']['eu']
        print(f'2. TẦNG ĐIỀU KHIỂN, TRƯỚC KHI NGHĨ: Planner.plan, tác tử của nửa {CAU[self.sid]["nua"]}, bộ nhớ {len(self.pl.mem)} câu đã chấm')
        print(f'   {self.pl.k} câu gần nhất theo (r_cạn, r_sai): Qwen nghĩ xong sau trung vị {ng(np.median(T))} token, Qwen đúng {pt(q.mean())}, Gemini đúng p_G = {pt(g.mean())}')
        print(f'   Giá tính bằng token: một câu đúng V = {ng(self.pl.V)}, một lượt chuyển lên R = {ng(self.pl.R)}, mỗi token nghĩ 1')
        bang = pd.DataFrame([('chuyển lên ngay' if b == 0 else f'nghĩ tối đa {ng(b)} token', round(v, 1), cu[str(b)], '<- chọn' if b == k.budget else '')
                             for b, v in k.eu.items()], columns=['Hành động', 'Lợi ích kỳ vọng, tính trên Kaggle', 'Nhật ký lần chạy thật', ''])
        display(bang.style.hide(axis='index'))
        self.khop_eu = all(round(v, 1) == cu[str(b)] for b, v in k.eu.items())
        print(f'   -> {"chuyển lên ngay" if k.budget == 0 else "nghĩ tối đa " + ng(k.budget) + " token"}; 13/13 lợi ích kỳ vọng {"trùng" if self.khop_eu else "KHÁC"} nhật ký')
        return k
    def keep(self, plan, p, tokens):
        keep, qh = self.pl.keep(plan, p, tokens)
        cu = CAU[self.sid]['nk']['p_correct']
        print(f'4. TỰ KIỂM SAU KHI TRẢ LỜI: Planner.keep với {ng(tokens)} token vừa sinh, r_cạn và r_sai của bước 1')
        print(f'   P(đúng) = {so(qh)} {">=" if keep else "<"} ngưỡng giữ p_G − R/V = {so(plan.keep_threshold)} -> {"GIỮ đáp án của Qwen" if keep else "CHUYỂN LÊN"}'
              + (f'   (nhật ký: P(đúng) {so(cu)} với {ng(CAU[self.sid]["nk"]["tokens"])} token)' if cu is not None else '   (nhật ký: câu này không qua bước tự kiểm)'))
        return keep, qh
    def __getattr__(self, ten):
        return getattr(self.pl, ten)

class CongCuKaggle:
    # Ba công cụ của tác tử: sense đọc nhật ký, think chạy Qwen thật qua LiveTools.think, ask_gemini đọc nhật ký.
    def __init__(self, live):
        self.live = live
    async def sense(self, sid):
        c = CAU[sid]
        print(f'1. TẦNG GIÁM SÁT, TRƯỚC KHI NGHĨ: r_cạn = {so(c["r_loop"])}, r_sai = {so(c["r_wrong"])}')
        print('   Hai bộ dò đọc trạng thái ẩn lớp 24 ở token cuối của đề; số do GPU tính trong lần chạy thật, đọc từ nhật ký')
        return ag.Percept(sid, c['r_loop'], c['r_wrong'], c['ms'])
    async def think(self, sid, max_tokens, on_progress):
        print(f'3. TẦNG GIẢI BÀI: Qwen3-VL-8B-Thinking nghĩ trên GPU qua LiveTools.think, tối đa {ng(max_tokens)} token', flush=True)
        t0 = time.time(); moc = [0]
        def tien_do(n):
            on_progress(n)
            if n - moc[0] >= 1000:
                moc[0] = n; print(f'   ... {ng(n)} token, {time.time() - t0:.0f} giây', flush=True)
        kq = await self.live.think(sid, max_tokens, tien_do)
        r = self.live.records[-1]; lg = r['reasoning_content']
        print(f'   Đầu lời giải: {lg[:700]!r}')
        if len(lg) > 1400:
            print(f'   Cuối lời giải: {lg[-700:]!r}')
        print(f'   Phần trả lời: {r["raw_output"].strip()[-300:]!r}')
        nk = CAU[sid]['nk']
        print(f'   -> {ng(kq.tokens)} token trong {kq.seconds:.0f} giây, ' + (f'nghĩ xong, chốt {kq.answer}' if kq.finished else 'HẾT NGÂN SÁCH, chưa chốt')
              + (f'   (nhật ký: {ng(nk["tokens"])} token, chốt {nk["qwen_answer"]})' if nk['budget'] else ''))
        return kq
    async def ask_gemini(self, sid):
        if sid in GEM_NK:
            g, nguon = GEM_NK[sid], 'nhật ký lần chạy thật'
        else:
            g, nguon = {'answer': (BC.get(sid) or {}).get('gem') or None}, 'bản ghi Gemini của bộ chuẩn, vì lần chạy thật không chuyển câu này lên'
        print(f'5. CHUYỂN LÊN GEMINI: trả lời {g["answer"]}; đọc từ {nguon}, không gọi API')
        if g.get('raw'):
            print(f'   Cuối câu trả lời của Gemini: {g["raw"][-250:]!r}')
        return ag.ToolResult(g['answer'], float(g.get('latency_s') or 0.0))

def duong_di(e):
    nghi = next((b for b in e.steps if b['kind'] == 'suy nghĩ'), None)
    if e.budget == 0:
        return 'chuyển lên ngay'
    if not nghi['finished']:
        return 'hết ngân sách, chuyển lên'
    if not any(b['kind'] == 'tự kiểm sau khi trả lời' for b in e.steps):
        return 'nghĩ xong nhưng không đọc được đáp án, chuyển lên'
    return 'nghĩ, tự kiểm, giữ' if e.source == 'qwen' else 'nghĩ xong, tự kiểm chuyển lên'

P_ALL, Y_ALL, G_ALL = (np.array(BANG[k], float) for k in ('P1', 'y', 'gw'))
def dieu_khien(sid, che_do, tham_so):
    # Như dieu_khien trong DEMO/_mot_cau.py: ngưỡng ước lượng trên các câu MMMU-Pro khác, bỏ chính câu này.
    p = BC[sid]['P1']; khac = np.array([s != sid for s in BANG['sid']])
    if che_do == 'chi phí':
        g = float(dks.binfit(P_ALL[khac], G_ALL[khac])(np.array([p]))[0])
        return ('CHUYỂN LÊN' if p - g > tham_so else 'GIỮ'), f'p̂ − ĝ = {so(p)} − {so(g)} = {so(p - g)} {">" if p - g > tham_so else "≤"} c_g = {so(tham_so, 2)}'
    if che_do == 'ngân sách k%':
        t = float(np.quantile(P_ALL[khac], 1 - tham_so))
        return ('CHUYỂN LÊN' if p > t else 'GIỮ'), f'p̂ = {so(p)} {">" if p > t else "≤"} ngưỡng của {pt(tham_so)} câu rủi ro nhất = {so(t)}'
    t = dks.cp_threshold(P_ALL[khac], Y_ALL[khac], tham_so, nmin=30)
    if t is None:
        return 'TỪ CHỐI', f'không có τ_α nào đạt α = {pt(tham_so)}'
    return ('TỪ CHỐI' if p > t else 'GIỮ'), f'p̂ = {so(p)} {">" if p > t else "≤"} τ_α = {so(float(t))}, α = {pt(tham_so)}'

def ket_qua_che_do(sid, quyet):
    b = BC[sid]
    if quyet == 'GIỮ':
        return f'giữ đáp án {b["qwen"] or "trống"} của Qwen, {"sai" if b["y"] else "đúng"}'
    if quyet == 'CHUYỂN LÊN':
        return f'lấy đáp án {b["gem"] or "trống"} của Gemini, {"sai" if b["gw"] else "đúng"}'
    return 'không trả lời tự động, chuyển câu cho người'

CAM, MAU = '#eb6834', {'GIỮ': '#2a78d6', 'CHUYỂN LÊN': '#eb6834', 'TỪ CHỐI': '#b03a2e'}
def ve_luong(sid, e, ke_hoach, dung, ba):
    nghi = next((b for b in e.steps if b['kind'] == 'suy nghĩ'), None)
    tk = next((b for b in e.steps if b['kind'] == 'tự kiểm sau khi trả lời'), None)
    gm = next((b for b in e.steps if b['kind'] == 'gọi công cụ Gemini'), None)
    c, kq = CAU[sid], ('đúng' if dung else 'sai')
    N = {'dg': (0, 2, f"1. Tự đánh giá\\nr_cạn {so(c['r_loop'], 2)}, r_sai {so(c['r_wrong'], 2)}"),
         'kh': (2.3, 2, '2. Lập kế hoạch\\n' + ('chuyển lên ngay' if e.budget == 0 else f'nghĩ ≤ {ng(e.budget)} token')),
         'len0': (4.6, 3, 'Chuyển lên ngay\\nkhông nghĩ'),
         'nghi': (4.6, 2, '3. Qwen nghĩ trên GPU' + (f"\\n{ng(nghi['tokens'])} token" if nghi else '')),
         'het': (6.9, 3, 'Hết ngân sách\\nchưa chốt'),
         'chot': (6.9, 2, 'Chốt đáp án' + (f" {nghi['answer']}" if nghi and nghi['finished'] and nghi['answer'] else '')),
         'tk': (9.2, 2, '4. Tự kiểm' + (f"\\nP(đúng) {so(tk['p_correct'], 2)}, ngưỡng {so(ke_hoach.keep_threshold, 2)}" if tk else '')),
         'giu': (11.6, 2, 'Giữ đáp án Qwen' + (f'\\n{e.answer}, {kq}' if e.source == 'qwen' else '')),
         'gem': (11.6, 3, '5. Gemini' + (f"\\n{gm['answer']}, {kq}" if gm else ''))}
    on = {'dg', 'kh'}
    if e.budget == 0:
        on |= {'len0', 'gem'}
    else:
        on.add('nghi')
        if not nghi['finished']:
            on |= {'het', 'gem'}
        else:
            on.add('chot')
            on |= ({'tk', 'giu' if tk['keep'] else 'gem'} if tk else {'gem'})
    canh = [('dg', 'kh'), ('kh', 'len0'), ('kh', 'nghi'), ('nghi', 'het'), ('nghi', 'chot'), ('chot', 'tk'), ('tk', 'giu'), ('tk', 'gem'), ('len0', 'gem'), ('het', 'gem')]
    mau = {k: CAM for k in on}
    if ba:
        b = BC[sid]
        N['bc'] = (0, 0.45, f"Lời giải bộ chuẩn\\nQwen {b['qwen'] or '?'}, {'sai' if b['y'] else 'đúng'}")
        N['ct'] = (2.3, 0.45, f"Năm công cụ, bộ gộp\\np̂ = {so(b['P1'], 2)}")
        for j, (ten, (quyet, _)) in enumerate(ba.items()):
            N[f'm{j}'] = (5.4, 1.0 - 0.55 * j, f'6. {ten}: {quyet}')
            N[f'r{j}'] = (9.6, 1.0 - 0.55 * j, ket_qua_che_do(sid, quyet))
            canh += [('ct', f'm{j}'), (f'm{j}', f'r{j}')]
            mau[f'm{j}'] = mau[f'r{j}'] = MAU[quyet]
        canh.append(('bc', 'ct')); mau['bc'] = mau['ct'] = '#555555'
    fig, ax = plt.subplots(figsize=(14, 4.6 if ba else 2.8))
    for a, b2 in canh:
        bat = a in mau and b2 in mau
        ax.annotate('', xy=N[b2][:2], xytext=N[a][:2], zorder=1, arrowprops=dict(arrowstyle='-|>', color=mau[b2] if bat else '#cccccc',
                    lw=2.2 if bat else 0.8, shrinkA=30, shrinkB=30))
    for k, (x, y, chu) in N.items():
        m = mau.get(k)
        ax.text(x, y, chu, ha='center', va='center', fontsize=8, zorder=2, color='black' if m else '#aaaaaa',
                bbox=dict(boxstyle='round,pad=0.4', fc='white' if m else '#f4f4f4', ec=m or '#cccccc', lw=1.6 if m else 0.7))
    ax.text(-1.1, 3.5, 'Bước 1 đến 5: ViEGAAgent.solve vừa chạy, Qwen nghĩ thật trên GPU', fontsize=9, color='#444444')
    if ba:
        ax.text(-1.1, 1.45, 'Bước 6: ba chế độ sau khi trả lời, trên lời giải của bộ chuẩn cho cùng câu', fontsize=9, color='#444444')
    ax.set_xlim(-1.2, 12.8); ax.set_ylim(-0.4 if ba else 1.5, 3.7); ax.axis('off'); ax.set_title(sid, fontsize=9, color='#555555')
    plt.show()
print('Đã nạp hai tác tử:', {f: f'V={TAC_TU[f].V}, R={TAC_TU[f].R}, bộ nhớ {len(TAC_TU[f].mem)} câu' for f in TAC_TU})""")
    code("""# Ô 8. Chạy tác tử trên từng câu
ITEMS = data.load_items(SIDS)
RECORDS, KET = [], []
async with httpx.AsyncClient(timeout=httpx.Timeout(3600.0, connect=60.0)) as http:
    for n, sid in enumerate(SIDS, 1):
        it, c = ITEMS[sid], CAU[sid]
        nhan = [t for t, s in TRUONG_HOP if s == sid]
        display(Markdown(f'### Câu {n}/{len(SIDS)}: {sid}' + (f'\\n\\nTrường hợp của mục 2.5a: {"; ".join(nhan)}' if nhan else '')))
        print(f'Môn {it.subject}. Đáp án chuẩn {it.ground_truth}, chỉ dùng để chấm, không gửi cho mô hình. Lời dẫn gửi kèm ảnh: {it.prompt}')
        display(Image(data=it.page_image, width=620))
        cong_cu = CongCuKaggle(LiveTools(URL, ITEMS, None, {}, PARAMS, http, RECORDS))
        bo_ke_hoach = KeHoachInRa(TAC_TU[c['nua']], sid)
        e = await ag.ViEGAAgent(bo_ke_hoach, cong_cu, exclude_self=True).solve(sid)
        dung = e.answer is not None and bool(check_answer_correctness(e.answer, it.ground_truth, is_multiple_choice=it.multiple_question))
        dd = duong_di(e)
        print(f'KẾT THÚC VÒNG LẶP: đáp án {e.answer} từ {e.source}, {"ĐÚNG" if dung else "SAI"}; đường đi: {dd}'
              f'   (nhật ký: {c["nk"]["duong"]}, đáp án {c["nk"]["answer"]} từ {c["nk"]["source"]})')
        ba = {}
        if sid in BC:
            b = BC[sid]
            print(f'6. TẦNG ĐIỀU KHIỂN, SAU KHI TRẢ LỜI, ba chế độ. Lời giải của bộ chuẩn cho câu này: Qwen trả lời {b["qwen"] or "không chốt"} sau {ng(b["qwen_tokens"])} token, {"SAI" if b["y"] else "ĐÚNG"} theo nhãn đã kiểm')
            print('   Năm công cụ, điểm cao là dễ sai, kèm phân vị trong các câu MMMU-Pro: ' + '; '.join(f'{t} {so(v)} ({pt(q)})' for t, v, q in b['cong_cu']))
            print(f'   Bộ gộp năm công cụ: p̂ = {so(b["P1"])}')
            for ten, m_, t in (('chi phí', 'chi phí', C_G), (f'k = {pt(K)}', 'ngân sách k%', K), (f'α = {pt(ALPHA)}', 'mức sai α', ALPHA)):
                q, luat = dieu_khien(sid, m_, t); ba[ten] = (q, luat)
                kv = KY_VONG.get(sid, {}).get(m_) if (C_G, K, ALPHA) == (0.10, 0.30, 0.20) else None
                print(f'   {m_:<13} {luat} -> {q}: {ket_qua_che_do(sid, q)}' + (f'   (laptop: {kv}, {"trùng" if kv == q else "KHÁC"})' if kv else ''))
        else:
            print('6. Câu này không thuộc bộ chuẩn nên không có p̂; bỏ qua ba chế độ sau khi trả lời.')
        ve_luong(sid, e, bo_ke_hoach.ke_hoach, dung, ba)
        KET.append({'Câu': sid, 'Ngân sách': e.budget, 'Bước 1-2 trùng nhật ký': e.budget == c['nk']['budget'] and bo_ke_hoach.khop_eu,
                    'Đường đi lần này': dd, 'Đường đi trong nhật ký': c['nk']['duong'], 'Token lần này': e.tokens, 'Token nhật ký': c['nk']['tokens'],
                    'Đáp án lần này': f'{e.answer} từ {e.source}, {"đúng" if dung else "sai"}', 'Đáp án nhật ký': f'{c["nk"]["answer"]} từ {c["nk"]["source"]}',
                    **{f'Bước 6, {k}': v[0] for k, v in ba.items()}})""")
    md("""## Tổng kết

Bước 1 và 2 phải trùng nhật ký vì không phụ thuộc lời giải mới. Đường đi, số token và đáp án có thể khác nhật ký vì lời giải được lấy mẫu lại. Bước 6 phải trùng notebook trên laptop.""")
    code("""# Ô 9. Bảng tổng kết và lưu lời giải
bang = pd.DataFrame(KET); display(bang.style.hide(axis='index'))
print(f"Bước 1-2 trùng nhật ký ở {int(bang['Bước 1-2 trùng nhật ký'].sum())}/{len(bang)} câu; đường đi trùng nhật ký ở "
      f"{int((bang['Đường đi lần này'] == bang['Đường đi trong nhật ký']).sum())}/{len(bang)} câu")
with open('/kaggle/working/ket_qua_tac_tu.jsonl', 'w', encoding='utf-8') as f:
    for r in RECORDS:
        f.write(json.dumps(r, ensure_ascii=False) + '\\n')
bang.to_csv('/kaggle/working/tong_ket_tac_tu.csv', index=False)
print('Đã lưu', len(RECORDS), 'lời giải đầy đủ vào /kaggle/working/ket_qua_tac_tu.jsonl và bảng vào tong_ket_tac_tu.csv')""")
    code("""# Ô 10. Tắt máy chủ
proc.terminate(); proc.wait(timeout=60); print('Đã tắt llama-server')""", gpu=True)

    KD.mkdir(parents=True, exist_ok=True)
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"o{i:02d}"
    json.dump(nb, open(KD / f"{SLUG}.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"id": f"hongminhquyn/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
               "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
               "dataset_sources": ["hongminhquyn/vmmu-fresh-bundle"], "kernel_sources": [], "competition_sources": []},
              open(KD / "kernel-metadata.json", "w", encoding="utf-8"), indent=1)
    print("tám câu:", sids)
    print("tệp nhúng:", len(files) + len(extra))
    print("đã viết", KD / f"{SLUG}.ipynb", round((KD / f"{SLUG}.ipynb").stat().st_size / 1e3), "KB")


if __name__ == "__main__":
    main()
