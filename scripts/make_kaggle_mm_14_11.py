"""Other-family check (docs/plan_khac_ho_14_11.md, hash in docs/plan_khac_ho_14_11.sha256), step 1: sampled traces on the 917 Chấm items.
Same prompt, same SC1 sampling and same fixed shuffled order (results/thesis/viega/mm_order_08_11.json) as docs/plan_da_mo_hinh.md.
  kernel vmmu-mm-glm     GLM-4.6V-Flash Q4_K_M (thinking)            -> E23/glm46v/SC1
  kernel vmmu-mm-gem4b   Gemma 4 12B-it Q4_K_M (no thinking)          -> E24/gemma4/SC1
                         then Qwen3-VL-4B-Thinking, the 288 items missing since 08/11 -> E20/thinking4b/SC1
Each model passes a gate on its first 30 items or stops (saves quota). Reuses the dataset hongminhquyn/vmmu-mm-bundle (same src as now).
python scripts/make_kaggle_mm_14_11.py [tags] -> kaggle_kernel_mm<tag>/   (nothing is pushed)
"""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]

base = json.load(open(ROOT / "notebooks/Thesis_Kaggle_Runner.ipynb"))
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}

M = {"glm": dict(repo="ggml-org/GLM-4.6V-Flash-GGUF", files=("GLM-4.6V-Flash-Q4_K_M.gguf", "mmproj-GLM-4.6V-Flash-Q8_0.gguf"), key="glm46v", exp="E23", parallel=4, ctx=18432, prefix="MG_", need_reason=True),
     "gem": dict(repo="unsloth/gemma-4-12b-it-GGUF", files=("gemma-4-12b-it-Q4_K_M.gguf", "mmproj-F16.gguf"), key="gemma4", exp="E24", parallel=2, ctx=10240, prefix="ME_", need_reason=False, fa="off"),
     "mis": dict(repo="unsloth/Ministral-3-8B-Instruct-2512-GGUF", files=("Ministral-3-8B-Instruct-2512-Q4_K_M.gguf", "mmproj-F16.gguf"), key="ministral", exp="E25", parallel=4, ctx=8192, prefix="MM_", need_reason=False),
     "8b": dict(repo="Qwen/Qwen3-VL-8B-Thinking-GGUF", files=("Qwen3VL-8B-Thinking-Q4_K_M.gguf", "mmproj-Qwen3VL-8B-Thinking-F16.gguf"), key="thinking", exp="E22", parallel=2, ctx=18432, prefix="SC2_", need_reason=True, name="SC2"),
     "4b": dict(repo="Qwen/Qwen3-VL-4B-Thinking-GGUF", files=("Qwen3VL-4B-Thinking-Q4_K_M.gguf", "mmproj-Qwen3VL-4B-Thinking-F16.gguf"), key="thinking4b", exp="E20", parallel=3, ctx=18432, prefix="M4R_", need_reason=True)}
# glm46v is new in the model registry: same request parameters as the Qwen thinking models
MIS_ENTRY = {"backend": "llama_thinking", "model_id": "ministral-3-8b-instruct", "params": {"temperature": 0.0, "top_p": 1.0, "top_k": 40, "seed": 3407, "max_tokens": 4096}}  # like Qwen3-VL-8B-Instruct
GLM_ENTRY = {"backend": "llama_thinking", "model_id": "glm-4.6v-flash", "params": {"temperature": 0.0, "top_p": 1.0, "top_k": 40, "seed": 3407, "max_tokens": 16384, "thinking_budget_tokens": 12000}, "fallback_thinking_budget_tokens": 15000}

CONFIG = """# ===== CONFIG: other-family check (docs/plan_khac_ho_14_11.md) =====
PARALLEL = {parallel}
KV_TYPE = 'f16'
SNAPSHOT_MIN = 10
CTX_PER_SLOT = {ctx}
DEADLINE_HOURS = 11.3
LLAMA_TAG = 'b11053'
HF_REPO = '{repo}'
MODEL_FILE, MMPROJ_FILE = '{f0}', '{f1}'
PORTS = [8080, 8081]
CHUNK = 30
"""

QUEUE = """# Fixed shuffled order (seed 2026, results/thesis/viega/mm_order_08_11.json); one sampled trace each (SC1 = T 0.6, top_p 0.95, seed 3408)
import csv, yaml
_c = yaml.safe_load(open('configs/thesis_models.yaml')); _c['models']['glm46v'] = %r; _c['models']['ministral'] = %r
yaml.safe_dump(_c, open('configs/thesis_models.yaml', 'w'), sort_keys=False, allow_unicode=True)
os.makedirs('results/thesis/sets', exist_ok=True)

def gate(run, need_reason, min_parsed=.6):
    recs = [json.loads(l) for l in open(f'results/thesis/runs/{run}/predictions.jsonl')] if os.path.exists(f'results/thesis/runs/{run}/predictions.jsonl') else []
    n = len(recs); parsed = sum(bool(r.get('parsed_answer')) for r in recs); reason = sum(bool((r.get('reasoning_content') or '').strip()) for r in recs)
    G = dict(run=run, n=n, parsed=parsed, reasoning=reason, ok=bool(n >= 20 and parsed >= min_parsed * n and (not need_reason or reason >= .8 * n)))
    print('GATE', G, flush=True); json.dump(G, open('/kaggle/working/gate_' + run.replace('/', '_') + '.json', 'w')); return G['ok']

def switch(repo, f0, f1, parallel, ctx):
    global model_path, mmproj_path, PARALLEL
    model_path = hf_hub_download(repo, f0, local_dir='/tmp/models'); mmproj_path = hf_hub_download(repo, f1, local_dir='/tmp/models')
    PARALLEL = parallel; start_servers(parallel=parallel, ctx_per_slot=ctx)

def run_model(rows, prefix, exp, key, need_reason, name_='SC1', min_parsed=.6):
    fields = list(rows[0].keys()); run = f'{exp}/{key}/{name_}'
    print(key, 'items', len(rows), flush=True)
    for c in range(0, len(rows), CHUNK):
        if remaining_s() < 900:
            print('deadline'); break
        name = f'{prefix}{c // CHUNK + 1}'
        with open(f'results/thesis/sets/{name}.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows([dict(r, set=name) for r in rows[c:c + CHUNK]])
        os.environ['THESIS_SERVER_TAG'] = f'kaggle-t4x2-{KV_TYPE}-p{PARALLEL}-{LLAMA_TAG}'
        print(f'=== {name} | {remaining_s()/3600:.1f} h left ===', flush=True)
        cli(f'run-intervention --exp {exp} --set {name} --name {name_} --model {key}'); save_outputs(verbose=False)
        if c == 0 and not gate(run, need_reason, min_parsed):
            print('gate failed: stop', key, flush=True); break
    save_outputs(verbose=False)
"""


SC19_HOURS = 11.3  # quota restored 21/11; two kernels in parallel (Kaggle allows 2 GPU sessions)


def rows_for(ids, subj):
    return [{"sample_id": s, "set": "", "subject": subj[s], "visual_type": "", "question_type": "", "baseline_correct": "", "stratum": subj[s], "inclusion_prob": ""} for s in ids]


def main():
    order = json.load(open(ROOT / "results/thesis/viega/mm_order_08_11.json")); assert len(order) == 917
    import pyarrow.parquet as pq
    t = pq.read_table(ROOT / "kaggle_bundle_mm/data/data/full_vqa-00001-of-00002.parquet", columns=["ID", "subject"]); subj = dict(zip(t.column("ID").to_pylist(), t.column("subject").to_pylist()))
    done4b = {json.loads(l)["sample_id"] for l in open(ROOT / "results/thesis/runs/E20/thinking4b/SC1/predictions.jsonl")}
    rest4b = [s for s in order if s not in done4b]; assert len(rest4b) == 917 - len(done4b), len(rest4b)
    json.dump(rest4b, open(ROOT / "results/thesis/viega/mm_rest4b_14_11.json", "w"))
    plans = {"glm": [("glm", order)], "gem4b": [("gem", order), ("4b", rest4b)], "gem": [("gem", order)], "mis": [("mis", order)], "sc2": [("8b", json.load(open(ROOT / "results/thesis/viega/sc2_rest_14_11.json")))]}  # sc2: docs/plan_sc_14_11.md  # "gem": rerun 14/11 after the gem4b servers crashed (docs/plan_khac_ho_14_11_lech.md)
    # sc19 (docs/plan_sc_19_11.md): k = 2 and 3 on all 917 Chấm items, k = 5 on the first 200 of the fixed order; done items are skipped
    def done(k):
        out = set()
        for f in (ROOT / "results/thesis/runs/E22/thinking" / f"SC{k}").glob("predictions*.jsonl"):
            out |= {json.loads(l)["sample_id"] for l in open(f)}
        return out
    d2, d3, d4, d5 = done(2), done(3), done(4), done(5); sub = order[:200]
    plans["sc19"] = [("8b", [x for x in order if x.startswith("EXAMSV") and x not in d2], "SC2"), ("8b", [x for x in order if x not in d3], "SC3"),
                     ("8b", [x for x in sub if x not in d4], "SC4"), ("8b", [x for x in sub if x not in d5], "SC5")]
    plans["sc19"] = [st for st in plans["sc19"] if st[1]]
    # 21/11: split over two parallel kernels, disjoint items, same plan. Measured 95 s per solution on 19/11, so one week covers ~850:
    # sc19a finishes k = 2 on all 917 first, then SC3 from the tail of the order; sc19b runs SC3 from the head (the 200 used for k = 5).
    plans["sc19a"] = [st for st in [("8b", [x for x in order if x.startswith("EXAMSV") and x not in d2], "SC2"),
                                    ("8b", [x for x in order[600:] if x not in d3], "SC3")] if st[1]]
    # 21/11 (docs/plan_sc_19_11_lech.md, mục 4): bỏ SC4, SC5; chỉ k = 2 và k = 3 trên đủ 917 câu
    plans["sc19b"] = [st for st in [("8b", [x for x in order[:600] if x not in d3], "SC3")] if st[1]]
    # 21/11 tối: sc19a xếp hàng hơn 3 giờ; sc19c gom mọi câu SC3 còn thiếu vào một kernel mới
    plans["sc19c"] = [st for st in [("8b", [x for x in order if x not in d3], "SC3")] if st[1]]
    for tag, steps in plans.items():
        if len(sys.argv) > 1 and tag not in sys.argv[1:]:
            continue
        first = M[steps[0][0]]
        cfg = CONFIG.replace("DEADLINE_HOURS = 11.3", "DEADLINE_HOURS = 6.0") if tag == "sc2" else CONFIG
        if tag.startswith("sc19"):
            cfg = CONFIG.replace("DEADLINE_HOURS = 11.3", f"DEADLINE_HOURS = {SC19_HOURS}")
        cfg = cfg.format(parallel=first["parallel"], ctx=first["ctx"], repo=first["repo"], f0=first["files"][0], f1=first["files"][1])
        q = QUEUE % (GLM_ENTRY, MIS_ENTRY)
        for i, st in enumerate(steps):
            m, ids = st[0], st[1]; s = M[m]; name = st[2] if len(st) > 2 else s.get("name", "SC1"); prefix = f"{name}_" if len(st) > 2 else s["prefix"]
            if i > 0 and m != steps[i - 1][0]:
                q += f"\nswitch({s['repo']!r}, {s['files'][0]!r}, {s['files'][1]!r}, {s['parallel']}, {s['ctx']})"
            q += f"\nrun_model({rows_for(ids, subj)!r}, {prefix!r}, {s['exp']!r}, {s['key']!r}, {s['need_reason']}, {name!r}, {.6 if name == 'SC1' else .8})"
        title = f"vmmu-mm-{tag}"; KD = ROOT / f"kaggle_kernel_mm{tag}"; KD.mkdir(exist_ok=True)
        body = [copy.deepcopy(base["cells"][i]) for i in range(2, 12)]
        if first.get("fa") == "off":  # Gemma: big micro-batch for its non-causal image tokens; flash attention on (off pads the V cache -> OOM), 2 slots
            for c in body:
                c["source"] = "".join(c["source"]).replace("'-fa', 'on'", "'-fa', 'on', '-b', '4096', '-ub', '4096'")  # Gemma 4 image tokens use non-causal attention: llama.cpp needs n_ubatch >= image tokens (crash 14/11; Modal 02/11 used 4096)
        cells = [md(f"# Other-family check ({tag}) on the 917 Chấm items (docs/plan_khac_ho_14_11.md)"), code(cfg)] + body + [md("## Queue"), code(q)]
        json.dump({"cells": cells, "metadata": base["metadata"], "nbformat": 4, "nbformat_minor": 5}, open(KD / f"{title}.ipynb", "w"), ensure_ascii=False, indent=1)
        json.dump({"id": f"hongminhquyn/{title}", "title": title, "code_file": f"{title}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
                   "machine_shape": "NvidiaTeslaT4", "dataset_sources": ["hongminhquyn/vmmu-mm-bundle"], "kernel_sources": [], "competition_sources": []}, open(KD / "kernel-metadata.json", "w"), indent=1)
        print(title, [(st[0], len(st[1])) + tuple(st[2:]) for st in steps])


if __name__ == "__main__":
    main()
