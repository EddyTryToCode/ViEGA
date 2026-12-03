"""Xác suất đáp án p_sau (Công thức 2.5) cho 917 câu Chấm và 697 câu Dự trữ, tính lại từ trạng thái đã lưu (bổ sung theo nhận xét 01/12/2026).
p_sau = softmax(W_out · RMSNorm(h_36)) tại dấu { , lấy xác suất của chữ cái đáp án đã chốt. h_36 là đầu ra khối 36 (trước lớp chuẩn hóa cuối),
đã lưu trong states_test/test và states_reserve ở vị trí 3. Kiểm tra: chữ cái có xác suất lớn nhất phải trùng đáp án đã chốt.
python scripts/p_sau_01_12.py -> results/thesis/viega/p_sau_01_12.json
"""
import glob
import re
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoTokenizer

R = Path(__file__).resolve().parent.parent
PD = R / "results/thesis/viega/probe"
LET = list("ABCDEFGHIJ")


def main():
    f = hf_hub_download("Qwen/Qwen3-VL-8B-Thinking", "model-00004-of-00004.safetensors")
    with safe_open(f, "pt") as s:
        W = s.get_tensor("lm_head.weight").float(); g = s.get_tensor("model.language_model.norm.weight").float()
    tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-8B-Thinking", local_files_only=True)
    ids = [tk.convert_tokens_to_ids(c) for c in LET]
    raw = {}
    for f_ in ("results/thesis/viega/test_02_11/p0.jsonl", "results/thesis/viega/test_02_11/p1.jsonl", "results/thesis/runs/E17/thinking/SC1/predictions.jsonl"):
        for l in open(R / f_):
            r = json.loads(l); raw[r["sample_id"]] = r.get("raw_output") or ""
    out, agree, n = {}, 0, 0
    for d in ("states_test/test", "states_reserve"):
        files = sorted(glob.glob(str(PD / d / "**/*.npz"), recursive=True))
        for i in range(0, len(files), 64):
            batch = files[i:i + 64]; hs, metas = [], []
            for p in batch:
                z = np.load(p); m = json.loads(str(z["meta"])); L = json.loads(m["layers"]) if isinstance(m["layers"], str) else m["layers"]
                hs.append(z["H"][3, L.index(36)].astype(np.float32)); metas.append(m)
            h = torch.tensor(np.stack(hs))
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * g
            pr = torch.softmax(h @ W.T, -1)
            for m, row in zip(metas, pr):
                dist = {c: float(row[t]) for c, t in zip(LET, ids)}
                a = (m.get("parsed_answer") or "").strip().upper()
                # token đầu tiên mà mô hình thật sự viết sau dấu {, lấy từ câu trả lời gốc
                mm = re.findall(r"\{([^{}]*)\}", raw.get(m["sid"], "")); content = mm[-1] if mm else ""
                tid = tk(content, add_special_tokens=False)["input_ids"][:1] if content else []
                p = float(row[tid[0]]) if tid else 0.0
                best = max(dist, key=dist.get); n += 1; agree += int(best == a)
                out[m["sid"]] = {"p_sau": p, "best": best, "answer": a, "first_tok": tk.decode(tid) if tid else "", "top_tok": tk.decode([int(row.argmax())]), "dist": dist}
    json.dump(out, open(R / "results/thesis/viega/p_sau_01_12.json", "w"), indent=0)
    tt = sum(v["first_tok"] == v["top_tok"] for v in out.values())
    print(f"{n} câu; token có xác suất lớn nhất trùng token đầu của đáp án đã viết: {tt}/{n} = {tt / n:.3f}; câu không đọc được đáp án: {sum(not v['first_tok'] for v in out.values())}")


if __name__ == "__main__":
    main()
