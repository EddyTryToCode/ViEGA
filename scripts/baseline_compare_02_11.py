"""Qwen alone, Gemini alone and the agent that routes, on exactly the same rows of docs/benchmark_02_11.md. Stored answers and stored scores only; nothing is refit. Test figures are descriptive, after the lock.
python scripts/baseline_compare_02_11.py -> results/thesis/tables/viega/baseline_compare_02_11.md
"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_benchmark_02_11 as B  # noqa: E402
from src.thesis import bench  # noqa: E402

M, P = B.M, B.P; d = M.D(); S = bench.load_split(); sp = np.array([S.get(s, "none") if d.src[i] not in ("E11", "X") else "none" for i, s in enumerate(d.sid)], dtype="<U16"); own = lambda r: float(P.wr(r)); G = B.G; KS = (.1, .3, .5)
ids = sorted(json.loads(l)["sample_id"] for f in ("p0", "p1") for l in open(R / f"results/thesis/viega/test_02_11/{f}.jsonl")); mm = np.where(sp == "test_mmmu")[0]; Zt = np.load(M.C / "scores_Test.npz"); Zv = np.load(M.C / "scores_Dry.npz"); va = np.where(sp == "val")[0]; assert len(Zv["y"]) == len(va) and (Zv["y"] == d.y[va]).all(); assert len(Zt["y"]) == len(ids) + len(mm) and (Zt["y"][len(ids):] == d.y[mm]).all()
all_t = np.array(ids + list(d.sid[mm])); all_v = d.sid[va]; part_t = np.array([S[s] for s in ids] + ["test_mmmu"] * len(mm))
def row(nm, sid, y, p):
    has = np.array([s in G for s in sid]); gw = np.array([own(G[s]) if s in G else np.nan for s in sid]); ok = has & np.isfinite(p); sid, y, p, gw = sid[ok], y[ok], p[ok], gw[ok]; g = np.unique([bench.exam(s) for s in sid], return_inverse=True)[1]; rk = np.argsort(-p); o = [f"| {nm} | {len(y)} | {1 - y.mean():.3f} | {1 - gw.mean():.3f} |"]
    for k in KS:
        r = np.zeros(len(y), bool); r[rk[:int(k * len(y))]] = True; w = np.where(r, gw, y); c, _ = bench.boot_diff(lambda i: y[i].mean() - w[i].mean(), g, 2000); o.append(f" {1 - w.mean():.3f} (+{y.mean() - w.mean():.3f} [{c[0]:+.3f}; {c[1]:+.3f}]) |")
    c, _ = bench.boot_diff(lambda i: y[i].mean() - gw[i].mean(), g, 2000); q = np.argsort(p)[:int(.5 * len(y))]; o.append(f" {y.mean() - gw.mean():+.3f} [{c[0]:+.3f}; {c[1]:+.3f}] | {1 - y[q].mean():.3f} / {1 - gw[q].mean():.3f} |"); return "".join(o)
p1v, p1t, p0t = Zv["P1"], Zt["P1"], Zt["P0"]
o = ["# Qwen một mình, Gemini một mình, tác tử chuyển câu, cùng các câu", "", "Độ chính xác. Trong ngoặc: phần hơn Qwen một mình [KTC 95% theo đề]. Câu trả lời Gemini đã lưu; không học lại gì. EXAMS-V chưa có Gemini nên không có hàng. Số Test là mô tả sau khóa.", "", "| Bộ | Câu | Qwen một mình | Gemini một mình | Chuyển 10% | Chuyển 30% | Chuyển 50% | Gemini hơn Qwen | Nửa câu tự tin nhất: Qwen / Gemini |", "|---|---|---|---|---|---|---|---|---|"]
dv = d.dom[va]
o.append(row("Val MMMU-Pro", all_v[dv == "M"], d.y[va][dv == "M"], p1v[dv == "M"])); o.append(row("Val VMMU", all_v[dv == "V"], d.y[va][dv == "V"], p1v[dv == "V"]))
m = part_t == "test_vi"; o.append(row("Test VMMU", all_t[m], Zt["y"][m], p1t[m])); m = part_t == "test_mmmu"; o.append(row("Test MMMU-Pro (phụ, tác tử không đọc lại)", all_t[m], Zt["y"][m], p0t[m]))
# Views on the same rows
tr = {i: None for i in np.where(np.isin(sp, ["train", "val"]) & (d.dom == "V"))[0]}; base = {r: P.ap.preds(r) for r in set(B.RUN[d.src[i]] for i in tr)}
def jl(p): return {json.loads(l)["sample_id"]: json.loads(l) for l in open(R / "results/thesis/runs" / p / "predictions.jsonl")}
o += ["", "## Góc nhìn trên cùng các câu (Train + Val VMMU, khám phá)", "", "| Góc nhìn | Câu | Qwen một mình | Qwen hỏi theo góc nhìn | Gemini một mình |", "|---|---|---|---|---|"]
for nm, runs in (("Chữ do người chép + hình cắt", ["E1/thinking/C1__human"]), ("Mô tả thay ảnh, Gemini viết", ["E1/thinking/C3__auto", "E3/thinking/C3__auto"]), ("Mô tả thay ảnh, người viết", ["E1/thinking/C3__human"]), ("Mô hình tự mô tả ảnh", ["E2/thinking/I5", "E3/thinking/I5"])):
    Rr = {}
    for x in runs:
        Rr.update(jl(x))
    q = [i for i in tr if d.sid[i] in Rr and d.sid[i] in G]; o.append(f"| {nm} | {len(q)} | {1 - d.y[q].mean():.3f} | {1 - np.mean([own(Rr[d.sid[i]]) for i in q]):.3f} | {1 - np.mean([own(G[d.sid[i]]) for i in q]):.3f} |")
c = [float(r.get("cost_usd") or 0) for r in G.values()]; o += ["", f"Chi phí Gemini đã ghi: trung bình {np.mean(c):.5f} đô mỗi câu, {sum(x > 0 for x in c)}/{len(c)} câu có ghi."]
t = "\n".join(o) + "\n"; (B.OUT / "baseline_compare_02_11.md").write_text(t, encoding="utf-8"); print(t)
