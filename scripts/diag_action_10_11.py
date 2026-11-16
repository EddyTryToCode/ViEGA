"""Action-oriented diagnosis (exploratory, 10/11): every item of benchmark 1.0 (VMMU 417 + EXAMS-V 1,195, Qwen3-VL-8B-Thinking) is put in the group
of the action that resolves it, and the saved agent-1.0 risk (final_bench_v1_0_scores.npz, learned on Học + Chọn) is read per group.
Groups: model right / key wrong (blind audit, model actually right) / [random: a second same-prompt sample is right] / Gemini right -> check / Gemini also wrong -> abstain.
python scripts/diag_action_10_11.py [second_sample_predictions.jsonl] -> results/thesis/tables/viega/diag_action_10_11.md (+ .json)
"""
import json
import warnings
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R)]
from src.thesis import bench  # noqa: E402

NB = 4000
warnings.filterwarnings("ignore")
nz = lambda a: re.sub(r"[^A-Za-z0-9.,\-]", "", str(a or "")).upper()  # noqa: E731


def boot(fn, groups, rng):
    g = np.unique(groups, return_inverse=True)[1]; idx = [np.where(g == k)[0] for k in range(g.max() + 1)]; v = []
    for _ in range(NB):
        pick = np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))])
        try:
            x = fn(pick)
        except ValueError:
            continue
        if np.isfinite(x):
            v.append(x)
    return np.percentile(v, [2.5, 97.5])


def main(second=None):
    z = np.load(R / "results/thesis/viega/final_bench_v1_0_scores.npz", allow_pickle=True); rng = np.random.default_rng(2026)
    a = json.load(open(R / "results/thesis/viega/label_audit_v1_0.json"))
    key_wrong = {o["sid"] for o in a["vmmu"] + a["examsv"] if o["ket_luan"] == "ĐÁP ÁN CHUẨN SAI" and o["tu_tin"] in ("HIGH", "MEDIUM")}
    first = {}
    for p in ("results/thesis/viega/test_02_11/p0.jsonl", "results/thesis/viega/test_02_11/p1.jsonl"):
        first.update({json.loads(l)["sample_id"]: json.loads(l) for l in open(R / p)})
    sec = {json.loads(l)["sample_id"]: json.loads(l) for l in open(second)} if second else {}
    names = {"right": "Mô hình đúng", "key": "Đáp án chuẩn sai (mô hình thực ra đúng)", "rand": "Sai, giải lại thì đúng → giải lại", "check": "Sai, Gemini đúng → gửi kiểm", "abstain": "Sai, Gemini cũng sai → từ chối"}
    out, res = ["# Chẩn đoán theo hành động (khám phá, 10/11): tác tử 1.0 trên bộ chuẩn 1.0, Qwen3-VL-8B-Thinking", "",
                "Rủi ro = điểm P1 của tác tử 1.0 đã lưu (học trên Học + Chọn). Cột \"30% rủi ro nhất\": tỉ lệ câu của nhóm nằm trong 30% câu tác tử cho là rủi ro nhất của bộ đó.", ""], {}
    for st in ("VMMU", "EXAMS-V"):
        m = z["set"] == st; sid = z["sid"][m]; y = z["y"][m]; gw = z["gw"][m]; P = z["P1"][m]; r = rankdata(P) / len(P)
        grp = np.array([bench.exam(s) if st == "VMMU" else s for s in sid])
        has2 = np.array([s in sec for s in sid]); rand = np.array([s in sec and nz(sec[s].get("parsed_answer")) == nz(sec[s].get("ground_truth")) for s in sid])  # second sample right (key-wrong items are excluded below)
        cat = np.where(np.isin(sid, list(key_wrong)), "key", np.where(y == 0, "right", np.where(gw == 0, "check", "abstain")))
        out += [f"## {st} ({len(y)} câu)", "", "| Nhóm | Câu | Trung vị hạng rủi ro | 30% rủi ro nhất |", "|---|---|---|---|"]; res[st] = {}
        for c in ("right", "key", "check", "abstain"):
            q = cat == c
            if q.sum():
                res[st][c] = dict(n=int(q.sum()), med=float(np.median(r[q])), top30=float(np.mean(r[q] >= .7)))
                out.append(f"| {names[c]} | {q.sum()} | {np.median(r[q]):.2f} | {np.mean(r[q] >= .7):.0%} |")
        def auc_pair(c):
            q = np.where((cat == c) | (cat == "right"))[0]; f = lambda i: A(cat[q][i] == c, P[q][i])  # noqa: E731
            return f(np.arange(len(q))), boot(f, grp[q], rng)
        off = np.where(cat != "right")[0]; fk = lambda i: A(cat[off][i] == "key", -P[off][i])  # noqa: E731
        res[st]["auc_check"], res[st]["auc_abstain"] = auc_pair("check"), auc_pair("abstain")
        res[st]["auc_key"] = (fk(np.arange(len(off))), boot(fk, grp[off], rng)) if (cat == "key").sum() >= 5 else None
        out += ["", f"- AUROC tác tử, sai mà Gemini sửa được so với đúng: {res[st]['auc_check'][0]:.3f} [{res[st]['auc_check'][1][0]:.3f}; {res[st]['auc_check'][1][1]:.3f}]",
                f"- AUROC tác tử, sai mà Gemini cũng sai so với đúng: {res[st]['auc_abstain'][0]:.3f} [{res[st]['auc_abstain'][1][0]:.3f}; {res[st]['auc_abstain'][1][1]:.3f}]"]
        if res[st]["auc_key"]:
            k = res[st]["auc_key"]; out.append(f"- Trong các câu đáp án gốc chấm sai ({len(off)}), rủi ro THẤP nhận ra câu đáp án chuẩn sai: AUROC {k[0]:.3f} [{k[1][0]:.3f}; {k[1][1]:.3f}] ({(cat == 'key').sum()} câu đáp án chuẩn sai)")
        if has2.sum():
            q = has2 & (cat != "key") & (y == 1); rq = rand & q
            out.append(f"- Có lời giải thứ hai cùng câu lệnh: {has2.sum()} câu; trong {q.sum()} câu sai thật, {rq.sum()} câu giải lại thì đúng; 30% rủi ro nhất: {np.mean(r[rq] >= .7):.0%} (giải lại đúng) so với {np.mean(r[q & ~rq] >= .7):.0%} (giải lại vẫn sai)" if q.sum() else "")
            res[st]["rand"] = dict(n2=int(has2.sum()), wrong=int(q.sum()), changed=int(rq.sum()))
        out.append("")
    t = "\n".join(out) + "\n"; (R / "results/thesis/tables/viega/diag_action_10_11.md").write_text(t, encoding="utf-8")
    json.dump(res, open(R / "results/thesis/tables/viega/diag_action_10_11.json", "w"), default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x), indent=1); print(t)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
