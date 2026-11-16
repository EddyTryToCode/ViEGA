"""Descriptive (docs/plan_khac_ho_14_11.md: "Đường AUROC theo lớp chỉ báo mô tả"): AUROC of Dò-sau at every layer for the five models,
same rows, labels, folds and probe (logistic, C = 0.001, standardised) as score_mm_14_11.py. Is the lower Dò-sau of GLM and Ministral
a matter of where we read (layer fixed at 2/3 depth before the run), or of the model?
python scripts/layers_mm_15_11.py -> results/thesis/tables/viega/layers_mm_15_11.md (+ .json)
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression as LR
from sklearn.metrics import roc_auc_score as A
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(R / "scripts"), str(R)]
import score_mm_14_11 as N  # noqa: E402

M, S, E = N.M, N.S, N.E
CHOSEN = {"4b": 24, "ins": 24, "glm": 27, "mis": 23}
NAMES = {"4b": "Qwen3-VL-4B-Thinking", "ins": "Qwen3-VL-8B-Instruct", "glm": "GLM-4.6V-Flash", "mis": "Ministral 3 8B Instruct"}
SDIR = {"4b": ["states_mm/states_m4b", "states_mm14/states_m4r"], "ins": ["states_mm/states_mins"], "glm": ["states_mm14/states_glm"], "mis": ["states_mm14/states_mis"]}


def all_layers(m, sids):
    files = {}
    for sd in SDIR[m]:
        files.update({p.stem: p for p in (N.PROBE / sd).glob("**/*.npz") if "gate" not in p.parent.name})
    X = [np.load(files[s])["H"][3].astype(np.float32) for s in sids]  # "{" position, every layer
    return np.stack(X), json.loads(str(np.load(files[sids[0]])["meta"]))["layers"]


def main():
    dev, mmr, te, Ev, Q, G0 = E.load(); fix, drop = M.keys(); G = M.gemini(); ids = [s for s in te["sid"] if s not in drop]; out, res = [], {}
    for m in ("4b", "ins", "glm", "mis"):
        if m in N.NEW:
            D = N.rows_any(m, ids, Q, fix, G)
        else:
            name, run, sdir = M.MODELS[m]; D = M.rows_new(run, sdir, ids, Q, fix, G)
        y = D["y"]; f = M.fold_of(D); X, layers = all_layers(m, list(D["sid"])); auc = []
        for li, L in enumerate(layers):
            s = np.full(len(y), np.nan)
            for k in range(5):
                tr, ts = f != k, f == k
                s[ts] = make_pipeline(StandardScaler(), LR(C=1e-3, max_iter=3000)).fit(X[tr, li], y[tr]).decision_function(X[ts, li])
            auc.append(float(A(y, s)))
        best = int(np.argmax(auc)); ch = layers.index(CHOSEN[m])
        res[m] = dict(layers=layers, auc=auc, chosen=CHOSEN[m], auc_chosen=auc[ch], best_layer=layers[best], auc_best=auc[best])
        out.append(f"| {NAMES[m]} | {len(layers)} | {CHOSEN[m]} | {auc[ch]:.3f} | {layers[best]} | {auc[best]:.3f} | {auc[best] - auc[ch]:+.3f} | {np.percentile(auc, 90):.3f} |"); print(out[-1], flush=True)
    t = "\n".join(["# Dò-sau theo lớp trên các mô hình (mô tả, 15/11)", "", "Cùng hàng, nhãn, 5 phần theo đề như mm_14_11.md; lớp chọn trước theo độ sâu 2/3. Lớp tốt nhất được chọn trên chính dữ liệu chấm, nên AUROC của nó lạc quan.", "",
                   "| Mô hình | Số lớp | Lớp chọn trước | AUROC lớp chọn | Lớp tốt nhất | AUROC lớp tốt nhất | Chênh | Phân vị 90 các lớp |", "|---|---|---|---|---|---|---|---|"] + out) + "\n"
    (S.B.OUT / "layers_mm_15_11.md").write_text(t, encoding="utf-8"); json.dump(res, open(R / "results/thesis/tables/viega/layers_mm_15_11.json", "w"), indent=1); print(t)


if __name__ == "__main__":
    main()
