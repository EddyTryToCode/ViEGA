"""Labels and answer letters only. Deployable agreement signals vs the same run's error, on held-out item ids; no probe scored, no method chosen."""
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
R = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(R / 'scripts'), str(R)]
import analyze_probe as ap
from src.thesis import data
wr = lambda pr, s: float(not data.as_bool(pr[s]['is_correct']))
pa = lambda r: (r.get('parsed_answer') or '').strip().upper()
e4, e11 = ap.preds('E4/thinking/C0'), ap.preds('E11/thinking/SC1'); held = ap.ids_file('mmmu_heldout_ids.txt')
i = [s for s in held if s in e11]; y = np.array([wr(e4, s) for s in i]); d = np.array([float(pa(e4[s]) != pa(e11[s])) for s in i])
print(f'E4 vs E11, {len(i)} items: answers differ {d.mean():.3f}; AUROC(differ -> greedy wrong) {roc_auc_score(y, d):.3f}; P(wrong|differ) {y[d==1].mean():.3f}; P(wrong|same) {y[d==0].mean():.3f}')
tok = np.array([e11[s]['completion_tokens'] for s in i], float); print('mean tokens of second run', tok.mean())
runs = [ap.preds(f'E9/thinking/SC{k}') for k in range(1, 5)]
ids = [s for s in runs[1] if all(s in r for r in runs)]
ys, ent, dist = [], [], []
for s in ids:
    a = [pa(r[s]) for r in runs]
    for j in range(4):
        o = a[:j] + a[j+1:]
        ys.append(wr(runs[j], s)); dist.append(1 - np.mean([x == a[j] for x in o])); ent.append(len(set(o)))
print(f'E9, {len(ids)} items x 4 runs: share of other 3 runs disagreeing with this run, AUROC {roc_auc_score(ys, dist):.3f}; distinct answers among the other 3 AUROC {roc_auc_score(ys, ent):.3f}')
for n in (1, 2):
    v = []
    for s in ids:
        a = [pa(r[s]) for r in runs]
        for j in range(4):
            o = [a[(j + k + 1) % 4] for k in range(n)]
            v.append(1 - np.mean([x == a[j] for x in o]))
    print(f'  with {n} extra run(s): AUROC {roc_auc_score(ys, v):.3f}')
