"""DEV only. Same pre-thinking state: how well does it predict the error of an immediate answer vs the error after ~4,700 thinking tokens?"""
import json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
R = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(R / 'scripts'), str(R)]
import analyze_probe as ap
from src.thesis import data
bb = json.load(open(ap.PD / 'bb_mmmu.json')); l1 = json.load(open(ap.PD / 'bb_L1.json'))
print('bb_L1 items', len(l1), 'keys', list(next(iter(l1.values())).keys())[:8])
LET = 'ABCDEFGHIJ'
def direct(b):
    d = b.get('dist_direct') or {}
    d = {k: v for k, v in d.items() if k in LET}
    return max(d, key=d.get) if d else None
rows = []
for dom, run, ids, B in (('MMMU', 'E4/thinking/C0', ap.ids_file('mmmu_pilot_ids.txt'), bb),
                         ('VMMU', 'E1/thinking/C0', [r['sample_id'] for r in data.read_set('H')], l1),
                         ('VMMU', 'E5/thinking/C0', [r['sample_id'] for r in data.read_set('X')], l1)):
    pr = ap.preds(run)
    for s, (H, _t, _m) in ap.load_states(ap.PD / 'states', run, ids).items():
        gt = (pr[s].get('ground_truth') or '').strip().upper()
        if s not in B or len(gt) != 1 or gt not in LET: continue
        dl = direct(B[s])
        if dl is None: continue
        rows.append((dom, H[0], float(dl != gt), float(not data.as_bool(pr[s]['is_correct'])), float(dl == (pr[s].get('parsed_answer') or '').strip().upper())))
dom = np.array([r[0] for r in rows]); yd = np.array([r[2] for r in rows]); yt = np.array([r[3] for r in rows]); same = np.array([r[4] for r in rows])
for d in ('MMMU', 'VMMU'):
    m = dom == d
    if m.sum() < 50: print(d, 'too few', m.sum()); continue
    H = np.stack([r[1] for r, k in zip(rows, m) if k])
    print(f'{d}: n={m.sum()}, direct accuracy {1 - yd[m].mean():.3f}, after thinking {1 - yt[m].mean():.3f}, thinking keeps the direct letter {same[m].mean():.3f}')
    for li, nm in ((5, 'layer 28'), (7, 'layer 36'), (2, 'layer 16')):
        res = []
        for y in (yd[m], yt[m]):
            p = np.zeros((3, m.sum()))
            for rep in range(3):
                for tr, va in StratifiedKFold(5, shuffle=True, random_state=rep).split(H[:, li], y.astype(int)):
                    p[rep, va] = make_pipeline(StandardScaler(), LogisticRegression(C=.001, max_iter=2000)).fit(H[tr, li], y[tr]).predict_proba(H[va, li])[:, 1]
            res.append(np.mean([roc_auc_score(y, p[r]) for r in range(3)]))
        print(f'  {nm}: predict DIRECT answer wrong {res[0]:.3f}; predict THINKING answer wrong {res[1]:.3f}')
