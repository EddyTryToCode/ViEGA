"""Planning-only checks, DEV data ONLY: never loads the 1,330 held-out MMMU-Pro items, VMMU T, or the locked half of unused VMMU."""
import hashlib, json, sys, glob
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
R = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(R / 'scripts'), str(R)]
import analyze_probe as ap
import analyze_vmmu_pre as vp
from src.thesis import data, paths
LAYERS = [6, 12, 16, 20, 24, 28, 32, 36]
pilot = ap.ids_file('mmmu_pilot_ids.txt'); held = set(ap.ids_file('mmmu_heldout_ids.txt'))
T = {r['sample_id'] for r in data.read_set('T')}
assert not (set(pilot) & held)
wrong = lambda pr, s: float(not data.as_bool(pr[s]['is_correct']))
rows = []  # (domain, sid, y, H_pre[8,d], H_end[8,d] or None)
def add(dom, run, ids, sub='states'):
    pr = ap.preds(run); st = ap.load_states(ap.PD / sub, run, ids)
    for s, (H, tok, m) in st.items():
        assert s not in T and s not in held
        rows.append((dom, s, wrong(pr, s), H[0], H[4]))
add('M', 'E4/thinking/C0', pilot)
hset = [r['sample_id'] for r in data.read_set('H')]; xset = [r['sample_id'] for r in data.read_set('X')]
add('V', 'E1/thinking/C0', hset); add('V', 'E5/thinking/C0', xset)
n_core = len(rows)
print('core', n_core, 'wrong', np.mean([r[2] for r in rows]))
# extended pre-only pool: F not in H/X/T and DEVX half of unused VMMU (sha256 of id even)
seen = {r[1] for r in rows}
fset = [r['sample_id'] for r in data.read_set('F') if r['sample_id'] not in seen | T]
add('V', 'E1F/thinking/C0', fset)
base = vp.jl(paths.BASELINE_THINKING_PREDICTIONS); excl = vp.gt_excluded()
used = set()
for k in 'HXTF': used |= {r['sample_id'] for r in data.read_set(k)}
nx = 0
for s in base:
    if s in used or s in excl or base[s].get('backend') != 'llama.cpp': continue
    if int(hashlib.sha256(s.encode()).hexdigest(), 16) % 2: continue   # odd = locked half, not opened here
    f = ap.PD / 'states_vmmu_pre' / 'BASE__thinking__C0' / f'{s}.npz'
    if f.exists():
        rows.append(('V', s, wrong(base, s), np.load(f)['H'][0].astype(np.float32), None)); nx += 1
print('extended pre pool', len(rows), 'DEVX', nx, 'wrong', np.mean([r[2] for r in rows]))
dom = np.array([r[0] for r in rows]); y = np.array([r[2] for r in rows])
def curve(X, y, dom, sizes, reps=2):
    out = {}
    for rep in range(reps):
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, y.astype(int)):
            rng = np.random.default_rng(rep)
            for n in sizes:
                if n > len(tr): continue
                sub = rng.choice(tr, n, replace=False)
                m = make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=2000)).fit(X[sub], y[sub])
                p = m.predict_proba(X[va])[:, 1]
                for d in 'MV':
                    k = va[dom[va] == d]; pd = p[dom[va] == d]
                    if len(k) > 20 and 0 < y[k].sum() < len(k):
                        out.setdefault((n, d), []).append(roc_auc_score(y[k], pd))
    return {k: (round(float(np.mean(v)), 3), round(float(np.std(v)), 3)) for k, v in sorted(out.items())}
print('--- Dò-trước (layer 28, pre), core 1160')
Xp = np.stack([r[3][5] for r in rows[:n_core]]); print(curve(Xp, y[:n_core], dom[:n_core], [100, 200, 400, 600, 928]))
print('--- Dò-sau (layer 16, end), core 1160')
Xe = np.stack([r[4][2] for r in rows[:n_core]]); print(curve(Xe, y[:n_core], dom[:n_core], [100, 200, 400, 600, 928]))
print('--- Dò-trước, extended pool')
Xa = np.stack([r[3][5] for r in rows]); print(curve(Xa, y, dom, [100, 400, 928, 1400, 1800]))
# 4B vs 8B on pilot only (black-box letters stored in bb_mmmu/lp_4b)
bb = json.load(open(ap.PD / 'bb_mmmu.json')); lp = json.load(open(ap.PD / 'lp_4b.json'))
e8 = ap.preds('E8/thinking4b/C0'); e4 = ap.preds('E4/thinking/C0')
ids = [s for s in pilot if s in e8 and s in bb and s in lp]
y8 = np.array([wrong(e4, s) for s in ids])
pa = lambda r: (r.get('parsed_answer') or '').strip()
dis = np.array([float(pa(e8[s]) != pa(e4[s])) for s in ids])
print('pilot', len(ids), '8B wrong', y8.mean(), 'disagree 4B-8B rate', dis.mean(), 'AUROC disagree', round(roc_auc_score(y8, dis), 3),
      'P(8B wrong|disagree)', round(y8[dis == 1].mean(), 3), 'P(8B wrong|agree)', round(y8[dis == 0].mean(), 3))
d4 = np.array([1 - lp[s]['p_direct'] for s in ids]); d8 = np.array([1 - bb[s]['p_direct'] for s in ids]); a8 = np.array([1 - bb[s]['p_after'] for s in ids])
print('AUROC 1-p_direct 8B', round(roc_auc_score(y8, d8), 3), '4B', round(roc_auc_score(y8, d4), 3), '1-p_after 8B', round(roc_auc_score(y8, a8), 3))
print('bb keys', list(bb[ids[0]].keys()))
