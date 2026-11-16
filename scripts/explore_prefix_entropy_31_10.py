import sys, json, re
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
R = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(R / 'scripts'), str(R)]
import explore_new_signals_31_10 as E
import analyze_probe as ap
from src.thesis import data
rows = E.load()
sidsH = {r['sample_id'] for r in data.read_set('H')}
dom = np.array([r['dom'] for r in rows]); y = np.array([r['y'] for r in rows]); subj = np.array([r['subj'] for r in rows]); n = len(y)
part = np.array(['M' if r['dom'] == 'M' else ('H' if r['sid'] in sidsH else 'X') for r in rows])
toks = np.array([r['toks'] for r in rows]); lg = np.log1p(toks)
print('parts', {k: (int((part == k).sum()), round(float(y[part == k].mean()), 3), round(float(np.median(toks[part == k]))), round(float((toks[part == k] >= 11900).mean()), 3)) for k in 'MHX'})
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(n), y.astype(int)))
def oof(X, C=1.):
    p = np.zeros(n)
    for tr, va in folds:
        p[va] = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return p
def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))
def show(name, s):
    print(f'{name:48s}', ' '.join(f'{k} {roc_auc_score(y[part == k], s[part == k]):.3f}' for k in 'MHX'))
H0 = np.stack([r['H0'] for r in rows]); He = np.stack([r['He'] for r in rows])
pre = oof(H0[:, 5], .001); end = oof(He[:, 2], .001)
show('Dò-trước', pre); show('Dò-sau', end); show('length', lg)
# length relative to the subject mean, statistics from the training folds only, shrunk toward the dataset mean
z = np.zeros(n)
for tr, va in folds:
    for i in va:
        m = (subj[tr] == subj[i]); pool = lg[tr][dom[tr] == dom[i]]
        k = 10.0
        mu = (lg[tr][m].sum() + k * pool.mean()) / (m.sum() + k)
        z[i] = (lg[i] - mu) / pool.std()
show('length relative to subject (fold stats)', z)
show('Dò-trước + relative length', oof(np.column_stack([logit(pre), z])))
show('Dò-sau + relative length', oof(np.column_stack([logit(end), z])))
print('--- prefix entropy curve: base (Dò-trước, finished, tokens) vs + entropy features')
names = ['finished', 'log tokens', 'mean H', 'top10% H', 'mean NLL', 'H at pivots', 'pivots/100', 'share H>1', 'H slope', 'leap', 'top10% NLL']
for N in (256, 512, 1024, 2048, 4096, 8192, 10**6):
    F = np.array([E.entropy_features(r['tok'], r['piv'], len(r['tok']), N) for r in rows], float)
    b = oof(np.column_stack([logit(pre), F[:, 0], F[:, 1]])); c = oof(np.column_stack([logit(pre), F]))
    used = np.minimum(toks, N).mean()
    print(f'N={N:>7} mean tokens used {used:6.0f}  base', ' '.join(f'{k} {roc_auc_score(y[part == k], b[part == k]):.3f}' for k in 'MHX'), ' +entropy', ' '.join(f'{k} {roc_auc_score(y[part == k], c[part == k]):.3f}' for k in 'MHX'), f' still running M {(toks[part == "M"] > N).mean():.2f} H {(toks[part == "H"] > N).mean():.2f} X {(toks[part == "X"] > N).mean():.2f}')
    if N == 1024:
        for tag, mk in (('MMMU only', part == 'M'), ('VMMU only', part != 'M')):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=3000)).fit(F[mk], y[mk])
            print('  coef', tag, {a: round(float(c_), 2) for a, c_ in zip(names, m[-1].coef_[0])})
        print('  single-feature AUROC M/H/X')
        for j, a in enumerate(names):
            print('   ', a, ' '.join(f'{roc_auc_score(y[part == k], F[part == k, j]):.3f}' for k in 'MHX'))
# second runs on development items: H only
print('--- second runs on VMMU H (development)')
e1 = ap.preds('E1/thinking/C0'); pa = lambda r: (r.get('parsed_answer') or '').strip().upper()
for nm, run in (('E1R rerun', 'E1R/thinking/C0'), ('E7 English instruction', 'E7/thinking/EN')):
    pr = ap.preds(run); ids = [s for s in e1 if s in pr and s in sidsH]
    yy = np.array([E.wr(e1, s) for s in ids]); d = np.array([float(pa(e1[s]) != pa(pr[s])) for s in ids])
    print(f'{nm}: n={len(ids)} differ {d.mean():.3f} AUROC {roc_auc_score(yy, d) if 0 < d.mean() < 1 else float("nan"):.3f} P(wrong|differ) {yy[d == 1].mean() if d.any() else float("nan"):.3f} P(wrong|same) {yy[d == 0].mean():.3f}; temp {json.dumps(pr[ids[0]].get("params"))}')
    i = {r['sid']: k for k, r in enumerate(rows)}; idx = [i[s] for s in ids if s in i]
    e = end[idx]; yy2 = y[idx]; dd = np.array([d[ids.index(rows[k]['sid'])] for k in idx]); hi = e >= np.median(e)
    for a in (0, 1):
        for b in (0, 1):
            m = (hi == bool(a)) & (dd == b)
            if m.sum(): print(f'   Dò-sau {"high" if a else "low"}, runs {"differ" if b else "same"}: n={m.sum()} P(wrong)={yy2[m].mean():.3f}')
