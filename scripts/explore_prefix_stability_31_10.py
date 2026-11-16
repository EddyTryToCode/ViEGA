"""Are the two best cheap signals of 31/10 stable? Development data only: repeated cross-validation, transfer between benchmarks, paired bootstrap."""
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
R = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(R / 'scripts'), str(R)]
import explore_new_signals_31_10 as E
from src.thesis import data
rows = E.load()
H = {r['sample_id'] for r in data.read_set('H')}
part = np.array(['M' if r['dom'] == 'M' else ('H' if r['sid'] in H else 'X') for r in rows]); y = np.array([r['y'] for r in rows]); n = len(y)
subj = np.array([r['subj'] for r in rows]); toks = np.array([r['toks'] for r in rows]); lg = np.log1p(toks); gem = np.array([r['gem'] for r in rows])
H0 = np.stack([r['H0'] for r in rows]); He = np.stack([r['He'] for r in rows])
lr = lambda C=1.: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
def cv(fit_pred, seeds=5):
    out = np.zeros((seeds, n))
    for sd in range(seeds):
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=sd).split(np.zeros(n), y.astype(int)):
            out[sd, va] = fit_pred(tr, va)
    return out
def rep(tag, S, base=None):
    t = [f'{tag:34s}']
    for k in 'MH':
        m = part == k
        v = [roc_auc_score(y[m], s[m]) for s in S]
        t.append(f'{k} {np.mean(v):.3f}±{np.std(v):.3f}')
        if base is not None:
            d = np.mean(S, 0); b = np.mean(base, 0); ids = np.where(m)[0]; g = np.random.default_rng(3407); ds = []
            for _ in range(1500):
                i = g.choice(ids, len(ids))
                if 0 < y[i].sum() < len(i): ds.append(roc_auc_score(y[i], d[i]) - roc_auc_score(y[i], b[i]))
            t.append(f'd {roc_auc_score(y[m], d[m]) - roc_auc_score(y[m], b[m]):+.3f}[{np.percentile(ds, 2.5):+.3f};{np.percentile(ds, 97.5):+.3f}]')
        g_ = m & ~np.isnan(gem)
        t.append(f'Gem {np.mean([roc_auc_score(gem[g_], s[g_]) for s in S]):.3f}')
    print(' | '.join(t), flush=True)
def stack_signal(tr, va, N, use_ent=True, rel=False):
    # everything inside the fold: Dò-trước inner out-of-fold on train, fitted on train for validation
    inner = np.zeros(len(tr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=99).split(np.zeros(len(tr)), y[tr].astype(int)):
        inner[b] = lr(.001).fit(H0[tr[a], 5], y[tr[a]]).predict_proba(H0[tr[b], 5])[:, 1]
    pv = lr(.001).fit(H0[tr, 5], y[tr]).predict_proba(H0[va, 5])[:, 1]
    cols = [0, 1] if not use_ent else list(range(11))
    F = FEAT[N][:, cols]
    Xa = np.column_stack([logit(inner), F[tr]]); Xb = np.column_stack([logit(pv), F[va]])
    if rel:
        pool = {d: (lg[tr][part[tr] == d].mean(), lg[tr][part[tr] == d].std()) for d in 'MHX'}
        def z(idx):
            o = np.zeros(len(idx))
            for j, i in enumerate(idx):
                m = subj[tr] == subj[i]; d = part[i]; mu = (lg[tr][m].sum() + 10 * pool[d][0]) / (m.sum() + 10); o[j] = (lg[i] - mu) / pool[d][1]
            return o
        Xa = np.column_stack([logit(inner), z(tr)]); Xb = np.column_stack([logit(pv), z(va)])
    return lr().fit(Xa, y[tr]).predict_proba(Xb)[:, 1]
FEAT = {N: np.array([E.entropy_features(r['tok'], r['piv'], len(r['tok']), N) for r in rows], float) for N in (1024, 2048, 10 ** 6)}
pre = cv(lambda tr, va: lr(.001).fit(H0[tr, 5], y[tr]).predict_proba(H0[va, 5])[:, 1]); end = cv(lambda tr, va: lr(.001).fit(He[tr, 2], y[tr]).predict_proba(He[va, 2])[:, 1])
rep('Dò-trước', pre); rep('Dò-sau', end)
for N in (1024, 2048):
    b = cv(lambda tr, va: stack_signal(tr, va, N, False)); c = cv(lambda tr, va: stack_signal(tr, va, N, True))
    rep(f'base at {N}', b); rep(f'+entropy at {N} vs base', c, b); rep(f'+entropy at {N} vs Dò-sau', c, end)
rl = cv(lambda tr, va: stack_signal(tr, va, 10 ** 6, False, True)); rep('Dò-trước+relative length vs Dò-sau', rl, end)
print('--- entropy only (no probe at all), N=1024, 2048')
for N in (1024, 2048):
    Xs = FEAT[N]; s = cv(lambda tr, va: lr().fit(Xs[tr], y[tr]).predict_proba(Xs[va])[:, 1]); rep(f'entropy features only {N}', s, pre)
print('--- transfer: train on one benchmark, score the other (entropy+Dò-trước at 1024, 2048)')
for N in (1024, 2048):
    for trn, ten in (('M', 'H'), ('H', 'M'), ('MX', 'H'), ('HX', 'M')):
        tr = np.where(np.isin(part, list(trn)))[0]; va = np.where(part == ten)[0]
        p = stack_signal(tr, va, N, True); b = stack_signal(tr, va, N, False); pv = lr(.001).fit(H0[tr, 5], y[tr]).predict_proba(H0[va, 5])[:, 1]; ev = lr(.001).fit(He[tr, 2], y[tr]).predict_proba(He[va, 2])[:, 1]
        print(f'N={N} train {trn} -> {ten}: Dò-trước {roc_auc_score(y[va], pv):.3f}, base {roc_auc_score(y[va], b):.3f}, +entropy {roc_auc_score(y[va], p):.3f}, Dò-sau {roc_auc_score(y[va], ev):.3f}')
