"""Planning-only, DEV core (pilot + H + X) only: cheap signals that need no GPU. Out-of-fold, 5-fold repeated twice."""
import json, re, sys
from collections import Counter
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
HES = re.compile(r"\b(wait|hmm|actually|however|let me (re)?check|re-?check|on second thought|maybe|alternatively|but)\b|khoan|chờ đã|tuy nhiên|nhưng mà|kiểm tra lại", re.I)
CAND = re.compile(r"(?:answer|option|choice|đáp án|phương án|chọn)\s*(?:is|là|:)?\s*\*{0,2}\{?\(?([A-J])\b")
def textf(t, tok):
    w = t.split(); n = max(len(w), 1)
    tri = [' '.join(w[i:i + 3]) for i in range(0, max(len(w) - 2, 0))]
    rep = 1 - len(set(tri)) / max(len(tri), 1)
    cands = CAND.findall(t); sw = sum(a != b for a, b in zip(cands, cands[1:]))
    tail = t[int(.8 * len(t)):]
    return [np.log1p(tok), len(HES.findall(t)) / n * 100, len(HES.findall(tail)) / max(len(tail.split()), 1) * 100, rep, len(cands) / n * 100,
            sw, len(set(cands)), float(bool(cands)), float(tok >= 11900)]
rows = []
pilot = ap.ids_file('mmmu_pilot_ids.txt')
for dom, run, ids in (('M', 'E4/thinking/C0', pilot), ('V', 'E1/thinking/C0', [r['sample_id'] for r in data.read_set('H')]), ('V', 'E5/thinking/C0', [r['sample_id'] for r in data.read_set('X')])):
    pr = ap.preds(run); st = ap.load_states(ap.PD / 'states', run, ids)
    for s, (H, tok, m) in st.items():
        r = pr[s]; t = r.get('reasoning_content') or ''
        cos = []
        for pos in (0, 4):
            h = H[pos]; h = h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-9)
            cos += [1 - float(h[i] @ h[i + 1]) for i in range(7)]
        rows.append((dom, float(not data.as_bool(r['is_correct'])), H[0][5], H[4][2], textf(t, float(r.get('completion_tokens') or 0)), cos, tok))
dom = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); print(len(rows), 'empty reasoning', sum(r[4][0] == 0 for r in rows))
XP = np.stack([r[2] for r in rows]); XE = np.stack([r[3] for r in rows]); XT = np.array([r[4] for r in rows], float); XC = np.array([r[5] for r in rows], float)
Xd = np.array([[np.nanmin(pd) if len(pd) else 0] for pd in [(-r[6][:, 0]) for r in rows]], float)
def oof(fit, reps=2):
    out = np.zeros((reps, len(y)))
    for rep in range(reps):
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=rep).split(XP, y.astype(int)):
            out[rep, va] = fit(tr, va)
    return out
lr = lambda X, C: (lambda tr, va: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1])
def rep(name, s):
    a = {d: np.mean([roc_auc_score(y[dom == d], s[i][dom == d]) for i in range(len(s))]) for d in 'MV'}
    print(f"{name:42s} MMMU {a['M']:.3f}  VMMU {a['V']:.3f}")
sp = oof(lr(XP, .001)); se = oof(lr(XE, .001)); st_ = oof(lr(XT, 1.)); sc = oof(lr(XC, 1.))
rep('Dò-trước (layer 28)', sp); rep('Dò-sau (layer 16)', se); rep('trace-text features only', st_); rep('layer transitions (pre+end)', sc)
sl = np.array([[XT[:, 0]] * 1])[0]; rep('thinking length only', np.vstack([XT[:, 0]] * 2))
for k, i in (('hesitation/100w', 1), ('hesitation tail', 2), ('3-gram repetition', 3), ('candidate switches', 5), ('distinct candidates', 6)):
    rep('  ' + k, np.vstack([XT[:, i]] * 2))
def stack(*ss, C=1.):
    out = []
    for r_ in range(ss[0].shape[0]):
        Z = np.column_stack([np.log(np.clip(s[r_], 1e-4, 1 - 1e-4) / (1 - np.clip(s[r_], 1e-4, 1 - 1e-4))) for s in ss])
        o = np.zeros(len(y))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=100 + r_).split(Z, y.astype(int)):
            o[va] = LogisticRegression(C=C, max_iter=2000).fit(Z[tr], y[tr]).predict_proba(Z[va])[:, 1]
        out.append(o)
    return np.array(out)
rep('stack Dò-sau + trace-text', stack(se, st_)); rep('stack Dò-sau + transitions', stack(se, sc)); rep('stack Dò-trước + transitions(pre only)', stack(sp, oof(lr(XC[:, :7], 1.))))
