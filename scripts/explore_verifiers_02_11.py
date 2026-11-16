"""$0 checks, Train + Val rows only. Test is never loaded here."""
import sys,json,re,glob,os,collections,math; sys.path[:0]=['scripts','.']
import numpy as np
import score_benchmark_02_11 as B
from src.thesis import bench
from sklearn.linear_model import LogisticRegression as LR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
M,P=B.M,B.P; d=M.D(); S=bench.load_split(); sp=np.array([S.get(s,'none') if d.src[i] not in('E11','X') else 'none' for i,s in enumerate(d.sid)],dtype='<U16')
keep=np.where(np.isin(sp,['train','val']))[0]; y=d.y; dom=d.dom; RUN=B.RUN; pr={r:P.ap.preds(r) for r in set(RUN[d.src[i]] for i in keep)}; rec={i:pr[RUN[d.src[i]]][d.sid[i]] for i in keep}
Sc=dict(np.load(M.C/'bench_scores_val.npz')); ALL=['pre28','entropy','text','end20','self']; A=lambda t,s:bench._rank_auc(t,s)
def line(nm,s,rows):
    o=[]
    for k in ('M','V'):
        q=rows[(dom[rows]==k)&np.isfinite(s[rows])]
        o.append(f"{k} n={len(q)} {A(y[q],s[q]):.3f}" if len(q)>=25 and 0<y[q].sum()<len(q) and np.std(s[q])>0 else f"{k} n={len(q)} -")
    print(f"{nm:44s}"," | ".join(o),flush=True)
def addon(nm,s):
    Z=dict(Sc); Z['x']=s; rows=np.isfinite(s)&np.all([np.isfinite(Z[c]) for c in ALL],0); tr,va=np.where(rows&(sp=='train'))[0],np.where(rows&(sp=='val'))[0]
    if len(va)<40 or len(tr)<60: print(f"   add-on {nm}: too few, train {len(tr)} val {len(va)}"); return
    h=lambda cols:make_pipeline(StandardScaler(),LR(C=1.,max_iter=3000)).fit(np.column_stack([Z[c] for c in cols])[tr],y[tr]).predict_proba(np.column_stack([Z[c] for c in cols])[va])[:,1]
    a,b=h(ALL),h(ALL+['x']); c,_=bench.boot_diff(lambda i:A(y[va][i],b[i])-A(y[va][i],a[i]),d.gid[va],800)
    print(f"   add-on {nm}: Val {len(va)} (train {len(tr)}) agent {A(y[va],a):.3f} -> {A(y[va],b):.3f} diff {A(y[va],b)-A(y[va],a):+.3f} [{c[0]:+.3f};{c[1]:+.3f}]",flush=True)
# 1. Arithmetic checker
def num(t):
    t=t.strip()
    if ',' in t and '.' not in t:
        t=t.replace(',','') if re.fullmatch(r'\d{1,3}(,\d{3})+',t) else t.replace(',','.')
    else: t=t.replace(',','')
    return t
NUM=r'\d+(?:[.,]\d+)*'
EQ=re.compile(rf'((?:\(?\s*{NUM}\s*\)?\s*[-+*/×·÷]\s*)+\(?\s*{NUM}\s*\)?)\s*(?:=|≈)\s*(-?{NUM})')
def norm(t):
    for a,b in ((r'\times','×'),(r'\cdot','×'),(r'\div','/'),(r'\approx','≈'),('$',''),(r'\,',''),(r'\left',''),(r'\right',''),('−','-'),('–','-')): t=t.replace(a,b)
    return re.sub(r'\\d?frac\{([^{}]+)\}\{([^{}]+)\}',r'(\1)/(\2)',t)
def check(t):
    n=w=0; lw=-1; t=norm(t)
    for m in EQ.finditer(t):
        try:
            e=re.sub(NUM,lambda x:num(x.group()),m[1]).replace('×','*').replace('·','*').replace('÷','/'); v=eval(e,{'__builtins__':{}}); c=float(num(m[2].lstrip('-')))*(-1 if m[2].startswith('-') else 1)
        except Exception: continue
        n+=1
        if abs(v-c)>max(.02*abs(c),.51*10**(-len(m[2].split('.')[-1]) if '.' in m[2] else 0)): w+=1; lw=m.end()/max(1,len(t))
    return n,w,lw
tx={i:(rec[i].get('reasoning_content') or '') for i in keep}; nq=np.full(len(y),np.nan); nw=nq.copy(); lw=nq.copy()
for i in keep: nq[i],nw[i],lw[i]=check(tx[i])
print('arith: items with >=1 equation M/V',[(round(float((nq[keep][dom[keep]==k]>0).mean()),3)) for k in 'MV'],'mean eq',round(float(np.nanmean(nq)),1),'items with wrong eq',int((nw[keep]>0).sum()),'of',len(keep))
for k in 'MV':
    q=keep[dom[keep]==k]; print(' ',k,'error rate: wrong-eq items',round(float(y[q][nw[q]>0].mean()),3),'n',int((nw[q]>0).sum()),'| none-wrong with eq',round(float(y[q][(nw[q]==0)&(nq[q]>0)].mean()),3),'n',int(((nw[q]==0)&(nq[q]>0)).sum()),'| no eq',round(float(y[q][nq[q]==0].mean()),3),'n',int((nq[q]==0).sum()))
ar=np.where(nq>0,nw/np.maximum(nq,1),0.); line('arithmetic: share of wrong equations',ar,keep); line('arithmetic: any wrong',(nw>0).astype(float),keep); addon('arith share',np.where(np.isin(sp,['train','val']),ar,np.nan))
# 2. Paired runs: disagreement with the base answer
ans=lambda r:(r.get('parsed_answer') or '').strip().upper()
print('\npaired runs: AUROC of disagreement, within rows that have the run')
for p in sorted(glob.glob('results/thesis/runs/E[0-9]*/*/*/predictions.jsonl')):
    name=p.split('runs/')[1].rsplit('/',1)[0]; Rr={json.loads(l)['sample_id']:json.loads(l) for l in open(p)}; v=np.full(len(y),np.nan); same=0
    for i in keep:
        r=Rr.get(d.sid[i])
        if r is not None and ans(r) and ans(rec[i]) and r.get('sample_id') and not (name.startswith(RUN[d.src[i]])) : v[i]=float(ans(r)!=ans(rec[i]))
    if np.isfinite(v).sum()<40: continue
    line(name,v,keep); print('   disagree rate',round(float(np.nanmean(v)),3),end=''); addon(name,v)
