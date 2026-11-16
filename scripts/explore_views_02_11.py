"""$0, Train + Val rows only. Do views add to the agent, does a past-paper bank exist, how much of the error is out of reach, does more data help."""
import sys,json,glob; sys.path[:0]=['scripts','.']
import numpy as np
import score_benchmark_02_11 as B
from src.thesis import bench
from sklearn.linear_model import LogisticRegression as LR
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
M,P=B.M,B.P; d=M.D(); S=bench.load_split(); sp=np.array([S.get(s,'none') if d.src[i] not in('E11','X') else 'none' for i,s in enumerate(d.sid)],dtype='<U16')
keep=np.where(np.isin(sp,['train','val']))[0]; y=d.y; dom=d.dom; g=d.gid; RUN=B.RUN; pr={r:P.ap.preds(r) for r in set(RUN[d.src[i]] for i in keep)}; rec={i:pr[RUN[d.src[i]]][d.sid[i]] for i in keep}; ans=lambda r:(r.get('parsed_answer') or '').strip().upper(); A=bench._rank_auc
Sc=dict(np.load(M.C/'bench_scores_val.npz')); ALL=['pre28','entropy','text','end20','self']
def jl(p): return {json.loads(l)['sample_id']:json.loads(l) for l in open(p)}
V={'text+crop (C1)':['E1/thinking/C1__human'],'text+crop+desc (C2)':['E1/thinking/C2__human'],'desc instead of image, human (C3h)':['E1/thinking/C3__human'],'desc instead of image, auto (C3a)':['E1/thinking/C3__auto','E3/thinking/C3__auto'],'self-describe (I5)':['E2/thinking/I5','E3/thinking/I5'],'rerun same input':['E1R/thinking/C0','E11/thinking/SC1']}
R={k:[jl(f'results/thesis/runs/{p}/predictions.jsonl') for p in v] for k,v in V.items()}
vm=keep[dom[keep]=='V']
def cv_add(x,name):
    rows=vm[np.isfinite(x[vm])&np.all([np.isfinite(Sc[c][vm]) for c in ALL],0)]; G=g[rows]; a=np.zeros(len(rows)); b=a.copy(); X0=np.column_stack([Sc[c][rows] for c in ALL]); X1=np.column_stack([X0,x[rows]]); yy=y[rows]; mk=lambda:make_pipeline(StandardScaler(),LR(C=1.,max_iter=3000))
    for tr,te in GroupKFold(5).split(rows,groups=np.random.default_rng(3407).permutation(G.max()+1)[G]):
        a[te]=mk().fit(X0[tr],yy[tr]).decision_function(X0[te]); b[te]=mk().fit(X1[tr],yy[tr]).decision_function(X1[te])
    c,_=bench.boot_diff(lambda i:A(yy[i],b[i])-A(yy[i],a[i]),G,1000); e=Sc['end20'][rows]; c2,_=bench.boot_diff(lambda i:A(yy[i],x[rows][i])-A(yy[i],e[i]),G,1000)
    agree=x[rows]==0; print(f"{name:38s} n={len(rows):3d} alone {A(yy,x[rows]):.3f} (Dò-sau {A(yy,e):.3f}, diff [{c2[0]:+.3f};{c2[1]:+.3f}]) | agent {A(yy,a):.3f} -> {A(yy,b):.3f} {A(yy,b)-A(yy,a):+.3f} [{c[0]:+.3f};{c[1]:+.3f}] | wrong when agree {yy[agree].mean():.3f} / flip {yy[~agree].mean() if (~agree).any() else 0:.3f}",flush=True); return rows
X={}
for k,rs in R.items():
    v=np.full(len(y),np.nan)
    for i in vm:
        for r_ in rs:
            r=r_.get(d.sid[i])
            if r is not None and ans(r) and ans(rec[i]) and r.get('reasoning_content')!=rec[i].get('reasoning_content'): v[i]=float(ans(r)!=ans(rec[i])); X.setdefault(k+'#a',{})[i]=ans(r); break
    X[k]=v; cv_add(v,k)
# all views together, count of flips
tot=np.nansum([X[k] for k in V if k not in('rerun same input',)],0); cnt=np.sum([np.isfinite(X[k]) for k in V if k!='rerun same input'],0); fl=np.where(cnt>=2,tot/np.maximum(cnt,1),np.nan); cv_add(fl,'share of views that flip (>=2 views)')
# Does the view also correct? accuracy on the rows, gold via is_correct of each run
for k in ('text+crop (C1)','desc instead of image, auto (C3a)'):
    q=[i for i in vm if np.isfinite(X[k][i])]; base=1-y[q].mean(); ok=[]
    for i in q:
        r=next(r_[d.sid[i]] for r_ in R[k] if d.sid[i] in r_); ok.append(P.data.as_bool(r['is_correct']))
    print(k,'base acc',round(float(base),3),'view acc',round(float(np.mean(ok)),3),'n',len(q))
# Bank of past papers
z=np.load(P.ap.PD/'page_siglip.npz',allow_pickle=True); ids=z['ids']; E=z['emb']/np.linalg.norm(z['emb'],axis=1,keepdims=True); part=np.array([S.get(s,'none') for s in ids]); key=np.array([s.split('_key_')[1][0] if '_key_' in s else '?' for s in ids]); ex=np.array([bench.exam(s) for s in ids]); tr=np.where(part=='train')[0]; va=np.where(part=='val')[0]; print('\nbank: siglip rows',len(ids),'train',len(tr),'val',len(va))
if len(tr) and len(va):
    Si=E[va]@E[tr].T; nn=Si.argmax(1); top=Si.max(1)
    for lo,hi in ((0,.8),(.8,.9),(.9,.95),(.95,.98),(.98,1.01)):
        m=(top>=lo)&(top<hi); print(f' cos {lo}-{hi}: n={m.sum()} same key share {float((key[va][m]==key[tr][nn[m]]).mean()) if m.any() else 0:.3f}')
# Out of reach: labelled errors the frontier model repeats
gm=np.array([ans(B.G[d.sid[i]]) if d.sid[i] in B.G else '' for i in range(len(y))]); own=np.array([ans(rec[i]) if i in rec else '' for i in range(len(y))])
for k in 'MV':
    q=keep[(dom[keep]==k)&(y[keep]==1)&(gm[keep]!='')]; same=gm[q]==own[q]; r=keep[(dom[keep]==k)&(gm[keep]!='')]; print(k,'errors',len(q),'share where Gemini gives the same wrong letter',round(float(same.mean()),3))
    s=Sc['end20']; rr=r[np.isfinite(s[r])]; ex2=rr[~((y[rr]==1)&(gm[rr]==own[rr]))]; print('  Dò-sau AUROC all',round(A(y[rr],s[rr]),3),'without shared errors',round(A(y[ex2],s[ex2]),3))
# Learning curve of the best tool: Train fractions, Val rows
tr=np.where(sp=='train')[0]; va=np.where(sp=='val')[0]; rg=np.random.default_rng(0); Xt=np.asarray(d.H[tr,4,4],np.float32); Xv=np.asarray(d.H[va,4,4],np.float32); print('\nlearning curve, Dò-sau L24, Val AUROC M/V:')
for fr in (.25,.5,.75,1.):
    o=[]
    for rep in range(1 if fr==1 else 4):
        q=rg.permutation(len(tr))[:int(fr*len(tr))]; s=make_pipeline(StandardScaler(),LR(C=.001,max_iter=3000)).fit(Xt[q],y[tr][q]).decision_function(Xv); o.append([A(y[va][dom[va]==k],s[dom[va]==k]) for k in 'MV'])
    print(' ',fr,int(fr*len(tr)),np.round(np.mean(o,0),3),flush=True)
