"""Exploratory, after the lock: a small graded sample on the new exam set to repair the risk threshold. Stored scores only."""
import sys,json; sys.path[:0]=['scripts','.']
import numpy as np
from scipy.stats import beta
from src.thesis import bench
Z=np.load('results/thesis/viega/cache_02_11/scores_Test.npz'); S=bench.load_split(); ids=sorted(json.loads(l)['sample_id'] for s in (0,1) for l in open(f'results/thesis/viega/test_02_11/p{s}.jsonl')); part=np.array([S[i] for i in ids]); n=len(ids); y=Z['y'][:n]; p=Z['P1'][:n]
for nm in ('test_en','test_vi'):
    q=part==nm; yy,pp=y[q],p[q]; print(nm,len(yy)); r=np.random.default_rng(0)
    for al in (.1,.15,.2,.3):
        o=[]
        for m in (50,100,150):
            cov,err,none=[],[],0
            for _ in range(500):
                i=r.permutation(len(yy)); a,b=i[:m],i[m:]; order=a[np.argsort(pp[a])]; e=np.cumsum(yy[order]); k=np.arange(1,m+1); ok=np.where((k>=10)&(beta.ppf(.95,e+1,k-e)<=al))[0]
                if not len(ok): none+=1; continue
                t=pp[order[ok[-1]]]; kept=b[pp[b]<=t]; cov.append(len(kept)/len(b)); err.append(yy[kept].mean() if len(kept) else 0)
            o.append(f"m={m}: giữ {np.mean(cov) if cov else 0:.2f} sai {np.mean(err) if err else 0:.3f} vượt {np.mean(np.array(err)>al) if err else 0:.2f} từ chối {none/500:.2f}")
        print(f"  cho phép {al:.0%} | "+" | ".join(o))
