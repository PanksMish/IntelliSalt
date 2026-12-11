"""Leave-chemical-system-out: all compositions of one salt combination are held out together
(5-fold over salt combinations, seeds 11-13); pure salts always stay in training. Writes results_be/rev_chemsys.pkl."""
import pickle,warnings,numpy as np
warnings.filterwarnings('ignore')
import revision_eval as R
from scipy.stats import wilcoxon
OUT={}
for kind in ['rho','mu']:
    d=R.load(kind); y=np.array([r[3] for r in d])
    key=[tuple(np.nonzero(r[4]>1e-6)[0]) for r in d]; mix=np.array([len(k)>1 for k in key])
    M={n:f for n,f in R.models(kind).items() if n!='Family mean'}
    P={n:np.full((3,len(d)),np.nan) for n in M}
    for si,s in enumerate(R.SEEDS):
        ks=sorted({k for k in key if len(k)>1}); np.random.RandomState(s).shuffle(ks); fo={k:i%5 for i,k in enumerate(ks)}
        for f in range(5):
            tr=[r for r,k in zip(d,key) if fo.get(k,-1)!=f]; ix=[i for i,k in enumerate(key) if fo.get(k,-1)==f]
            for n,mk in M.items(): P[n][si,ix]=mk(tr)([d[i] for i in ix])
    sysk=np.array([str(k) for k in key])[mix]
    S={}; per={}
    for n,p in P.items():
        a=np.abs(p[:,mix]-y[mix])/y[mix]*100
        S[n]=dict(MedAPE=float(np.mean(np.median(a,1))),MAPE=float(a.mean()),P90=float(np.mean(np.percentile(a,90,axis=1))),W10=float((a<10).mean()*100))
        per[n]=np.array([np.mean([np.median(a[j,sysk==u]) for j in range(3)]) for u in np.unique(sysk)])
    W={n:(float(wilcoxon(per['IntelliSalt'],v).pvalue),float((per['IntelliSalt']<v).mean()*100)) for n,v in per.items() if n!='IntelliSalt'}
    OUT[kind]=dict(summary=S,wilcoxon=W,nrec=int(mix.sum()),ncombo=len(np.unique(sysk)))
    print(kind,OUT[kind]['nrec'],'records',OUT[kind]['ncombo'],'salt combinations')
    for n,m in S.items(): print('  %-26s med %.2f mape %.1f p90 %.1f w10 %.1f'%(n,*m.values()), ('p=%.1e better %.0f%%'%W[n]) if n in W else '')
pickle.dump(OUT,open('results_be/rev_chemsys.pkl','wb'))
