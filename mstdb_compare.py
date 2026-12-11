"""Compare with the MSTDB-TP v4.0 Redlich-Kister excess terms published in ORNL/TM-2025/4159 (Tables 3-4,
non-actinide pairs; https://www.osti.gov/servlets/purl/3002157). rho = rho_id + rho_ex, ln mu = ln mu_id + ln mu_ex,
rho_id = sum(x M)/sum(x M / rho_i), ln mu_id = sum(x ln mu_i), Muggianu sum over pairs of x_i x_j sum_k L_k (x_i-x_j)^k.
Pure-salt endpoints are fitted here to the NIST single-salt records (they are NOT the MSTDB endpoints).
Only mixtures in which every pair has parameters are scored. Writes results_be/rev_mstdb.pkl."""
import csv,pickle,warnings,numpy as np
warnings.filterwarnings('ignore')
from scipy.stats import wilcoxon
import revision_eval as R
from intellisalt import chem as C
N=list(C.NAMES)
def table(path,nc):
    out={}
    for row in csv.DictReader(open(path)):
        a,b=row['salt1'],row['salt2']
        out[(N.index(a),N.index(b))]=[[float(row[f'{c}{k}']) for c in 'ABC'[:nc]] for k in (0,1)]
    return out
RES={}
for kind in ['rho','mu']:
    T_=table(f'data/mstdb_public/mstdb_rk_{"density" if kind=="rho" else "viscosity"}.csv',2 if kind=='rho' else 3)
    d=R.load(kind); y=np.array([r[3] for r in d])
    pure={}
    for i in range(len(N)):
        rr=[r for r in d if r[4][i]>0.9999]
        if len(rr)>=2:
            T=np.array([r[2] for r in rr]); v=np.array([r[3] for r in rr])
            pure[i]=np.polyfit(T,v,1) if kind=='rho' else np.polyfit(1/T,np.log(v),1)
    def pair(i,j): return (i,j) if (i,j) in T_ else ((j,i) if (j,i) in T_ else None)
    def covered(x):
        ix=np.nonzero(x>1e-6)[0]
        return len(ix)>1 and all(i in pure for i in ix) and all(pair(i,j) for k,i in enumerate(ix) for j in ix[k+1:])
    def rk(x,T):
        ix=np.nonzero(x>1e-6)[0]; ex=0.0
        for k,i in enumerate(ix):
            for j in ix[k+1:]:
                a,b=pair(i,j)
                for o,co in enumerate(T_[(a,b)]): ex+=x[a]*x[b]*sum(c*T**p for p,c in enumerate(co))*(x[a]-x[b])**o
        if kind=='rho':
            M=C.MOLAR_MASS[ix]; ri=np.array([np.polyval(pure[i],T) for i in ix])
            ideal=(x[ix]*M).sum()/(x[ix]*M/ri).sum()
            return ideal+ex*1000.0, ideal
        lid=sum(x[i]*np.polyval(pure[i],1/T) for i in ix)
        return np.exp(lid+ex), np.exp(lid)
    m=np.array([covered(r[4]) for r in d]); ix=np.nonzero(m)[0]
    both=np.array([rk(d[i][4],d[i][2]) for i in ix]); yy=y[ix]
    key=[tuple(np.nonzero(r[4]>1e-6)[0]) for r in d]
    P={'MSTDB-TP RK terms':np.repeat(both[:,0][None],3,0),'Ideal mixing, same endpoints':np.repeat(both[:,1][None],3,0)}
    cv=pickle.load(open(f'results_be/rev_{kind}.pkl','rb'))['pred']
    P['IntelliSalt, composition held out']=cv['IntelliSalt'][:,ix]
    P['Physics-structured, composition held out']=cv['Physics-structured'][:,ix]
    # whole salt combination held out (same folds as chemsys_eval.py)
    Q=np.full((3,len(d)),np.nan); mk=R.models(kind)['IntelliSalt']
    for si,s in enumerate(R.SEEDS):
        ks=sorted({k for k in key if len(k)>1}); np.random.RandomState(s).shuffle(ks); fo={k:i%5 for i,k in enumerate(ks)}
        for f in range(5):
            tr=[r for r,k in zip(d,key) if fo.get(k,-1)!=f]; te=[i for i in ix if fo[key[i]]==f]
            if te: Q[si,te]=mk(tr)([d[i] for i in te])
    P['IntelliSalt, salt combination held out']=Q[:,ix]
    sid=np.array([d[i][0] for i in ix]); S={}; per={}
    for n,p in P.items():
        a=np.abs(p-yy)/yy*100
        S[n]=dict(MedAPE=float(np.mean(np.median(a,1))),MAPE=float(a.mean()),P90=float(np.mean(np.percentile(a,90,axis=1))),W10=float((a<10).mean()*100))
        per[n]=np.array([np.mean([np.median(a[j,sid==u]) for j in range(3)]) for u in np.unique(sid)])
    W={n:(float(wilcoxon(per[n],per['MSTDB-TP RK terms']).pvalue),float((per[n]<per['MSTDB-TP RK terms']).mean()*100)) for n in per if n.startswith('IntelliSalt')}
    RES[kind]=dict(summary=S,wilcoxon=W,nrec=len(ix),nsys=len(set(sid)),
                   fam={str(f):len({d[i][0] for i in ix if d[i][1]==f}) for f in sorted({d[i][1] for i in ix})},
                   combos=sorted({'-'.join(N[j] for j in key[i]) for i in ix}))
    print(kind,'records',len(ix),'systems',len(set(sid)),RES[kind]['fam'],'combos',RES[kind]['combos'])
    for n,s in S.items(): print('  %-42s med %.2f mape %.1f p90 %.1f w10 %.1f'%(n,*s.values()),('p=%.1e better on %.0f%%'%W[n]) if n in W else '')
pickle.dump(RES,open('results_be/rev_mstdb.pkl','wb'))
