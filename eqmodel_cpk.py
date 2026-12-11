"""Cp(T), k(T) equation model. Mass-additive pure terms (ridge toward table priors) + pair excess, grouped CV on nitrate measured."""
import pickle,numpy as np,sys
sys.path.insert(0,'.')
from intellisalt import chem as C
from eqmodel import K,M,PAIRS
co=pickle.load(open('results_be/coauthor_records.pkl','rb'))
def wfrac(x): w=x*M; return w/w.sum()
def feat(x,withpair): 
    w=wfrac(x); f=[w]
    if withpair: f.append(np.array([w[i]*w[j] for i,j in PAIRS]))
    return np.concatenate(f)
def prior(prop): return np.array([s.cp if prop=='Cp' else s.k for s in C.SALTS])
def fit(recs,prop,lb,li,withpair):
    X=np.array([feat(r[5],withpair) for r in recs]); y=np.array([r[3] for r in recs])
    P=np.concatenate([np.full(K,lb),np.full(len(PAIRS),li)])[:X.shape[1]]
    p0=np.concatenate([prior(prop),np.zeros(len(PAIRS))])[:X.shape[1]]
    wt=1/y; Xw=X*wt[:,None]; yw=y*wt
    return np.linalg.solve(Xw.T@Xw+np.diag(P),Xw.T@yw+P*p0)
def cv(prop,lb,li,withpair,nf=5,seed=0):
    recs=co[prop]; ids=sorted(set(r[0] for r in recs)); rng=np.random.RandomState(seed); rng.shuffle(ids)
    fold={s:i%nf for i,s in enumerate(ids)}; ape=[]
    for f in range(nf):
        tr=[r for r in recs if fold[r[0]]!=f]; te=[r for r in recs if fold[r[0]]==f]
        if not te: continue
        w=fit(tr,prop,lb,li,withpair)
        ape+= [abs(feat(r[5],withpair)@w-r[3])/r[3]*100 for r in te]
    return np.median(ape),np.mean(ape)
if __name__=='__main__':
    for prop in ['Cp','k']:
        recs=co[prop]; base=[abs(feat(r[5],False)@prior(prop)-r[3])/r[3]*100 for r in recs]
        print(prop,len(recs),'baseline(table additive) med %.1f mean %.1f'%(np.median(base),np.mean(base)))
        for lb,li,wp in [(1e-3,0,False),(1e-1,0,False),(1,0,False),(1e-2,1e-2,True),(1e-1,1e-1,True),(1e-2,1,True)]:
            r=[cv(prop,lb,li,wp,seed=s) for s in range(4)]
            print(f'  lam_b={lb:g} lam_i={li:g} pair={wp}: med {np.mean([a[0] for a in r]):.1f} mean {np.mean([a[1] for a in r]):.1f}')
