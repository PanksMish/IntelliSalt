import pickle,numpy as np,collections
from scipy.optimize import lsq_linear
import eqmodel as E
from intellisalt import chem as C
K=E.K
def screen(recs,thr=0.12):
    g=collections.defaultdict(list)
    for r in recs: g[r[0]].append(abs(E.ideal_density(r[4],r[2])-r[3])/r[3])
    bad={k for k,v in g.items() if np.median(v)>thr}
    return [r for r in recs if r[0] not in bad],sorted(bad)
def fit_bounded(recs,lam_i=1e-5,vb=0.2,lam_b=3e-4,pairs=True,bounds=True,prior=True):
    """Additive molar volume. Pure-salt terms are parametrised as (V at Tm, dV/dT), ridge-anchored to
    the pure-salt table and box-bounded; pair terms carry a ridge penalty. Salts without data stay at the table."""
    X=E.design(recs,'rho'); y=E.targets(recs,'rho'); wt=1/y; n=X.shape[1]
    Tm=C.arr('Tm')/1000.0
    T_=np.eye(n)                      # w = T_ @ u,  u[i]=V_i(Tm_i), u[i+K]=slope_i
    for i in range(K): T_[i,i+K]=-Tm[i]
    pr=E.prior_vec('rho'); u0=pr.copy()
    for i in range(K): u0[i]=pr[i]+pr[i+K]*Tm[i]
    A=X@T_
    lam=np.zeros(n)
    if prior:
        for i in range(K): lam[i]=lam_b/u0[i]**2*1e3; lam[i+K]=lam_b/u0[i]**2*1e2
    else: u0[:2*K]=0; lam[:2*K]=1e-9
    lam[2*K:]=lam_i if pairs else 1e6
    Aw=np.vstack([A*wt[:,None],np.diag(np.sqrt(lam))]); b=np.concatenate([y*wt,np.sqrt(lam)*u0])
    lo=np.full(n,-np.inf); hi=np.full(n,np.inf)
    if bounds and prior:
        for i in range(K):
            lo[i],hi[i]=u0[i]*(1-vb),u0[i]*(1+vb)
            lo[i+K],hi[i+K]=sorted([u0[i+K]*0.4,u0[i+K]*1.6])
    u=lsq_linear(Aw,b,bounds=(lo,hi),max_iter=500).x
    return T_@u
def cv(lam_i=1e-3,vb=0.15,nf=5,seed=0,thr=0.12):
    d=pickle.load(open('results_be/nist_dens_records.pkl','rb')); ids=sorted(set(r[0] for r in d))
    rng=np.random.RandomState(seed); rng.shuffle(ids); fold={s:i%nf for i,s in enumerate(ids)}; ape=[]
    for f in range(nf):
        tr=[r for r in d if fold[r[0]]!=f]; te=[r for r in d if fold[r[0]]==f]
        tr,_=screen(tr,thr); w=fit_bounded(tr,lam_i,vb)
        ape+=[abs(E.predict(w,r[4],r[2],'rho')-r[3])/r[3]*100 for r in te]
    a=np.array(ape); return np.median(a),a.mean(),np.percentile(a,90)
if __name__=='__main__':
    for lam_i in [1e-3,1e-2]:
        for vb in [0.1,0.2,0.4]:
            r=np.mean([cv(lam_i,vb,seed=s) for s in range(2)],axis=0); print('lam_i',lam_i,'vb',vb,'med %.2f mean %.2f p90 %.2f'%tuple(r))
