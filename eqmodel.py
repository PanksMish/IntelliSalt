"""Refined equation-level model: linear-in-parameters physics forms, ridge-regularised, grouped CV.
 density: molar volume V(T)=sum x_i (v0_i+v1_i T) + sum_{i<j} x_i x_j (e0_ij+e1_ij T);  rho=sum x_i M_i / V
 viscosity: ln mu = sum x_i (A_i+B_i/T) + sum_{i<j} x_i x_j (g_ij+h_ij/T)"""
import pickle, numpy as np, sys, collections
sys.path.insert(0,'.')
from intellisalt import chem as C
K=C.K; M=np.array([C.MOLAR_MASS[s.name] if isinstance(C.MOLAR_MASS,dict) else C.MOLAR_MASS[i] for i,s in enumerate(C.SALTS)],float)
PAIRS=[(i,j) for i in range(K) for j in range(i+1,K)]
def feats(x,T,kind):
    Tt=T/1000.0 if kind=='rho' else 1000.0/T
    base=np.concatenate([x, x*Tt]); 
    inter=np.array([x[i]*x[j] for i,j in PAIRS]); 
    return np.concatenate([base, inter, inter*Tt])
def design(recs,kind):
    X=np.array([feats(r[4],r[2],kind) for r in recs]); return X
def targets(recs,kind):
    if kind=='rho': return np.array([ (r[4]@M)/r[3]*1000 for r in recs])   # molar volume cm3/mol*1e0 (M g/mol / rho kg/m3 *1000)
    return np.log(np.array([r[3] for r in recs]))
def ridge_w(kind,nb=2*K,npair=len(PAIRS),lam_b=1e-3,lam_i=1.0):
    w=np.concatenate([np.full(nb,lam_b),np.full(2*npair,lam_i)]); return w
def fit(recs,kind,lam_b,lam_i,prior=None):
    X=design(recs,kind); y=targets(recs,kind)
    wt=1.0/np.abs(y) if kind=='rho' else np.ones_like(y)
    # mild ridge toward prior (physical table values) for pure-component terms
    P=ridge_w(kind,lam_b=lam_b,lam_i=lam_i)
    p0=prior if prior is not None else np.zeros(X.shape[1])
    Xw=X*wt[:,None]; yw=y*wt
    A=Xw.T@Xw+np.diag(P); b=Xw.T@yw+P*p0
    return np.linalg.solve(A,b)
def prior_vec(kind):
    p=np.zeros(2*K+2*len(PAIRS))
    for i,s in enumerate(C.SALTS):
        if kind=='rho':
            # molar volume of pure salt i, linearised over its OWN liquid range [Tm, Tm+300 K]
            Tg=np.linspace(s.Tm,s.Tm+300,31); V=M[i]/(s.rho0-s.drho*(Tg-s.Tm))*1000
            slope,icpt=np.polyfit(Tg/1000,V,1); p[i]=icpt; p[i+K]=slope
        else:
            # ln mu = ln mu0 + Ea/R (1/T-1/Tm)  ->  A=ln mu0-Ea/R/Tm, B(per 1000/T)=Ea/R/1000
            p[i]=np.log(s.mu0)-s.Ea/8.314/s.Tm; p[i+K]=s.Ea/8.314/1000
    return p
def ideal_density(x,T):
    """zero-fit ideal mixing evaluated exactly at T (no linearisation)."""
    r0=C.arr('rho0'); dr=C.arr('drho'); Tm=C.arr('Tm'); i=x>0
    ri=r0[i]-dr[i]*(T-Tm[i])
    return float((x@M)/np.sum(x[i]*M[i]/ri))
def predict(w,x,T,kind):
    f=feats(x,T,kind)@w
    if kind=='rho': return (x@M)/max(f,1e-3)*1000
    return float(np.exp(np.clip(f,np.log(0.2),np.log(2e3))))
def cv(kind,lam_b,lam_i,nf=5,seed=0,use_prior=True):
    d=pickle.load(open(f'results_be/nist_{"dens" if kind=="rho" else "visc"}_records.pkl','rb'))
    ids=sorted(set(r[0] for r in d)); rng=np.random.RandomState(seed); rng.shuffle(ids)
    fold={s:i%nf for i,s in enumerate(ids)}; pr=prior_vec(kind) if use_prior else None
    ape=[];fam=[]
    for f in range(nf):
        tr=[r for r in d if fold[r[0]]!=f]; te=[r for r in d if fold[r[0]]==f]
        w=fit(tr,kind,lam_b,lam_i,pr)
        for r in te:
            p=predict(w,r[4],r[2],kind); ape.append(abs(p-r[3])/r[3]*100); fam.append(r[1])
    ape=np.array(ape); fam=np.array(fam)
    return np.median(ape),ape.mean(),{f:np.median(ape[fam==f]) for f in set(fam)}
if __name__=='__main__':
    for kind,grid in [('rho',[(1e-4,1e-4),(1e-4,1e-3),(1e-5,1e-3),(1e-3,1e-3)]),('mu',[(1e-2,1e-4),(1e-2,1e-3),(1e-2,3e-3),(1,1e-3),(1,1e-4),(1e-1,1e-3)])]:
        print('==',kind)
        for lb,li in grid:
            r=[cv(kind,lb,li,seed=s_) for s_ in range(3)]
            print(f'lam_b={lb:g} lam_i={li:g} med={np.mean([x[0] for x in r]):.2f} mean={np.mean([x[1] for x in r]):.2f}',{k:round(np.mean([x[2][k] for x in r]),1) for k in r[0][2]})
