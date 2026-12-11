import pickle,numpy as np,collections
import eqmodel as E
def trimmed_fit(recs,kind,lam,thr,rounds=2,prior=None):
    keep=list(recs)
    for _ in range(rounds):
        w=E.fit(keep,kind,lam[0],lam[1],prior)
        g=collections.defaultdict(list)
        for r in recs:
            p=E.predict(w,r[4],r[2],kind); g[r[0]].append(abs(p-r[3])/r[3])
        bad={k for k,v in g.items() if np.median(v)>thr}
        keep=[r for r in recs if r[0] not in bad]
    w=E.fit(keep,kind,lam[0],lam[1],prior); return w,sorted(bad)
def cv(kind,lam,thr,nf=5,seed=0):
    d=pickle.load(open(f'results_be/nist_{"dens" if kind=="rho" else "visc"}_records.pkl','rb'))
    ids=sorted(set(r[0] for r in d)); rng=np.random.RandomState(seed); rng.shuffle(ids); fold={s:i%nf for i,s in enumerate(ids)}
    ape=[];fam=[]
    for f in range(nf):
        tr=[r for r in d if fold[r[0]]!=f]; te=[r for r in d if fold[r[0]]==f]
        w,_=trimmed_fit(tr,kind,lam,thr,prior=E.prior_vec(kind)) if thr else (E.fit(tr,kind,lam[0],lam[1],E.prior_vec(kind)),0)
        for r in te: ape.append(abs(E.predict(w,r[4],r[2],kind)-r[3])/r[3]*100); fam.append(r[1])
    ape=np.array(ape); return np.median(ape),ape.mean(),np.percentile(ape,90)
if __name__=='__main__':
    for kind,lam,thrs in [('rho',(1e-5,1e-3),[0,0.10,0.05,0.03]),('mu',(1,1e-3),[0,1.0,0.5,0.3])]:
        for t in thrs:
            r=np.mean([cv(kind,lam,t,seed=s) for s in range(3)],axis=0); print(kind,'thr',t,'med %.2f mean %.2f p90 %.2f'%tuple(r))
