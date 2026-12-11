import pickle,sys,numpy as np,collections,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'.')
import eqmodel as E, eq_trim as TR
from eval_baselines import X_ml,metrics,summarise,XG,RF,SEEDS
def phys_fit(tr,lam=(1,1e-3),pairs=True,trim=None,prior=True):
    pr=E.prior_vec('mu') if prior else None
    if trim: w,_=TR.trimmed_fit(tr,'mu',lam,trim,prior=pr)
    else: w=E.fit(tr,'mu',lam[0],lam[1] if pairs else 1e6,pr)
    return w
def pp(w,recs): return np.array([np.log(E.predict(w,r[4],r[2],'mu')) for r in recs])
def hybrid(mkr,trim=None,shrink=1.0):
    def f(tr):
        ids=sorted(set(r[0] for r in tr)); rng=np.random.RandomState(0); rng.shuffle(ids); fo={s:i%5 for i,s in enumerate(ids)}
        oof=np.zeros(len(tr))
        for k in range(5):
            a=[i for i,r in enumerate(tr) if fo[r[0]]!=k]; b=[i for i,r in enumerate(tr) if fo[r[0]]==k]
            w=phys_fit([tr[i] for i in a],trim=trim); oof[b]=pp(w,[tr[i] for i in b])
        y=np.log([r[3] for r in tr]); res=y-oof
        m=mkr().fit(np.hstack([X_ml(tr),oof[:,None]]),res); wf=phys_fit(tr,trim=trim)
        def pred(te):
            b=pp(wf,te); return np.exp(b+shrink*m.predict(np.hstack([X_ml(te),b[:,None]])))
        return pred
    return f
def phys(**kw):
    def f(tr):
        w=phys_fit(tr,**kw); return lambda te:np.exp(pp(w,te))
    return f
def run(models):
    d=pickle.load(open('results_be/nist_visc_records.pkl','rb')); ids=sorted(set(r[0] for r in d)); out={n:{'y':[],'p':[],'fam':[],'rep':[]} for n in models}
    for si,seed in enumerate(SEEDS):
        rng=np.random.RandomState(seed); sh=ids[:]; rng.shuffle(sh); fold={s:i%5 for i,s in enumerate(sh)}
        for f in range(5):
            tr=[r for r in d if fold[r[0]]!=f]; te=[r for r in d if fold[r[0]]==f]
            for n,mk in models.items():
                p=mk(tr)(te); o=out[n]; o['y']+=[r[3] for r in te]; o['p']+=list(p); o['fam']+=[r[1] for r in te]; o['rep']+=[si]*len(te)
    return summarise(out,True)
if __name__=='__main__':
    M={'physics, trim 0.30 (model as shipped)':phys(trim=0.30),'physics, no trim':phys(),'physics, trim 1.0':phys(trim=1.0),
       'physics no-trim, no pair terms':phys(pairs=False),'physics no-trim, no prior':phys(prior=False),
       'hybrid: physics + XGB residual':hybrid(XG),'hybrid: physics + RF residual':hybrid(RF),'hybrid (XGB) trim 1.0':hybrid(XG,trim=1.0)}
    R=run(M); pickle.dump(R,open('results_be/eval_mu2.pkl','wb'))
    for n,m in R.items(): print('%-38s med %.2f mape %.1f p90 %.1f w10 %.1f logRMSE %.2f R2log %.3f'%(n,m['MedAPE'][0],m['MAPE'][0],m['P90'][0],m['Within10'][0],m['logRMSE'][0],m['R2_log'][0]),{f:round(v,1) for f,v in m['fam'].items()})
