"""Held-out evaluation: IntelliSalt vs baselines vs ablations. Grouped (whole-system) 5-fold CV, repeated on fresh seeds."""
import pickle,sys,numpy as np,collections,warnings,json
warnings.filterwarnings('ignore'); sys.path.insert(0,'.')
import eqmodel as E, eq_trim as TR, eq_rho as RH, eqmodel_cpk as P
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.optimize import lsq_linear
try:
    from xgboost import XGBRegressor as GB
    GBN='XGBoost'
except Exception:
    from sklearn.ensemble import HistGradientBoostingRegressor as GB; GBN='GradBoost'
K=E.K; SEEDS=[11,12,13]
def X_ml(recs): return np.array([np.concatenate([r[4],[r[2]/1000,1000/r[2]]]) for r in recs])
def metrics(y,p,log=False):
    y=np.array(y);p=np.array(p); ape=np.abs(p-y)/y*100
    m=dict(MedAPE=np.median(ape),MAPE=ape.mean(),P90=np.percentile(ape,90),Within10=(ape<10).mean()*100,MAE=np.abs(p-y).mean(),RMSE=np.sqrt(((p-y)**2).mean()))
    m['R2']=1-((y-p)**2).sum()/((y-y.mean())**2).sum()
    if log:
        ly,lp=np.log(y),np.log(np.clip(p,1e-3,None)); m['logRMSE']=np.sqrt(((ly-lp)**2).mean()); m['R2_log']=1-((ly-lp)**2).sum()/((ly-ly.mean())**2).sum()
    return m
# ---- model factories: fit(train)->predict(test_recs) ----
def ml(kind,mk):
    def f(tr):
        X=X_ml(tr); y=np.array([r[3] for r in tr]); yt=np.log(y) if kind=='mu' else y
        mdl=mk().fit(X,yt)
        return lambda te:(np.exp(mdl.predict(X_ml(te))) if kind=='mu' else mdl.predict(X_ml(te)))
    return f
def phys(kind,lam,prior=True,trim=None,bounded=False,pairs=True,screen=None,vb=0.2):
    def f(tr):
        pr=E.prior_vec(kind) if prior else None
        if kind=='rho' and screen: tr,_=RH.screen(tr,screen)
        if kind=='rho' and bounded: w=RH.fit_bounded(tr,lam[1],vb)
        elif trim: w,_=TR.trimmed_fit(tr,kind,lam,trim,prior=pr)
        else: w=E.fit(tr,kind,lam[0],lam[1] if pairs else 1e6,pr)
        return lambda te:np.array([E.predict(w,r[4],r[2],kind) for r in te])
    return f
def zero(kind):
    def f(tr):
        pr=E.prior_vec(kind); return lambda te:np.array([E.predict(pr,r[4],r[2],kind) for r in te])
    return f
def fam_mean(kind):   # per-family mean (viscosity: log-mean) as a no-composition baseline
    def f(tr):
        g=collections.defaultdict(list)
        for r in tr: g[r[1]].append(np.log(r[3]) if kind=='mu' else r[3])
        mu={k:np.mean(v) for k,v in g.items()}; allm=np.mean([x for v in g.values() for x in v])
        return lambda te:np.array([np.exp(mu.get(r[1],allm)) if kind=='mu' else mu.get(r[1],allm) for r in te])
    return f
RF=lambda:RandomForestRegressor(200,min_samples_leaf=2,n_jobs=-1,random_state=0)
XG=lambda:(GB(n_estimators=300,max_depth=5,learning_rate=0.05,subsample=0.8,verbosity=0) if GBN=='XGBoost' else GB(max_iter=300))
MLP=lambda:make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,64),max_iter=600,early_stopping=True,random_state=0))
MODELS={'rho':{'Ideal-mixing (zero-fit)':zero('rho'),'Family mean':fam_mean('rho'),'Random forest':ml('rho',RF),GBN:ml('rho',XG),'MLP':ml('rho',MLP),
   'IntelliSalt':phys('rho',(1e-5,1e-3),bounded=True,screen=0.12)},
 'mu':{'Ideal-mixing (zero-fit)':zero('mu'),'Family mean':fam_mean('mu'),'Random forest':ml('mu',RF),GBN:ml('mu',XG),'MLP':ml('mu',MLP),
   'IntelliSalt':phys('mu',(1,1e-3),trim=0.30)}}
ABL={'rho':{'Full':phys('rho',(1e-5,1e-3),bounded=True,screen=0.12),
  '- physical prior bounds':phys('rho',(1e-5,1e-3),prior=False,screen=0.12),
  '- bounds (ridge only)':phys('rho',(1e-5,1e-3),screen=0.12),
  '- data screening':phys('rho',(1e-5,1e-3),bounded=True),
  '- pair-excess terms':phys('rho',(1e-5,1e-3),pairs=False,screen=0.12),
  '- all (plain ridge, no prior)':phys('rho',(1e-5,1e-3),prior=False)},
 'mu':{'Full':phys('mu',(1,1e-3),trim=0.30),
  '- physical prior (Arrhenius/GN)':phys('mu',(1,1e-3),prior=False,trim=0.30),
  '- trimming':phys('mu',(1,1e-3)),
  '- pair-excess terms':phys('mu',(1,1e-3),pairs=False,trim=0.30),
  '- weak regularisation (lam_i=1)':phys('mu',(1,1.0),trim=0.30),
  '- all (plain ridge, no prior)':phys('mu',(1,1e-3),prior=False)}}
def run(kind,models):
    d=pickle.load(open(f'results_be/nist_{"dens" if kind=="rho" else "visc"}_records.pkl','rb')); ids=sorted(set(r[0] for r in d))
    out={n:{'y':[],'p':[],'fam':[],'rep':[]} for n in models}
    for si,seed in enumerate(SEEDS):
        rng=np.random.RandomState(seed); sh=ids[:]; rng.shuffle(sh); fold={s:i%5 for i,s in enumerate(sh)}
        for f in range(5):
            tr=[r for r in d if fold[r[0]]!=f]; te=[r for r in d if fold[r[0]]==f]
            for n,mk in models.items():
                p=mk(tr)(te); o=out[n]; o['y']+=[r[3] for r in te]; o['p']+=list(p); o['fam']+=[r[1] for r in te]; o['rep']+=[si]*len(te)
    return out
def summarise(out,log):
    res={}
    for n,o in out.items():
        y,p,fam,rep=map(np.array,(o['y'],o['p'],o['fam'],o['rep']))
        per=[metrics(y[rep==s],p[rep==s],log) for s in range(len(SEEDS))]
        m={k:(np.mean([q[k] for q in per]),np.std([q[k] for q in per])) for k in per[0]}
        m['fam']={f:np.median(np.abs(p[fam==f]-y[fam==f])/y[fam==f]*100) for f in sorted(set(fam))}
        res[n]=m
    return res
if __name__=='__main__':
    which=sys.argv[1]; R={}
    if which in('rho','mu'):
        R['baselines']=summarise(run(which,MODELS[which]),which=='mu'); R['ablation']=summarise(run(which,ABL[which]),which=='mu')
    pickle.dump(R,open(f'results_be/eval_{which}.pkl','wb')); print('done',which)
