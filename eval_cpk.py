import pickle,sys,numpy as np,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'.')
import eqmodel_cpk as P, eq_model as M
from eval_baselines import metrics,RF,XG,MLP,GBN
from scipy.optimize import lsq_linear
from sklearn.linear_model import Ridge
K=P.K; SEEDS=[11,12,13]; A=M._anchor_recs()
def anchors(prop): idx=2 if prop=='Cp' else 3; return [(a[0],'anchor',None,a[idx],1.0,a[1]) for a in A]
def Xw(recs): return np.array([P.feat(r[5],False) for r in recs])
def mk_prior(prop,scale=False):
    def f(tr):
        pr=P.prior(prop); y=np.array([r[3] for r in tr]); s=np.median(y/(Xw(tr)@pr)) if scale else 1.0
        return lambda te: Xw(te)@pr*s
    return f
def mk_ml(prop,mkr):
    def f(tr):
        tr=tr+anchors(prop)*5; m=mkr().fit(np.array([np.concatenate([r[5],P.feat(r[5],False)]) for r in tr]),[r[3] for r in tr])
        return lambda te:m.predict(np.array([np.concatenate([r[5],P.feat(r[5],False)]) for r in te]))
    return f
def mk_ridge(prop):
    def f(tr):
        tr=tr+anchors(prop)*5; X=Xw(tr); y=np.array([r[3] for r in tr]); m=Ridge(1e-2).fit(X,y); return lambda te:m.predict(Xw(te))
    return f
def mk_prop(prop,lo,hi,anch=True,bounded=True,scale=False):
    def f(tr):
        tr=tr+(anchors(prop)*5 if anch else []); X=Xw(tr); y=np.array([r[3] for r in tr]); pr=P.prior(prop)
        b=(pr*lo,pr*hi) if bounded else (np.zeros(K),np.full(K,np.inf))
        w=lsq_linear(X/y[:,None],np.ones_like(y),bounds=b).x
        return lambda te:Xw(te)@w
    return f
MOD=lambda prop,lo,hi:{'Table additive (zero-fit)':mk_prior(prop),'Additive + global scale':mk_prior(prop,True),'Ridge (mass fractions)':mk_ridge(prop),
  'Random forest':mk_ml(prop,RF),GBN:mk_ml(prop,XG),'MLP':mk_ml(prop,MLP),'IntelliSalt':mk_prop(prop,lo,hi)}
ABL=lambda prop,lo,hi:{'Full':mk_prop(prop,lo,hi),'- literature anchors':mk_prop(prop,lo,hi,anch=False),'- physical bounds':mk_prop(prop,lo,hi,bounded=False),
  '- bounds & anchors':mk_prop(prop,lo,hi,anch=False,bounded=False)}
def run(prop,models):
    d=P.co[prop]; ids=sorted(set(r[0] for r in d)); out={n:{'y':[],'p':[],'rep':[]} for n in models}
    for si,seed in enumerate(SEEDS):
        rng=np.random.RandomState(seed); sh=ids[:]; rng.shuffle(sh); fold={s:i%5 for i,s in enumerate(sh)}
        for f in range(5):
            tr=[r for r in d if fold[r[0]]!=f]; te=[r for r in d if fold[r[0]]==f]
            if not te: continue
            for n,mk in models.items(): o=out[n]; o['y']+=[r[3] for r in te]; o['p']+=list(mk(tr)(te)); o['rep']+=[si]*len(te)
    res={}
    for n,o in out.items():
        y,p,rep=map(np.array,(o['y'],o['p'],o['rep'])); per=[metrics(y[rep==s],p[rep==s]) for s in range(3)]
        res[n]={k:(np.mean([q[k] for q in per]),np.std([q[k] for q in per])) for k in per[0]}
    return res
if __name__=='__main__':
    R={}
    for prop,(lo,hi) in [('Cp',(.85,1.15)),('k',(.6,1.4))]:
        R[prop]={'baselines':run(prop,MOD(prop,lo,hi)),'ablation':run(prop,ABL(prop,lo,hi))}
    pickle.dump(R,open('results_be/eval_cpk.pkl','wb')); print('done cpk')
