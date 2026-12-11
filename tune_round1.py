
import sys,pickle,warnings,numpy as np
warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
from sklearn.kernel_ridge import KernelRidge
import eqmodel as E
from intellisalt import chem as C
from eval_baselines import X_ml,XG,RF
import revision_eval as R
import eval_mu2 as H
RFn=lambda:RandomForestRegressor(200,min_samples_leaf=2,n_jobs=-1,random_state=0)
ET=lambda:ExtraTreesRegressor(300,min_samples_leaf=1,max_features=0.7,n_jobs=-1,random_state=0)
def desc(recs):
    X=np.array([r[4] for r in recs]); ip=C.Z_CAT/C.R_CAT; d=C.R_CAT+C.R_AN; coul=C.Z_CAT*C.Z_AN/d
    cols=[X@p for p in [C.R_CAT,C.Z_CAT,ip,C.R_AN,C.Z_AN,coul,C.MOLAR_MASS]]
    cols+=[X@(p**2)-(X@p)**2 for p in [C.R_CAT,C.Z_CAT,ip,C.R_AN,coul]]
    return np.stack(cols,1)
def feats(recs,base,rich):
    F=[X_ml(recs),base[:,None]]
    if rich: F.append(desc(recs))
    return np.hstack(F)
def lnideal(kind,recs): return np.log(R.ideal(kind,recs))
def stack(kind,basefit,mk,rich):
    """base model (fit on train) + learner on its out-of-fold log residual"""
    def f(tr):
        ids=sorted({r[0] for r in tr}); sh=ids[:]; np.random.RandomState(0).shuffle(sh); fo={s:i%5 for i,s in enumerate(sh)}
        oof=np.zeros(len(tr))
        for k in range(5):
            a=[r for r in tr if fo[r[0]]!=k]; b=[i for i,r in enumerate(tr) if fo[r[0]]==k]
            oof[b]=np.log(basefit(a)([tr[i] for i in b]))
        m=mk().fit(feats(tr,oof,rich),np.log([r[3] for r in tr])-oof); full=basefit(tr)
        def pred(te):
            b=np.log(full(te)); return np.exp(b+m.predict(feats(te,b,rich)))
        return pred
    return f
def ideal_base(kind): return lambda tr:(lambda te:R.ideal(kind,te))
def excess_only(kind,lam):
    """zero-fit ideal mixing times exp(sum_{i<j} x_i x_j (a_ij + b_ij tau)), ridge-fitted pair terms only"""
    def pf(recs):
        t=np.array([r[2]/1000 if kind=='rho' else 1000/r[2] for r in recs])
        P=np.array([[r[4][i]*r[4][j] for i,j in E.PAIRS] for r in recs])
        return np.hstack([P,P*t[:,None]])
    def f(tr):
        A=pf(tr); y=np.log([r[3] for r in tr])-lnideal(kind,tr)
        w=np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@y)
        return lambda te:np.exp(lnideal(kind,te)+pf(te)@w)
    return f
def ensemble(*fs):
    def f(tr):
        P=[g(tr) for g in fs]; return lambda te:np.exp(np.mean([np.log(np.clip(p(te),1e-3,None)) for p in P],0))
    return f
def candidates(kind):
    if kind=='rho':
        cur=R.rho_model()
        C_={'D0 current':cur,'D1 current+RF':stack('rho',cur,RFn,False),'D2 current+ET desc':stack('rho',cur,ET,True),
            'D3 ideal+RF desc':stack('rho',ideal_base('rho'),RFn,True),'D4 ideal+ET desc':stack('rho',ideal_base('rho'),ET,True)}
        for lam in [1e-4,1e-3,1e-2]: C_[f'D5 excess-only {lam:g}']=excess_only('rho',lam)
        C_['D6 excess-only+RF desc']=stack('rho',excess_only('rho',1e-3),RFn,True)
        C_['D7 excess-only+ET desc']=stack('rho',excess_only('rho',1e-3),ET,True)
        C_['D8 current+XGB desc']=stack('rho',cur,XG,True)
        C_['D9 ensemble(D1,D3)']=ensemble(C_['D1 current+RF'],C_['D3 ideal+RF desc'])
    else:
        cur=R.mu_model(); phys=R.mu_model(resid=False)
        C_={'V0 current':cur,'V1 phys+RF desc':stack('mu',phys,RFn,True),'V2 phys+ET desc':stack('mu',phys,ET,True),
            'V3 phys+XGB desc':stack('mu',phys,XG,True),'V4 ideal+ET desc':stack('mu',ideal_base('mu'),ET,True),
            'V5 ensemble(V0,I+XGB,I+RF)':ensemble(cur,R.residual_ml('mu',XG),R.residual_ml('mu',RF)),
            'V6 excess-only+RF desc':stack('mu',excess_only('mu',1e-2),RFn,True)}
        C_['V7 ensemble(V1,V2,V3)']=ensemble(C_['V1 phys+RF desc'],C_['V2 phys+ET desc'],C_['V3 phys+XGB desc'])
    return C_
def run(kind,names,seeds):
    d=R.load(kind); y=np.array([r[3] for r in d]); C_=candidates(kind); out={}
    for n in names or C_:
        P=np.zeros((len(seeds),len(d)))
        for si,s in enumerate(seeds):
            fo=R.folds(d,s)
            for f in range(5):
                tr=[r for r in d if fo[r[0]]!=f]; ix=[i for i,r in enumerate(d) if fo[r[0]]==f]
                P[si,ix]=C_[n](tr)([d[i] for i in ix])
        a=np.abs(P-y)/y*100
        out[n]=(np.mean(np.median(a,1)),a.mean(),np.mean(np.percentile(a,90,axis=1)))
        print('%-32s med %.3f mape %.2f p90 %.2f'%(n,*out[n]),flush=True)
    return out
if __name__=='__main__':
    pickle.dump(run(sys.argv[1],None,[0,1,2]),open(f'results_be/tune_round1_{sys.argv[1]}.pkl','wb'))
