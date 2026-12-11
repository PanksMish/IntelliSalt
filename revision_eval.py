"""Revision experiments. Usage: python revision_eval.py {rho|mu|transfer|equations}
Reported seeds 11-13, grouped whole-system 5-fold CV. Writes results_be/rev_*.pkl."""
import sys,pickle,warnings,collections
import numpy as np
warnings.filterwarnings('ignore')
from scipy.stats import wilcoxon
import eqmodel as E, eq_rho as RH, eq_model as M, eqmodel as _E
from intellisalt import chem as C
from eval_baselines import X_ml,metrics,RF,XG,MLP,fam_mean,ml
import eval_mu2 as H
from intellisalt.selected import selected_model, stack as sel_stack, ET

SEEDS=[11,12,13]; K=E.K; NAMES=C.NAMES
def load(kind): return pickle.load(open(f'results_be/nist_{"dens" if kind=="rho" else "visc"}_records.pkl','rb'))
def meas(kind): return [(r[0],r[1],r[2],r[3],r[5],r[4]) for r in pickle.load(open('results_be/coauthor_records.pkl','rb'))[kind]]
# ---------------- zero-fit ideal mixing
def ideal(kind,recs):
    if kind=='rho': return np.array([E.ideal_density(r[4],r[2]) for r in recs])
    p=E.prior_vec('mu'); return np.array([E.predict(p,r[4],r[2],'mu') for r in recs])
def zero(kind):
    return lambda tr:(lambda te:ideal(kind,te))
def residual_ml(kind,mk):
    """physics-informed baseline: ML on the log-residual from zero-fit ideal mixing."""
    def f(tr):
        res=np.log([r[3] for r in tr])-np.log(ideal(kind,tr))
        m=mk().fit(np.hstack([X_ml(tr),np.log(ideal(kind,tr))[:,None]]),res)
        def pred(te):
            b=np.log(ideal(kind,te)); return np.exp(b+m.predict(np.hstack([X_ml(te),b[:,None]])))
        return pred
    return f
# ---------------- proposed model and ablations
def rho_model(screen=True,pairs=True,bounds=True,prior=True):
    def f(tr):
        if screen: tr,_=RH.screen(tr,0.12)
        w=RH.fit_bounded(tr,1e-5,0.2,3e-4,pairs=pairs,bounds=bounds,prior=prior)
        return lambda te:np.array([E.predict(w,r[4],r[2],'rho') for r in te])
    return f
def mu_model(prior=True,pairs=True,resid=True):
    kw=dict(prior=prior,pairs=pairs)
    def f(tr):
        wp=H.phys_fit(tr,**kw)
        if not resid: return lambda te:np.exp(H.pp(wp,te))
        ids=sorted(set(r[0] for r in tr)); sh=ids[:]; np.random.RandomState(0).shuffle(sh); fo={s:i%5 for i,s in enumerate(sh)}
        oof=np.zeros(len(tr))
        for k in range(5):
            a=[r for r in tr if fo[r[0]]!=k]; b=[i for i,r in enumerate(tr) if fo[r[0]]==k]
            oof[b]=H.pp(H.phys_fit(a,**kw),[tr[i] for i in b])
        m=RF().fit(np.hstack([X_ml(tr),oof[:,None]]),np.log([r[3] for r in tr])-oof)
        def pred(te):
            base=H.pp(wp,te); return np.exp(base+m.predict(np.hstack([X_ml(te),base[:,None]])))
        return pred
    return f
OURS='IntelliSalt'
def models(kind):
    return {'Ideal mixing (zero-fit)':zero(kind),'Family mean':fam_mean(kind),'Random forest':ml(kind,RF),'XGBoost':ml(kind,XG),'MLP':ml(kind,MLP),
            'Ideal + RF residual':residual_ml(kind,RF),'Ideal + XGB residual':residual_ml(kind,XG),
            'Extra trees':ml(kind,ET),
            'Physics-structured':rho_model() if kind=='rho' else mu_model(),
            OURS:selected_model(kind)}
def ablations(kind):
    """descriptor toggle on the selected model (the other ablations are the comparators in models())"""
    if kind=='rho': return {'with descriptors':sel_stack(kind,0.7,True)}
    return {'without descriptors':sel_stack(kind,1.0,False)}
def folds(d,seed):
    ids=sorted(set(r[0] for r in d)); sh=ids[:]; np.random.RandomState(seed).shuffle(sh); return {s:i%5 for i,s in enumerate(sh)}
def run_cv(kind):
    d=load(kind); allm={**models(kind),**ablations(kind)}; P={n:np.zeros((3,len(d))) for n in allm}
    for si,seed in enumerate(SEEDS):
        fo=folds(d,seed)
        for f in range(5):
            tr=[r for r in d if fo[r[0]]!=f]; ix=[i for i,r in enumerate(d) if fo[r[0]]==f]; te=[d[i] for i in ix]
            for n,mk in allm.items(): P[n][si,ix]=mk(tr)(te)
        print(kind,'seed',seed,'done',flush=True)
    y=np.array([r[3] for r in d]); fam=np.array([r[1] for r in d]); sid=np.array([r[0] for r in d]); log=kind=='mu'
    S={}
    for n,p in P.items():
        per=[metrics(y,p[s],log) for s in range(3)]
        m={k:(float(np.mean([q[k] for q in per])),float(np.std([q[k] for q in per]))) for k in per[0]}
        ape=np.abs(p-y)/y*100
        m['fam']={f:float(np.median(ape[:,fam==f])) for f in sorted(set(fam))}
        m['famP90']={f:float(np.percentile(ape[:,fam==f],90)) for f in sorted(set(fam))}
        S[n]=m
    # paired Wilcoxon on per-system error (median over records, mean over 3 repeats)
    us=sorted(set(sid))
    def per_sys(p):
        ape=np.abs(p-y)/y*100
        return np.array([np.mean([np.median(ape[s,sid==u]) for s in range(3)]) for u in us])
    a=per_sys(P[OURS]); W={}
    for n in models(kind):
        if n==OURS: continue
        b=per_sys(P[n]); W[n]=(float(wilcoxon(a,b).pvalue),float((a<b).mean()*100),len(us))
    pickle.dump(dict(summary=S,wilcoxon=W,pred=P,y=y,fam=fam,sid=sid),open(f'results_be/rev_{kind}.pkl','wb'))
    for n,m in S.items(): print('%-36s med %.2f±%.2f mape %.1f p90 %.1f w10 %.1f R2 %.3f %s'%(n,*m['MedAPE'],m['MAPE'][0],m['P90'][0],m['Within10'][0],m['R2_log' if log else 'R2'][0],{k:round(v,1) for k,v in m['fam'].items()}))
    for n,v in W.items(): print('  wilcoxon vs %-26s p=%.2e better on %.0f%% of %d'%(n,*v))
# ---------------- transfer tests
def ncomp(x): return int((x>1e-6).sum())
def pairs_of(x): i=np.nonzero(x>1e-6)[0]; return [(a,b) for k,a in enumerate(i) for b in i[k+1:]]
def score(y,p):
    a=np.abs(p-y)/y*100
    return dict(n=len(y),MedAPE=float(np.median(a)),MAPE=float(a.mean()),P90=float(np.percentile(a,90)),W10=float((a<10).mean()*100))
def sys_boot(sid,ape_a,ape_b,n=4000,seed=0):
    """system-level bootstrap CI of median(ape_a)-median(ape_b)"""
    rng=np.random.default_rng(seed); us=np.unique(sid); ix=[np.nonzero(sid==u)[0] for u in us]; d=[]
    for _ in range(n):
        s=np.concatenate([ix[j] for j in rng.integers(0,len(us),len(us))]); d.append(np.median(ape_a[s])-np.median(ape_b[s]))
    return tuple(float(v) for v in np.percentile(d,[2.5,97.5]))
def run_transfer():
    R={}
    for kind in ['rho','mu']:
        nist=load(kind); te=meas(kind); y=np.array([r[3] for r in te]); sid=np.array([r[0] for r in te])
        fitted={n:mk(nist) for n,mk in models(kind).items() if n!='Family mean'}
        pred={n:np.asarray(f(te)) for n,f in fitted.items()}
        tr_pairs={q for r in nist for q in pairs_of(r[4])}
        in_nist=np.array([any(np.abs(q[4]-r[4]).max()<0.02 for q in nist) for r in te])
        nc=np.array([ncomp(r[4]) for r in te]); qw=np.array([r[5] for r in te])
        subsets={'all':np.ones(len(te),bool),'not in NIST':~in_nist,'2 comp':nc==2,'3 comp':nc==3,'4-5 comp':nc>=4,
                 'fit quality high (w=1)':qw>=0.99,'fit quality medium (w=0.7-0.8)':(qw>0.5)&(qw<0.99),'fit quality low (w=0.4)':qw<=0.5}
        for t,m in subsets.items():
            if m.sum()==0: continue
            for n,p in pred.items(): R[(kind,'measured',t,n)]={**score(y[m],p[m]),'nsys':len(set(sid[m]))}
        ape={n:np.abs(p-y)/y*100 for n,p in pred.items()}
        for n in pred:
            if n!=OURS: R[(kind,'boot',n)]=sys_boot(sid,ape[OURS],ape[n])
        comps={r[0]:r[4] for r in te}
        R[(kind,'pairs_measured')]=(sum(1 for x in comps.values() for q in pairs_of(x) if q not in tr_pairs),sum(len(pairs_of(x)) for x in comps.values()),
              sum(1 for x in comps.values() if any(q not in tr_pairs for q in pairs_of(x))),len(comps))
        # component-count extrapolation
        tr=[r for r in nist if ncomp(r[4])<=2]; t3=[r for r in nist if ncomp(r[4])==3]; y3=np.array([r[3] for r in t3])
        for n,mk in models(kind).items():
            if n!='Family mean': R[(kind,'extrap3',n)]={**score(y3,np.asarray(mk(tr)(t3))),'nsys':len({r[0] for r in t3})}
        tp={q for r in tr for q in pairs_of(r[4])}; c3={r[0]:r[4] for r in t3}
        R[(kind,'pairs_extrap3')]=(sum(1 for x in c3.values() for q in pairs_of(x) if q not in tp),sum(len(pairs_of(x)) for x in c3.values()),
              sum(1 for x in c3.values() if any(q not in tp for q in pairs_of(x))),len(c3))
        # leave-one-salt-out
        names=['Ideal mixing (zero-fit)','Random forest','XGBoost','Ideal + XGB residual','Extra trees','Physics-structured',OURS]
        acc={n:[] for n in names}; yy=[]; salt=[]
        for i in range(K):
            tr=[r for r in nist if r[4][i]<=1e-6]; t=[r for r in nist if r[4][i]>1e-6]
            if not t: continue
            for n in names: acc[n]+=list(models(kind)[n](tr)(t))
            yy+=[r[3] for r in t]; salt+=[i]*len(t)
        yy=np.array(yy); salt=np.array(salt)
        for n in names:
            p=np.array(acc[n]); R[(kind,'loso',n)]=score(yy,p)
            a=np.abs(p-yy)/yy*100; R[(kind,'loso_salt',n)]={NAMES[i]:float(np.median(a[salt==i])) for i in np.unique(salt)}
        print(kind,'transfer done',flush=True)
    pickle.dump(R,open('results_be/rev_transfer.pkl','wb'))
    for k,v in R.items():
        if k[1]!='loso_salt': print(k,{a:round(b,2) for a,b in v.items()} if isinstance(v,dict) else v)
# ---------------- accuracy of the delivered closed forms (held-out systems)
def run_equations():
    R={}
    for kind in ['rho','mu']:
        d=load(kind); fo=folds(d,11); y=np.array([r[3] for r in d]); head=np.zeros(len(d)); eq=np.zeros(len(d)); refit=np.zeros(len(d)); inside=np.zeros(len(d),bool)
        for f in range(5):
            tr=[r for r in d if fo[r[0]]!=f]; ix=[i for i,r in enumerate(d) if fo[r[0]]==f]; te=[d[i] for i in ix]
            pred=selected_model(kind)(tr); head[ix]=pred(te)
            bys=collections.defaultdict(list)
            for i in ix: bys[d[i][0]].append(i)
            for s,ii in bys.items():
                x=d[ii[0]][4]; present=np.nonzero(x>1e-6)[0]
                lo=M.liquidus_estimate(x)+10; hi=min(C.SALTS[j].Td for j in present)-20
                if hi<lo+30: lo,hi=min(d[i][2] for i in ii),max(d[i][2] for i in ii)+30
                Tg=np.linspace(lo,hi,25); g=pred([(s,d[ii[0]][1],T,1.0,x) for T in Tg]); T=np.array([d[i][2] for i in ii])
                if kind=='rho': c=np.polyfit(Tg,g,1); eq[ii]=np.polyval(c,T); gfit=np.polyval(c,Tg)
                else: c=np.polyfit(1/Tg,np.log(g),1); eq[ii]=np.exp(np.polyval(c,1/T)); gfit=np.exp(np.polyval(c,1/Tg))
                inside[ii]=(T>=lo)&(T<=hi); refit[ii]=np.median(np.abs(gfit-g)/g*100)
        fam=np.array([r[1] for r in d])
        for tag,m in [('all',np.ones(len(d),bool)),('inside window',inside),('outside window',~inside)]:
            R[(kind,tag)]=dict(head=score(y[m],head[m]),equation=score(y[m],eq[m]))
        R[(kind,'refit')]={f:(float(np.median(refit[fam==f])),float(np.percentile(refit[fam==f],90))) for f in sorted(set(fam))}
        R[(kind,'fam_equation_inside')]={f:(float(np.median(np.abs(eq-y)[(fam==f)&inside]/y[(fam==f)&inside]*100)) if ((fam==f)&inside).any() else None, int(((fam==f)&inside).sum())) for f in sorted(set(fam))}
        R[(kind,'frac_inside')]=float(inside.mean()*100)
    pickle.dump(R,open('results_be/rev_equations.pkl','wb'))
    for k,v in R.items(): print(k,v)
if __name__=='__main__':
    a=sys.argv[1]
    if a in('rho','mu'): run_cv(a)
    elif a=='transfer': run_transfer()
    else: run_equations()
