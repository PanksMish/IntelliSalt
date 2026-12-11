"""Third-round checks. Usage: python extra_checks.py {nist|gp|literature|design|external|scenarios|coauthor}
Writes results_be/extra_<part>.pkl. Needs the rev_rho/rev_mu results and eq_model.pkl."""
import sys,pickle,warnings,json
import numpy as np
warnings.filterwarnings('ignore')
import eqmodel as E, eqmodel_cpk as P, eq_model as M, eval_cpk as CPK
from eval_baselines import metrics,X_ml
from intellisalt import chem as C, selected as SEL
NAMES=list(C.NAMES); K=C.K; SEEDS=[11,12,13]
def load(kind): return pickle.load(open(f'results_be/nist_{"dens" if kind=="rho" else "visc"}_records.pkl','rb'))
def pure(kind,i,T):
    x=np.zeros(K); x[i]=1.0
    return float(SEL.ideal(kind,[('p','',float(T),1.0,x)])[0])
def linear(kind,recs):
    """zero-fit mole-fraction average of the tabulated pure-salt property"""
    return np.array([sum(r[4][i]*pure(kind,i,r[2]) for i in np.nonzero(r[4])[0]) for r in recs])
def vec(d):
    x=np.zeros(K)
    for n,v in d.items(): x[NAMES.index(n)]=v
    return x/x.sum()
def med(y,p): return float(np.median(np.abs(p-y)/y*100))

def nist():
    out={}
    for kind in ['rho','mu']:
        d=load(kind); R=pickle.load(open(f'results_be/rev_{kind}.pkl','rb'))
        y=R['y']; sid=R['sid']; nc=np.array([int((r[4]>0).sum()) for r in d])
        o={'linear':metrics(y,linear(kind,d),kind=='mu'),'mixtures':{},'ci':{},'n_mix':int((nc>1).sum()),'sys_mix':len(set(sid[nc>1]))}
        for n,p in R['pred'].items():
            per=[metrics(y[nc>1],p[s][nc>1],kind=='mu') for s in range(3)]
            o['mixtures'][n]={k:float(np.mean([q[k] for q in per])) for k in ['MedAPE','MAPE','P90']}
        # bootstrap over systems (records within a system are not independent)
        ids=np.unique(sid); idx=[np.nonzero(sid==u)[0] for u in ids]; rng=np.random.RandomState(0)
        draws=[np.concatenate([idx[j] for j in rng.randint(0,len(ids),len(ids))]) for _ in range(2000)]
        for n in ['IntelliSalt','Physics-structured','Ideal + RF residual','Ideal + XGB residual','Extra trees']:
            a=np.abs(R['pred'][n]-y[None,:])/y[None,:]*100
            v=[np.mean([np.median(a[s][ix]) for s in range(3)]) for ix in draws]
            o['ci'][n]=[float(np.percentile(v,2.5)),float(np.percentile(v,97.5))]
        # per-system error summary (one value per composition)
        a=(np.abs(R['pred']['IntelliSalt']-y[None,:])/y[None,:]*100).mean(0)
        s=np.array([np.median(a[j]) for j in idx]); o['per_system']=dict(median=float(np.median(s)),p90=float(np.percentile(s,90)),n=len(s))
        out[kind]=o
    return out

def gp_fit_predict(kind,train,test):
    """Gaussian process on the log-residual from ideal mixing (GP with a physical mean)."""
    from sklearn.gaussian_process import GaussianProcessRegressor as GP
    from sklearn.gaussian_process.kernels import ConstantKernel as Ck, Matern, WhiteKernel
    from sklearn.preprocessing import StandardScaler
    bt=np.log(SEL.ideal(kind,train)); be=np.log(SEL.ideal(kind,test))
    Z=np.hstack([X_ml(train),bt[:,None]]); Zt=np.hstack([X_ml(test),be[:,None]]); res=np.log([r[3] for r in train])-bt
    sc=StandardScaler().fit(Z); A=sc.transform(Z)
    k=Ck(0.05,(1e-4,1e2))*Matern(3.0,(1e-1,1e3),nu=1.5)+WhiteKernel(1e-4,(1e-7,1e0))
    sub=np.random.RandomState(0).choice(len(train),min(500,len(train)),replace=False)
    kern=GP(k,normalize_y=True,random_state=0).fit(A[sub],res[sub]).kernel_
    m=GP(kern,normalize_y=True,optimizer=None).fit(A,res)
    return np.exp(be+np.clip(m.predict(sc.transform(Zt)),-5,5))

def gp():
    from scipy.stats import wilcoxon
    out={}
    for kind in ['rho','mu']:
        d=load(kind); y=np.array([r[3] for r in d]); sid=np.array([r[0] for r in d])
        key=[tuple(np.nonzero(r[4]>1e-6)[0]) for r in d]; mix=np.array([len(k)>1 for k in key])
        P1=np.zeros((3,len(d))); P2=np.full((3,len(d)),np.nan)
        for si,seed in enumerate(SEEDS):
            ids=sorted(set(r[0] for r in d)); sh=ids[:]; np.random.RandomState(seed).shuffle(sh); fo={s:i%5 for i,s in enumerate(sh)}
            ks=sorted({k for k in key if len(k)>1}); np.random.RandomState(seed).shuffle(ks); fc={k:i%5 for i,k in enumerate(ks)}
            for f in range(5):
                for P_,fa in [(P1,np.array([fo[s] for s in sid])),(P2,np.array([fc.get(k,-1) for k in key]))]:
                    te=np.nonzero(fa==f)[0]
                    P_[si,te]=gp_fit_predict(kind,[r for r,q in zip(d,fa) if q!=f],[d[i] for i in te])
            print(kind,'seed',seed,flush=True)
        R=pickle.load(open(f'results_be/rev_{kind}.pkl','rb'))
        def summ(P_,m):
            per=[metrics(y[m],P_[s][m],kind=='mu') for s in range(3)]
            return {k:float(np.mean([q[k] for q in per])) for k in ['MedAPE','MAPE','P90','Within10']}
        def per_sys(P_,m,groups):
            a=np.abs(P_[:,m]-y[m])/y[m]*100; g=groups[m]
            return np.array([np.mean([np.median(a[s,g==u]) for s in range(3)]) for u in np.unique(g)])
        a=per_sys(R['pred']['IntelliSalt'],np.ones(len(d),bool),sid); b=per_sys(P1,np.ones(len(d),bool),sid)
        # held-out combinations: the selected model is refitted with the same folds
        PI=np.full((3,len(d)),np.nan)
        for si,seed in enumerate(SEEDS):
            ks=sorted({k for k in key if len(k)>1}); np.random.RandomState(seed).shuffle(ks); fc={k:i%5 for i,k in enumerate(ks)}
            for f in range(5):
                te=[i for i,k in enumerate(key) if fc.get(k,-1)==f]
                PI[si,te]=SEL.selected_model(kind)([r for r,k in zip(d,key) if fc.get(k,-1)!=f])([d[i] for i in te])
        sk=np.array([str(k) for k in key])
        c=per_sys(PI,mix,sk); e=per_sys(P2,mix,sk)
        out[kind]=dict(summary=summ(P1,np.ones(len(d),bool)),combo=summ(P2,mix),pred=P1,
                       wil=(float(wilcoxon(a,b).pvalue),float((a<b).mean()*100)),wil_combo=(float(wilcoxon(c,e).pvalue),float((c<e).mean()*100)))
        out[kind]['transfer']=gp_transfer(kind,d)
    return out

def gp_transfer(kind,d):
    """The same GP on the literature set, on three-salt systems (trained on one and two) and leaving one salt out."""
    import revision_eval as RE
    res={}
    def run(tr,te): return RE.score(np.array([r[3] for r in te]),gp_fit_predict(kind,tr,te))
    res['literature']=run(d,RE.meas(kind))
    res['extrap3']=run([r for r in d if RE.ncomp(r[4])<=2],[r for r in d if RE.ncomp(r[4])==3])
    yy=[];pp=[]
    for i in range(K):
        tr=[r for r in d if r[4][i]<=1e-6]; te=[r for r in d if r[4][i]>1e-6]
        if te: pp+=list(gp_fit_predict(kind,tr,te)); yy+=[r[3] for r in te]
    res['loso']=RE.score(np.array(yy),np.array(pp))
    return res

SOURCES=[('Gomez et al. 2013',1,6),('Zhang et al. 2018',7,12),('Kwasi-Effah et al. 2022',13,19),('Ren et al. 2014',20,27),
         ('Fernandez et al. 2014',28,31),('Wang et al. 2013',32,32)]
def source(sid):
    n=int(sid[1:])
    return next(s for s,a,b in SOURCES if a<=n<=b)

def literature(w):
    out={'source':{},'system':{},'cpk_loso':{},'bench':{}}
    co=pickle.load(open('results_be/coauthor_records.pkl','rb'))
    for kind in ['rho','mu']:
        recs=co[kind]; y=np.array([r[3] for r in recs]); X=np.array([r[5] for r in recs]); T=np.array([r[2] for r in recs])
        p=M.predict_property(w,kind,X,T); idl=SEL.ideal(kind,[('q','',float(t),1.0,x) for x,t in zip(X,T)])
        src=np.array([source(r[0]) for r in recs]); sid=np.array([r[0] for r in recs])
        for s,_,_ in SOURCES:
            m=src==s
            if m.sum(): out['source'][kind,s]=dict(n=int(m.sum()),sys=len(set(sid[m])),model=med(y[m],p[m]),ideal=med(y[m],idl[m]))
        for u in sorted(set(sid)):
            m=sid==u
            out['system'][kind,u]=dict(n=int(m.sum()),model=med(y[m],p[m]),ideal=med(y[m],idl[m]),x={NAMES[i]:round(float(X[m][0][i]),3) for i in np.nonzero(X[m][0])[0]},
                                       T=(float(T[m].min()),float(T[m].max())),signed=float(np.median((p[m]-y[m])/y[m]*100)))
    # leave-one-source-out for the properties trained on literature data
    for prop,(lo,hi) in [('Cp',(.85,1.15)),('k',(.6,1.4))]:
        recs=co[prop]; src=np.array([source(r[0]) for r in recs])
        mods={'Table additive':CPK.mk_prior(prop),'IntelliSalt':CPK.mk_prop(prop,lo,hi)}
        for n,mk in mods.items():
            ys=[];ps=[];per={}
            for s in sorted(set(src)):
                tr=[r for r,q in zip(recs,src) if q!=s]; te=[r for r,q in zip(recs,src) if q==s]
                pr=mk(tr)(te); yt=np.array([r[3] for r in te]); per[s]=(len(te),med(yt,pr)); ys+=list(yt); ps+=list(pr)
            ys=np.array(ys);ps=np.array(ps); a=np.abs(ps-ys)/ys*100
            out['cpk_loso'][prop,n]=dict(MedAPE=float(np.median(a)),MAPE=float(a.mean()),P90=float(np.percentile(a,90)),per=per)
    # established salts against published correlations. Solar Salt rho, mu: Nissen's equimolar measurements (300-600 C),
    # written in Celsius as in the Sandia report (the Kelvin form in the 2013 compilation is rounded too coarsely).
    solar_wt={'NaNO3':60,'KNO3':40}; hitec_wt={'NaNO3':7,'NaNO2':40,'KNO3':53}
    def frm_wt(c): return vec({n:v/C.MOLAR_MASS[NAMES.index(n)] for n,v in c.items()})
    eqm=vec({'NaNO3':0.5,'KNO3':0.5})
    t=lambda T:T-273.15
    ref={'Solar Salt':dict(rho=(eqm,lambda T:2090.0-0.636*t(T)),
                           mu=(eqm,lambda T:22.714-0.120*t(T)+2.281e-4*t(T)**2-1.474e-7*t(T)**3),
                           Cp=(frm_wt(solar_wt),lambda T:(1396.044+0.172*T)/1000),k=(frm_wt(solar_wt),lambda T:0.45+0*T),T=(573,873)),
         'Hitec':dict(rho=(frm_wt(hitec_wt),lambda T:2279.799-0.7324*T),mu=(frm_wt(hitec_wt),lambda T:1e3*np.exp(-4.343-2.0143*(np.log(T-273)-5.011))),
                      Cp=(frm_wt(hitec_wt),lambda T:1.560+0*T),k=(frm_wt(hitec_wt),lambda T:0.48+0*T),T=(525,773))}
    for name,r in ref.items():
        T=np.linspace(*r['T'],31); row={'T':r['T']}
        for kind in ['rho','mu']:
            x,f=r[kind]; d=load(kind); present=set(np.nonzero(x)[0])
            held=[q for q in d if set(np.nonzero(q[4])[0])!=present]     # whole salt combination removed
            mh=SEL.fit(kind,held,**SEL.SPEC[kind])
            recs=[('q','',float(a),1.0,x) for a in T]; yref=f(T)
            full=M.predict_property(w,kind,np.tile(x,(len(T),1)),T)
            ho=SEL.predict(kind,mh,recs,SEL.SPEC[kind]['desc'])
            top=max([q[2] for q in d if set(np.nonzero(q[4])[0])==present],default=None)
            row[kind]=dict(full=med(yref,full),held=med(yref,ho),ideal=med(yref,SEL.ideal(kind,recs)),removed=len(d)-len(held),
                           data_Tmax=top,at_ends=[(float(a),float(b),float(c)) for a,b,c in [(T[0],yref[0],ho[0]),(T[-1],yref[-1],ho[-1])]])
        for prop,key in [('Cp','heat_capacity'),('k','thermal_conductivity')]:
            x,f=r[prop]; eq=M.predict_equations(w,{NAMES[i]:float(x[i]) for i in np.nonzero(x)[0]})
            row[prop]=dict(model=med(f(T),np.array([M.evaluate(eq,key,a) for a in T])),table=med(f(T),np.array([float(P.feat(x,False)@P.prior(prop))]*len(T))))
        out['bench'][name]=row
    return out

def design(w):
    import run_design as D   # reruns the screen and gives its grid arrays
    out={}
    # --- uncertainty of the conformal factor, and what it covers
    s_m=D.s_meas; s_n=D.s_nist; rng=np.random.RandomState(0)
    for n,s in [('nist',s_n),('lit',s_m)]:
        b=[np.exp(D.qhat(s[rng.randint(0,len(s),len(s))])) for _ in range(5000)]
        out[n+'_factor_ci']=[float(np.percentile(b,2.5)),float(np.percentile(b,97.5))]
    loo=[s_m[i]<=D.qhat(np.delete(s_m,i)) for i in range(len(s_m))]
    out['lit_loo_coverage']=[int(sum(loo)),len(loo)]
    y=D.y; p=D.p; sid=D.sid; meas=D.meas
    nc=np.array([int((r[5]>0).sum()) for r in meas]); ratio=np.log(y)-np.log(p)
    mats=D.M
    X=np.array([r[5] for r in meas]); T=np.array([r[2] for r in meas])
    recs=[('q','',float(t),1.0,x) for x,t in zip(X,T)]
    base=np.log(SEL.ideal('mu',recs)); F=SEL.features(recs,base,SEL.SPEC['mu']['desc'])
    trees=np.stack([base+t.predict(F) for t in w['model_mu'].estimators_]); sd=trees.std(0)
    bounds={'NIST conformal factor':ratio<=np.log(D.cal['factor_nist']),'fixed 20% margin':ratio<=np.log(1.2),
            'fixed 50% margin':ratio<=np.log(1.5),'2 s.d. of the trees':ratio<=2*sd}
    out['coverage']={n:dict(records=float(v.mean()*100),two=float(v[nc==2].mean()*100),three=float(v[nc==3].mean()*100),fourfive=float(v[nc>=4].mean()*100)) for n,v in bounds.items()}
    # coverage of the system score (median log-residual of a system), the quantity the conformal factor is calibrated on
    limit={'NIST conformal factor':np.log(D.cal['factor_nist'])+0*y,'fixed 20% margin':np.log(1.2)+0*y,'fixed 50% margin':np.log(1.5)+0*y,'2 s.d. of the trees':2*sd}
    for n,l in limit.items(): out['coverage'][n]['system_score']=float(np.mean([np.median((ratio-l)[sid==u])<=0 for u in np.unique(sid)])*100)
    out['mean_multiplier_2sd']=float(np.median(np.exp(2*sd)))
    # --- viscosity at storage temperatures and sensitivity of the screen
    picks=D.out['picks']['measured-calibrated bound']
    solar=vec({'NaNO3':60/C.MOLAR_MASS[NAMES.index('NaNO3')],'KNO3':40/C.MOLAR_MASS[NAMES.index('KNO3')]})
    comps={n:vec(d['composition']) for n,d in picks.items()}
    comps['point optimum']=vec(D.out['picks']['point prediction']['max energy density']['composition']); comps['Solar Salt']=solar
    out['operating']={}
    for n,x in comps.items():
        Ts=np.array([563.15,838.15]); mu=M.predict_property(w,'mu',np.tile(x,(2,1)),Ts)
        Tl=M.liquidus_estimate(x); g=np.arange(np.ceil(Tl),851.0,1.0); mg=M.predict_property(w,'mu',np.tile(x,(len(g),1)),g)
        def cross(f):
            ok=g[mg*f<=10]; return float(ok.min()) if len(ok) else None
        out['operating'][n]=dict(x={NAMES[i]:round(float(x[i]),2) for i in np.nonzero(x)[0]},Tliq=float(Tl),mu290=float(mu[0]),mu565=float(mu[1]),
                                 T10_point=cross(1.0),T10_bound=cross(D.cal['factor_meas']))
    Xs,Tls,Tds=D.Xs,D.Tls,D.Tds; q=D.cal['factor_meas']
    sens={}
    for dTl,dTd in [(0,0),(85,0),(0,50),(85,50)]:
        Tl=Tls+dTl; Td=Tds-dTd; ok=(Td-Tl>=300)&(Tl<=800)&(Td>=750 if dTd else Td>=800)
        mu=M.predict_property(w,'mu',Xs[ok],Tl[ok]+85) if ok.sum() else np.array([])
        sens[f'Tliq+{dTl}, Td-{dTd}']=dict(point=int((mu<=10).sum()),bound=int((mu*q<=10).sum()))
    out['sensitivity']=sens
    return out

def external(w):
    """Candidates and published values near them (sources in refs of the paper; values typed from the sources).
    Nothing here was used for training or model selection."""
    MW={'NaNO3':84.995,'KNO3':101.103,'LiNO3':68.946}
    def mu_(x,T): return M.predict_property(w,'mu',np.tile(x,(len(T),1)),T)
    def rho_(x,T): return M.predict_property(w,'rho',np.tile(x,(len(T),1)),T)
    def cp_(x,T): return float(P.feat(x,False)@w['Cp'])*w['Cp_scale']*(1+M.FAM_CP_SLOPE['nitrate']*(T-M.TREF))
    def from_wt(d): return vec({k:v/MW[k] for k,v in d.items()})
    out={}
    # density: Bradshaw SAND2009-8221, ternary 18/45/37 Na/K/Li, rho = 2.0777 - 0.7352e-3 T[C] g/cm3, 150-500 C
    tern=vec({'NaNO3':.18,'KNO3':.45,'LiNO3':.37}); T=np.arange(150,501,50)+273.15; y=2077.7-0.7352*(T-273.15)
    ide=SEL.ideal('rho',[('q','',float(t),1.0,tern) for t in T])
    out['density']={n:(float(np.mean(np.abs(p-y)/y*100)),float(np.max(np.abs(p-y)/y*100))) for n,p in [('model',rho_(tern,T)),('ideal',ide)]}
    # liquid Cp at 400 C: Coscia et al. 2013, mol% Li:Na:K, J/g/K
    cos={(10,40,50):1.53,(20,30,50):1.54,(30,21,49):1.59,(35,20,45):1.62,(38,15,47):1.63,(100,0,0):1.84,(0,100,0):1.51,(0,0,100):1.31}
    out['cp']={str(k):(m,cp_(vec({'LiNO3':k[0],'NaNO3':k[1],'KNO3':k[2]}),673.15)) for k,m in cos.items()}
    # viscosity: Henriquez et al. 2024, 30/57/13 wt% Li/K/Na, cP; their Solar Salt against the Sandia correlation
    hen=from_wt({'LiNO3':30,'KNO3':57,'NaNO3':13}); T=np.array([150,170,200,230,260,300])+273.15
    out['viscosity']=dict(T_K=T.tolist(),published=[20.4,13.81,9.78,8.74,8.55,7.13],model=mu_(hen,T).tolist())
    t=np.array([200,230,260,300.]); out['their_solar']=dict(published=[6.7,5.51,4.83,4.68],
        sandia=(22.714-0.120*t+2.281e-4*t**2-1.474e-7*t**3).tolist())
    # melting: Benages-Vilau et al. 2016 NaNO3-KNO3 liquidus (K) against mole fraction KNO3
    xk=np.linspace(0,1,11); Tm=[581,567,545,535,503,492,505,530,554,586,610]
    out['liquidus_binary']={str(a):(float(np.interp(a,xk,Tm)),M.liquidus_estimate(vec({'NaNO3':1-a,'KNO3':a}))) for a in [0.55,0.15]}
    out['melting_ternary']={'Bradshaw2008 18/52/30':(393.15,M.liquidus_estimate(vec({'NaNO3':.18,'KNO3':.52,'LiNO3':.30}))),
        'Wang2012':(391.15,M.liquidus_estimate(from_wt({'LiNO3':25.9,'NaNO3':20.06,'KNO3':54.1}))),
        'Henriquez2024':(398.15,M.liquidus_estimate(hen)),
        'Mohammad2017 (STA, same composition)':(395.95,M.liquidus_estimate(hen))}
    # candidates: lithium raw-material cost (USGS Li2CO3, USD/t) and the 708 K limit of Wang et al. 2012
    cand={'point':({'NaNO3':.30,'KNO3':.25,'LiNO3':.45},840),'maxEv':({'NaNO3':.65,'LiNO3':.35},840),
          'widest':({'NaNO3':.45,'KNO3':.55},850),'lowmu':({'NaNO3':.85,'KNO3':.15},850)}
    out['candidates']={}
    for n,(d,Td) in cand.items():
        x=vec(d); Tl=M.liquidus_estimate(x); e=cp_(x,Tl+85)*(Td-Tl)/3600
        wl=d.get('LiNO3',0)*MW['LiNO3']/sum(d[k]*MW[k] for k in d)
        kg={p:wl*73.89/(2*MW['LiNO3'])*p/1000 for p in [9000,63700]}
        out['candidates'][n]=dict(wLiNO3=wl,usd_per_kg=kg,usd_per_kWh={p:v/e for p,v in kg.items()},kWh_per_kg=e,window_at_708K=708-Tl)
    import os
    src=open('run_design.py').read().replace("'results_be/design.pkl','wb'","os.devnull,'wb'").split("if __name__")[0]
    g={'os':os,'__name__':'screen'}; exec(compile('import os\n'+src,'run_design','exec'),g)
    li=g['Xs'][:,NAMES.index('LiNO3')]>0; out['li_free']={}
    for a,f in [('point',1.0),('nist',g['cal']['factor_nist']),('literature',g['cal']['factor_meas'])]:
        for lab,sel in [('all',g['mu']*f<=10),('Li-free',(g['mu']*f<=10)&~li)]:
            ii=np.nonzero(sel)[0]; i=ii[np.argmax(g['Ev'][ii])]
            out['li_free'][f'{a}, {lab}']=({NAMES[j]:round(float(g['Xs'][i,j]),2) for j in np.nonzero(g['Xs'][i])[0]},float(g['Ev'][i]),len(ii))
    return out

def scenarios(w):
    """Re-run the screen under published-data scenarios. A: as in the paper. B: measured NaNO3-KNO3 liquidus (Benages-Vilau 2016)
    for pure binaries. C: B plus Li-containing liquidus lowered by the median error on three published Li-Na-K melting points.
    D: B plus a 708 K stability limit for Li-containing salts (Wang et al. 2012). E: C and D are not combined (D removes Li)."""
    import os
    src=open('run_design.py').read().replace("'results_be/design.pkl','wb'","os.devnull,'wb'").split("if __name__")[0]
    g={'os':os,'__name__':'screen'}; exec(compile('import os\n'+src,'run_design','exec'),g)
    X,Tl0,Td0=g['X'],g['Tl'],g['Td']; cal=g['cal']; names=g['names']
    iN,iK,iL=names.index('NaNO3'),names.index('KNO3'),names.index('LiNO3')
    xk=np.linspace(0,1,11); Tm=np.array([581,567,545,535,503,492,505,530,554,586,610.])
    binary=(X[:,iN]+X[:,iK]>0.999)&(X[:,iN]>0)&(X[:,iK]>0)
    hasLi=X[:,iL]>0
    off=float(np.median([393.15-486.72,391.15-471.25,398.15-477.95]))   # published minus estimate
    TlB=Tl0.copy(); TlB[binary]=np.interp(X[binary,iK],xk,Tm)
    TlC=TlB.copy(); TlC[hasLi]+=off
    TdD=Td0.copy(); TdD[hasLi]=np.minimum(TdD[hasLi],708.)
    TdE=Td0.copy(); TdE[hasLi]=np.minimum(TdE[hasLi],803.)   # 1 % mass loss of the Li-Na-K ternary in the co-author TGA (T1pct 529.85 C)
    scen={'A paper':(Tl0,Td0),'B measured NaNO3-KNO3 liquidus':(TlB,Td0),'C B + Li liquidus lowered':(TlC,Td0),'D B + Li limit 708 K':(TlB,TdD),'E B + Li limit 803 K':(TlB,TdE)}
    out={'li_offset_K':off}
    for n,(Tl,Td) in scen.items():
        pre=(Td>=800)&(Tl<=800)&(Td-Tl>=300); Xs,Tls,Tds=X[pre],Tl[pre],Td[pre]; Top=Tls+85
        mu=M.predict_property(w,'mu',Xs,Top); rho=M.predict_property(w,'rho',Xs,Top)
        cp=np.array([P.feat(x,False)@w['Cp'] for x in Xs])*w['Cp_scale']*(1+M.FAM_CP_SLOPE['nitrate']*(Top-M.TREF))
        Ev=rho*cp*(Tds-Tls)/1000; r={}
        for b,f in [('point',1.0),('NIST bound',cal['factor_nist']),('literature bound',cal['factor_meas'])]:
            ii=np.nonzero(mu*f<=10)[0]
            if len(ii)==0: r[b]=dict(n=0); continue
            def d(i): return dict(x={names[j]:round(float(Xs[i,j]),2) for j in np.nonzero(Xs[i])[0]},Tliq=float(Tls[i]),window=float(Tds[i]-Tls[i]),mu=float(mu[i]),Ev=float(Ev[i]))
            r[b]=dict(n=int(len(ii)),n_Li=int((Xs[ii,iL]>0).sum()),maxEv=d(ii[np.argmax(Ev[ii])]),widest=d(ii[np.argmax((Tds-Tls)[ii])]),lowmu=d(ii[np.argmin(mu[ii])]))
        out[n]=r
    return out

def coauthor(w=None):
    """DSC and TGA curves supplied by a co-author (data/coauthor_dsc_tga.xlsx) against the ideal liquidus estimate.
    Provenance, heating rate and atmosphere are not recorded in the file."""
    import pandas as pd
    f='data/coauthor_dsc_tga.xlsx'
    def load(sheet,hdr):
        raw=pd.read_excel(f,sheet_name=sheet,header=None); names=raw.iloc[hdr[0]].dropna().tolist(); out={}
        for i,n in enumerate(names):
            d=raw.iloc[hdr[1]:,[2*i,2*i+1]].dropna(); d.columns=['Tc','y']; out[n]=d.astype(float).reset_index(drop=True)
        return out
    dsc=load('DSC_Data',(2,4)); tga=load('TGA_Data',(0,2))
    comp={'Solar salt':{'NaNO3':60,'KNO3':40},'LiNaKNO3':{'LiNO3':30,'NaNO3':18,'KNO3':52},'NaKCsNO3':{'NaNO3':20,'KNO3':24,'CsNO3':56},
     'NaKCaNO3':{'NaNO3':48,'KNO3':36,'Ca(NO3)2':16},'LiNaKCsNO3':{'LiNO3':18,'NaNO3':12,'KNO3':25,'CsNO3':45},
     'LiNaKCsCaNO3':{'LiNO3':8,'NaNO3':6,'KNO3':23,'CsNO3':44,'Ca(NO3)2':19}}
    MW={'NaNO3':84.995,'KNO3':101.103,'LiNO3':68.946,'CsNO3':194.91,'Ca(NO3)2':164.088}
    out={'dsc':[],'tga':[]}
    for n in comp:
        x=vec({k:v/MW[k] for k,v in comp[n].items()}); est=float(M.liquidus_estimate(x))-273.15
        T=dsc[n].Tc.values; y=dsc[n].y.values
        dev=np.abs(y-np.interp(T,[T[0],T[-1]],[np.median(y[:10]),np.median(y[-10:])])); ip=int(np.argmax(dev)); base=np.median(y[:10])
        sl=np.gradient(y,T); ir=int(np.argmax(sl[:ip+1])); onset=T[ir]-(y[ir]-base)/sl[ir]
        after=np.where(dev[ip:]<0.1*dev[ip])[0]; end=T[ip+after[0]] if len(after) else float('nan')
        out['dsc'].append((n,round(est,1),round(float(onset),1),round(float(T[ip]),1),round(float(end),1)))
        T=tga[n].Tc.values; r=tga[n].y.values/np.median(tga[n].y.values[:20])*100
        cr=lambda th:(float(T[np.where(r<=th)[0][0]]) if (r<=th).any() else float('nan'))
        out['tga'].append((n,cr(99),cr(98),cr(95),round(float(100-r[-1]),1)))
    return out

if __name__=='__main__':
    part=sys.argv[1]
    if part=='nist': out=nist()
    elif part=='gp': out=gp()
    else: out={'literature':literature,'design':design,'external':external,'scenarios':scenarios,'coauthor':coauthor}[part](M.load_model())
    pickle.dump(out,open(f'results_be/extra_{part}.pkl','wb'))
    if part!='gp': print(json.dumps({str(k):v for k,v in out.items()},default=lambda o:o.item() if hasattr(o,'item') else str(o),indent=None) if part=='design' else '')
    if part in('external','scenarios','coauthor'):
        for k,v in out.items(): print(k,v)
    if part=='nist':
        for k,v in out.items(): print(k,json.dumps(v,default=float))
    if part=='literature':
        for sec,v in out.items():
            print('##',sec)
            for k,q in v.items(): print(k,q)
    if part=='gp':
        for k,v in out.items(): print(k,v['summary'],'\n combo',v['combo'],'\n paired IS vs GP (p, % systems IS better)',v['wil'],v['wil_combo'],'\n transfer',v['transfer'])
