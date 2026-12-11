"""Design screening with the paper's own property model (revision).
Exhaustive grid over nitrate/nitrite mixtures with viscosity data; constraints: mu<=10 mPa.s at T_liq+85 K,
T_d>=800 K (lowest component table value), T_liq<=800 K, window>=300 K. Split-conformal one-sided margin on ln(mu),
calibrated on system-level held-out residuals. Writes results_be/design.pkl."""
import pickle,itertools,numpy as np,pandas as pd,warnings
warnings.filterwarnings('ignore')
import eqmodel as E, eqmodel_cpk as P, eq_model as M
from intellisalt import chem as C
K=C.K; names=[s.name for s in C.SALTS]
SALTS=['NaNO3','KNO3','LiNO3','Ca(NO3)2','NaNO2','KNO2','CsNO3']   # Mg(NO3)2 excluded: no viscosity data
w=M.load_model()
# ---- calibration
def qhat(s,alpha=0.1):
    s=np.sort(s); n=len(s); k=int(np.ceil((n+1)*(1-alpha))); return float(s[min(k,n)-1])
def sys_scores(sid,y,p):
    return {u:float(np.median(np.log(y[sid==u])-np.log(p[sid==u]))) for u in np.unique(sid)}
R=pickle.load(open('results_be/rev_mu.pkl','rb'))
nit=R['fam']=='nitrate'
S=[sys_scores(R['sid'][nit],R['y'][nit],R['pred']['IntelliSalt'][s][nit]) for s in range(3)]
s_nist=np.array([np.mean([d[u] for d in S]) for u in S[0]])
meas=pickle.load(open('results_be/coauthor_records.pkl','rb'))['mu']
y=np.array([r[3] for r in meas]); p=M.predict_property(w,'mu',np.array([r[5] for r in meas]),np.array([r[2] for r in meas])); sid=np.array([r[0] for r in meas])
s_meas=np.array(list(sys_scores(sid,y,p).values()))
q_nist,q_meas=qhat(s_nist),qhat(s_meas)
cal=dict(n_nist=len(s_nist),factor_nist=float(np.exp(q_nist)),n_meas=len(s_meas),factor_meas=float(np.exp(q_meas)),
         cov_nistmargin_on_meas_systems=float((s_meas<=q_nist).mean()*100),
         cov_nistmargin_on_meas_records=float((np.log(y)-np.log(p)<=q_nist).mean()*100),
         cov_measmargin_on_meas_records=float((np.log(y)-np.log(p)<=q_meas).mean()*100))
# ---- liquidus estimate against measured nitrate eutectics
e=pd.read_csv('data/IntelliSalt_real_eutectic_records.csv'); lq=[]
for _,r in e[e.family.str.startswith('nit')].iterrows():
    comp={c[2:]:r[c] for c in e.columns if c.startswith('x_') and r[c]>0}
    if all(k in names for k in comp):
        x=np.zeros(K)
        for k,v in comp.items(): x[names.index(k)]=v
        x/=x.sum(); lq.append((r.Tm_K,M.liquidus_estimate(x),x))
tm=np.array([a[0] for a in lq]); tl=np.array([a[1] for a in lq])
liq=dict(n=len(lq),med_abs=float(np.median(abs(tl-tm))),median_signed=float(np.median(tl-tm)),min=float((tl-tm).min()),max=float((tl-tm).max()),
         q90_under=qhat(tm-tl))
# ---- grid
def compositions(m,step):
    n=int(round(1/step))
    for c in itertools.combinations(range(1,n),m-1):
        yield np.diff((0,)+c+(n,))/n
X=[]
idx=[names.index(s) for s in SALTS]
for m,step in [(2,0.05),(3,0.05),(4,0.05),(5,0.1)]:
    fr=list(compositions(m,step))
    for sub in itertools.combinations(idx,m):
        for f in fr:
            x=np.zeros(K); x[list(sub)]=f; X.append(x)
X=np.array(X)
Tl=np.array([M.liquidus_estimate(x) for x in X])
Td=np.array([min(C.SALTS[i].Td for i in np.nonzero(x)[0]) for x in X],float)
pre=(Td>=800)&(Tl<=800)&(Td-Tl>=300)
Xs,Tls,Tds=X[pre],Tl[pre],Td[pre]; Top=Tls+85
mu=M.predict_property(w,'mu',Xs,Top)
rho=M.predict_property(w,'rho',Xs,Top)
fk='nitrate'
cp0=np.array([P.feat(x,False)@w['Cp'] for x in Xs])*w['Cp_scale']
Cp=cp0*(1+M.FAM_CP_SLOPE[fk]*(Top-M.TREF))
k=np.array([P.feat(x,False)@w['k'] for x in Xs])*(1+M.FAM_K_SLOPE[fk]*(Top-M.TREF))
dT=Tds-Tls; Ev=rho*Cp*dT/1000.0     # MJ m^-3
adm={'point prediction':mu<=10,'NIST-calibrated bound':mu*cal['factor_nist']<=10,'measured-calibrated bound':mu*cal['factor_meas']<=10}
# nearest NIST composition and unseen pairs
nist=pickle.load(open('results_be/nist_visc_records.pkl','rb'))
U=np.unique(np.stack([r[4] for r in nist]),axis=0)
seen={(a,b) for x in U for a,b in itertools.combinations(np.nonzero(x)[0],2)}
def describe(i):
    x=Xs[i]; nz=np.nonzero(x)[0]
    return dict(composition={names[j]:round(float(x[j]),2) for j in nz},Tliq=float(Tls[i]),Td=float(Tds[i]),dT=float(dT[i]),Top=float(Top[i]),
        mu=float(mu[i]),mu_up_nist=float(mu[i]*cal['factor_nist']),mu_up_meas=float(mu[i]*cal['factor_meas']),rho=float(rho[i]),Cp=float(Cp[i]),k=float(k[i]),Ev=float(Ev[i]),
        nearest_NIST=float(np.sqrt(((U-x)**2).sum(1)).min()),unseen_pairs=int(sum((a,b) not in seen for a,b in itertools.combinations(nz,2))),n_pairs=len(nz)*(len(nz)-1)//2)
out=dict(cal=cal,liquidus=liq,n_grid=len(X),n_prefilter=int(pre.sum()),admitted={a:int(m.sum()) for a,m in adm.items()},picks={})
for a,m in adm.items():
    ii=np.nonzero(m)[0]
    if len(ii)==0: out['picks'][a]={}; continue
    out['picks'][a]={'max energy density':describe(ii[np.argmax(Ev[ii])]),'widest window':describe(ii[np.argmax(dT[ii])]),'lowest viscosity':describe(ii[np.argmin(mu[ii])])}
out['cloud']=dict(Ev=Ev,dT=dT,mu=mu,adm=adm)
pickle.dump(out,open('results_be/design.pkl','wb'))
if __name__=='__main__':
    import json
    print(json.dumps({k:v for k,v in out.items() if k!='cloud'},indent=0,default=float))
