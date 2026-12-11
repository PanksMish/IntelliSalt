import os
"""IntelliSalt equation model: composition (mole fractions of the 24 salts, binary..quinary) ->
 rho(T), mu(T), Cp(T), k(T) as explicit equations with validity range and uncertainty."""
import pickle,numpy as np,sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from intellisalt import chem as C
import eqmodel as E, eqmodel_cpk as P, eq_trim as TR, eq_rho as RH
from scipy.optimize import lsq_linear
from intellisalt import selected as SEL
K=C.K; NAMES=[s.name for s in C.SALTS]; M=E.M; R=8.314
# Literature calibration (single-source per family; see lit_cpk.py): family scale on Cp/k and relative T-slopes per K
FAM_CP_SCALE={'chloride':1.00,'fluoride':1.00,'carbonate':0.82,'nitrate':1.00}
FAM_K_SCALE={'chloride':0.81,'fluoride':0.90,'carbonate':1.00,'nitrate':1.00}
FAM_CP_SLOPE={'chloride':-4.0e-4,'fluoride':0.0,'carbonate':0.0,'nitrate':1.12e-4}
FAM_K_SLOPE={'chloride':-5.0e-4,'fluoride':-2.4e-4,'carbonate':-1.2e-4,'nitrate':-1.2e-4}
RHO_L=(3e-4,1e-5); MU_L=(1.0,1e-3); K_L=(1e-3,0); CP_SLOPE=1.12e-4; K_SLOPE=-1.2e-4; TREF=800.0
def _anchor_recs():
    def vec(d): 
        x=np.zeros(K); 
        for n,v in d.items(): x[NAMES.index(n)]=v
        return x/x.sum()
    def wt2mol(d): return vec({n:v/M[NAMES.index(n)] for n,v in d.items()})
    A=[('solar',wt2mol({'NaNO3':60,'KNO3':40}),1.534,0.45),('hitec',wt2mol({'NaNO3':7,'NaNO2':40,'KNO3':53}),1.560,0.48),
       ('flinak',vec({'LiF':46.5,'NaF':11.5,'KF':42}),1.880,0.85),('flibe',vec({'LiF':66,'BeF2':34}),2.385,1.10),
       ('kclmgcl2',vec({'KCl':67,'MgCl2':33}),1.155,0.55)]
    return A
def train(verbose=True):
    d={}
    A=_anchor_recs(); co=P.co
    for prop,idx in [('Cp',2),('k',3)]:
        recs=[(r[0],r[1],r[2],r[3],r[4],r[5]) for r in co[prop]]
        recs+= [(a[0],'anchor',None,a[idx],1.0,a[1]) for a in A]*5   # anchors upweighted x5
        pr=P.prior(prop); pred=np.array([P.feat(r[5],False)@pr for r in recs]); y=np.array([r[3] for r in recs])
        sc=float(np.median(y/pred)) if prop=='Cp' else 1.0
        X=np.array([P.feat(r[5],False) for r in recs]); wt=1/y
        lo,hi=(0.85,1.15) if prop=='Cp' else (0.6,1.4)
        sol=lsq_linear(X*wt[:,None],y*wt,bounds=(pr*lo,pr*hi))
        pres=np.array([sum(P.feat(r[5],False)[i] for r in recs) for i in range(K)])
        fit=np.where(pres>0.5,sol.x,pr)      # salts with no training data stay at table values
        if prop=='Cp': d['Cp_scale']=sc; d['Cp']=pr.copy()
        else: d['k']=fit; d['k_fitted_salts']=[NAMES[i] for i in range(K) if pres[i]>0.5]
    return d
# held-out (median, P90) absolute percent error by family, grouped CV (revision_eval.py); absent family = not validated
_ERR={'density':{'carbonate':(0.18,1.9),'chloride':(0.25,1.4),'fluoride':(0.64,2.9),'nitrate':(0.12,0.6)},
      'viscosity':{'carbonate':(1.4,4.8),'chloride':(4.1,21.6),'fluoride':(15.7,58.5),'nitrate':(1.8,9.7)},
      'heat_capacity':{'nitrate':(6.8,21.7)},
      'thermal_conductivity':{'nitrate':(15.0,32.6)}}
def measured_liquidus(x,tol=0.015):
    """measured eutectic temperature if the composition matches a record in data/ (mole fractions within tol)."""
    import pandas as pd
    e=pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),'data','IntelliSalt_real_eutectic_records.csv'))
    cols=[c for c in e.columns if c.startswith('x_')]
    for _,r in e.iterrows():
        comp={c[2:]:r[c] for c in cols if r[c]>0}
        if all(k in NAMES for k in comp) and np.isfinite(r.Tm_K):
            y=np.zeros(K)
            for k,v in comp.items(): y[NAMES.index(k)]=v
            if np.abs(y/y.sum()-x).max()<tol: return float(r.Tm_K)
    return None
def data_coverage(x,kind,tol=0.015):
    """temperature span of NIST records at this composition, else None."""
    recs=pickle.load(open(f'results_be/nist_{"dens" if kind=="rho" else "visc"}_records.pkl','rb'))
    T=[r[2] for r in recs if np.abs(r[4]-x).max()<tol]
    return (round(min(T)),round(max(T))) if T else None
def add_property_models(w):
    """fit the density and viscosity models (ideal mixing + Extra-Trees correction) on all NIST records.
    They are refitted on load (deterministic, a few seconds) instead of being pickled."""
    for kind in ['rho','mu']:
        recs=pickle.load(open(f'results_be/nist_{"dens" if kind=="rho" else "visc"}_records.pkl','rb'))
        w['model_'+kind]=SEL.fit(kind,recs,**SEL.SPEC[kind])
    return w
def load_model(path='results_be/eq_model.pkl'):
    return add_property_models(pickle.load(open(path,'rb')))
def predict_property(w,kind,X,T):
    """density (kg/m3) or viscosity (mPa.s) for compositions X (n,24) at temperatures T (n,)"""
    recs=[('q','',float(t),1.0,x) for x,t in zip(np.atleast_2d(X),np.atleast_1d(T))]
    p=SEL.predict(kind,w['model_'+kind],recs,SEL.SPEC[kind]['desc'])
    return p if kind=='rho' else np.clip(p,0.2,2e3)
def liquidus_estimate(x):
    """Schroeder-van Laar ideal-solution liquidus (dS_fus = 22 J/mol/K per formula unit); upper bound on first-melting estimate."""
    T=np.linspace(300,1800,1500); best=300.0
    for i in np.where(x>1e-3)[0]:
        Tm=C.SALTS[i].Tm; dH=22.0*Tm
        Ti=Tm/(1-R*Tm*np.log(x[i])/dH)    # T where pure i saturates at activity x_i
        best=max(best,Ti)
    return best
def predict_equations(w,comp,fam_hint=None):
    """comp: {salt_name: mole fraction (will be normalised)}; returns dict of equations."""
    x=np.zeros(K)
    for n,v in comp.items(): x[NAMES.index(n)]=v
    x/=x.sum(); present=[NAMES[i] for i in range(K) if x[i]>1e-6]; ncomp=len(present)
    fams=sorted({C.SALTS[i].family for i in range(K) if x[i]>1e-6}); fam=fam_hint or (fams[0] if len(fams)==1 else 'mixed')
    Tliq=liquidus_estimate(x); Tdec=min(C.SALTS[i].Td for i in range(K) if x[i]>1e-6)
    Tm_meas=measured_liquidus(x); Tlo=(Tm_meas if Tm_meas else Tliq)+10; Thi=Tdec-20
    Ts=np.array([Tlo,(Tlo+Thi)/2,Thi]); out={'composition':{n:round(float(x[NAMES.index(n)]),4) for n in present},'n_components':ncomp,'families':fams,
        'T_range_K':(round(Tlo),round(Thi)),'liquidus_estimate_K':round(Tliq),'measured_liquidus_K':Tm_meas,'liquidus_basis':'measured eutectic' if Tm_meas else 'ideal Schroeder-van Laar estimate (large error possible)','decomposition_limit_K':round(Tdec)}
    # density: fit a straight line to the model over the validity range -> rho = a - b T
    Tg=np.linspace(Tlo,Thi,25); rho=predict_property(w,'rho',np.tile(x,(25,1)),Tg); b,a=np.polyfit(Tg,rho,1)
    out['density']=dict(form='rho [kg/m3] = a - b*T[K]',a=float(a),b=float(-b),T_range_K=out['T_range_K'])
    mu=np.log(predict_property(w,'mu',np.tile(x,(25,1)),Tg)); B,A=np.polyfit(1/Tg,mu,1)
    out['viscosity']=dict(form='ln(mu [mPa.s]) = A + B/T[K]',A=float(A),B=float(B),T_range_K=out['T_range_K'])
    fk=fams[0] if len(fams)==1 else 'nitrate'
    cp0=float(P.feat(x,False)@w['Cp'])*w['Cp_scale']*FAM_CP_SCALE[fk]; k0=float(P.feat(x,False)@w['k'])*FAM_K_SCALE[fk]
    sc,sk=FAM_CP_SLOPE[fk],FAM_K_SLOPE[fk]
    out['heat_capacity']=dict(form='Cp [J/g/K] = c0 + c1*T[K]',c0=cp0*(1-sc*TREF),c1=cp0*sc,T_range_K=out['T_range_K'])
    out['thermal_conductivity']=dict(form='k [W/m/K] = k0 + k1*T[K]',k0=k0*(1-sk*TREF),k1=k0*sk,T_range_K=out['T_range_K'])
    for key,tb in _ERR.items():
        e=tb.get(fam)
        out[key]['heldout_median_pct'],out[key]['heldout_p90_pct']=e if e else (None,None)
    for key in ['heat_capacity','thermal_conductivity']:
        out[key]['basis']=('measured data, grouped CV (nitrate)' if fk=='nitrate' else 'literature-calibrated (in-sample, single published source per family); not validated')
    for kind,key in [('rho','density'),('mu','viscosity')]:
        out[key]['basis']='grouped whole-system CV on NIST SRD 27 correlations'
        out[key]['data_coverage_K']=data_coverage(x,kind)
    if 'Mg(NO3)2' in present: out['viscosity']['basis']+='; WARNING: no viscosity data for Mg(NO3)2, its ideal-mixing term is the pure-salt table value'
    out['extrapolation_flag']='more than 3 components: beyond NIST training compositions; error not established' if ncomp>3 else 'at most 3 components'
    return out
def evaluate(eq,prop,T):
    q=eq[prop]; 
    if prop=='density': return q['a']-q['b']*T
    if prop=='viscosity': return float(np.exp(q['A']+q['B']/T))
    if prop=='heat_capacity': return q['c0']+q['c1']*T
    return q['k0']+q['k1']*T
if __name__=='__main__':
    w=train(); pickle.dump(w,open('results_be/eq_model.pkl','wb'))
    print('trained; Cp_scale',w['Cp_scale']); add_property_models(w)
    eq=predict_equations(w,{'NaNO3':.6,'KNO3':.4}); import json; print(json.dumps(eq,indent=1,default=float))
