import sys,pickle,numpy as np,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'.')
import lit_cpk as L, eqmodel_cpk as P, eval_cpk as EC
from eval_baselines import RF,XG,MLP,GBN
import eq_model as M
w=M.load_model()
pts=L.pts(); res={}
for prop in ['Cp','k']:
    tr=P.co[prop]; q=[p for p in pts if p[1]==prop]
    te=[(s,'x',T,v,1.0,L.SYS[s][1]) for s,_,T,v in q]
    models={'Table additive (zero-fit)':EC.mk_prior(prop),'Additive + global scale':EC.mk_prior(prop,True),'Ridge':EC.mk_ridge(prop),'Random forest':EC.mk_ml(prop,RF),GBN:EC.mk_ml(prop,XG),'MLP':EC.mk_ml(prop,MLP)}
    for n,mk in models.items():
        p=np.array(mk(tr)(te)); y=np.array([t[3] for t in te]); res.setdefault(n,{})[prop]=np.abs(p-y)/y*100
    # model before calibration (current shipped minus family calibration)
    pv=[]
    for (s,_,T,v,_,x) in te:
        base=float(P.feat(x,False)@(w['Cp'] if prop=='Cp' else w['k']))*(w['Cp_scale'] if prop=='Cp' else 1)*(1+(M.CP_SLOPE if prop=='Cp' else M.K_SLOPE)*(T-800)); pv.append(base)
    res.setdefault('IntelliSalt (before lit. calibration)',{})[prop]=np.abs(np.array(pv)-np.array([t[3] for t in te]))/np.array([t[3] for t in te])*100
    # model after calibration (in-sample)
    pc=[]
    for (s,_,T,v,_,x) in te:
        comp={n:float(x[i]) for i,n in enumerate(L.NAMES) if x[i]>0}; pc.append(M.evaluate(M.predict_equations(w,comp),'heat_capacity' if prop=='Cp' else 'thermal_conductivity',T))
    res.setdefault('IntelliSalt (after calibration, in-sample)',{})[prop]=np.abs(np.array(pc)-np.array([t[3] for t in te]))/np.array([t[3] for t in te])*100
print('Out-of-family test: trained on nitrate measurements, scored on chloride/fluoride/carbonate literature points')
print('%-46s %-12s %-12s'%('model','Cp MAPE %','k MAPE %'))
for n,d in res.items(): print('%-46s %-12.1f %-12.1f'%(n,d['Cp'].mean(),d['k'].mean()))
pickle.dump(res,open('results_be/eval_lit_baselines.pkl','wb'))
