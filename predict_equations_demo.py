import pickle,json,numpy as np
from eq_model import *
w=load_model()
S={'E1':{'Mg(NO3)2':30,'KNO3':49.3,'NaNO3':20.7},'E2':{'Mg(NO3)2':25.6,'KNO3':52.4,'NaNO3':22},
   'E3':{'Mg(NO3)2':20,'KNO3':56.3,'NaNO3':23.6},'E4':{'Mg(NO3)2':15,'KNO3':59.8,'NaNO3':25.1},
   'Solar Salt (mol%)':{'NaNO3':.6,'KNO3':.4},
   'Quaternary nitrate':{'NaNO3':25,'KNO3':25,'LiNO3':25,'Ca(NO3)2':25},
   'Quaternary chloride':{'NaCl':20,'KCl':30,'MgCl2':30,'CaCl2':20},
   'Quinary carbonate-fluoride':{'Li2CO3':30,'Na2CO3':20,'K2CO3':20,'LiF':15,'KF':15},
   'Ternary fluoride FLiNaK':{'LiF':46.5,'NaF':11.5,'KF':42}}
res={k:predict_equations(w,v) for k,v in S.items()}
pickle.dump(res,open('results_be/eq_predictions.pkl','wb'))
for k,e in res.items():
    T=0.5*sum(e['T_range_K'])
    print(f"{k:28s} n={e['n_components']} T[{e['T_range_K'][0]},{e['T_range_K'][1]}] @{T:.0f}K rho={evaluate(e,'density',T):.0f} mu={evaluate(e,'viscosity',T):.2f} Cp={evaluate(e,'heat_capacity',T):.3f} k={evaluate(e,'thermal_conductivity',T):.3f}")
