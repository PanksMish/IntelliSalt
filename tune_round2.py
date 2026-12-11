
from tune_round1 import *
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
def mk_et(**kw):
    p=dict(n_estimators=300,min_samples_leaf=1,max_features=0.7,n_jobs=-1,random_state=0); p.update(kw); return lambda:ExtraTreesRegressor(**p)
import tune_round1 as T
def cands2(kind):
    ib=ideal_base(kind)
    C_={'I+ET plain':stack(kind,ib,mk_et(),False),'I+ET desc':stack(kind,ib,mk_et(),True),
        'I+RF desc':stack(kind,ib,RFn,True),'I+XGB desc':stack(kind,ib,XG,True)}
    for kw in [dict(max_features=0.4),dict(max_features=1.0),dict(min_samples_leaf=2)]:
        C_['I+ET desc '+str(kw)]=stack(kind,ib,mk_et(**kw),True)
    return C_
T.candidates=cands2
for kind in ['rho','mu']:
    print(kind); pickle.dump(T.run(kind,None,[0,1,2]),open(f'results_be/tune_round2_{kind}.pkl','wb'))
