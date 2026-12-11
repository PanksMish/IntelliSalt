"""Selected property model: zero-fit ideal mixing times exp(Extra-Trees correction).
Chosen on tuning splits (seeds 0-2) by lowest median APE; see tune_round1.py / tune_round2.py."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
import eqmodel as E
from eval_baselines import X_ml
from . import chem as C

SPEC={'rho':dict(max_features=0.7,desc=False),'mu':dict(max_features=1.0,desc=True)}

def ET(max_features=0.7):
    return ExtraTreesRegressor(n_estimators=300,min_samples_leaf=1,max_features=max_features,n_jobs=-1,random_state=0)

def descriptors(X):
    """composition-weighted means and variances of ionic radius, charge, potential and molar mass"""
    ip=C.Z_CAT/C.R_CAT; coul=C.Z_CAT*C.Z_AN/(C.R_CAT+C.R_AN)
    cols=[X@p for p in [C.R_CAT,C.Z_CAT,ip,C.R_AN,C.Z_AN,coul,C.MOLAR_MASS]]
    cols+=[X@(p**2)-(X@p)**2 for p in [C.R_CAT,C.Z_CAT,ip,C.R_AN,coul]]
    return np.stack(cols,1)

def ideal(kind,recs):
    if kind=='rho': return np.array([E.ideal_density(r[4],r[2]) for r in recs])
    p=E.prior_vec('mu'); return np.array([E.predict(p,r[4],r[2],'mu') for r in recs])

def features(recs,base,desc):
    F=[X_ml(recs),base[:,None]]
    if desc: F.append(descriptors(np.array([r[4] for r in recs])))
    return np.hstack(F)

def fit(kind,train,max_features,desc):
    base=np.log(ideal(kind,train))
    return ET(max_features).fit(features(train,base,desc),np.log([r[3] for r in train])-base)

def predict(kind,model,recs,desc):
    base=np.log(ideal(kind,recs))
    return np.exp(base+model.predict(features(recs,base,desc)))

def stack(kind,max_features,desc):
    def f(train):
        m=fit(kind,train,max_features,desc)
        return lambda te:predict(kind,m,te,desc)
    return f

def selected_model(kind):
    return stack(kind,**SPEC[kind])
