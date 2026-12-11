"""Literature Cp/k for non-nitrate systems (each row sourced). T in K. wt->mol conversion applied."""
import numpy as np,sys; sys.path.insert(0,'.')
from intellisalt import chem as C
import eqmodel as E
NAMES=[s.name for s in C.SALTS]; M=E.M
def wt2mol(d):
    x=np.zeros(len(NAMES))
    for n,v in d.items(): x[NAMES.index(n)]=v/M[NAMES.index(n)]
    return x/x.sum()
def mol(d):
    x=np.zeros(len(NAMES))
    for n,v in d.items(): x[NAMES.index(n)]=v
    return x/x.sum()
SYS={'NaCl-KCl-MgCl2 (15.11/38.91/45.98 wt)':('chloride',wt2mol({'NaCl':15.11,'KCl':38.91,'MgCl2':45.98})),
     'FLiNaK (46.5/11.5/42 mol)':('fluoride',mol({'LiF':46.5,'NaF':11.5,'KF':42})),
     'Li2CO3-Na2CO3-K2CO3 (32.12/33.36/34.52 wt)':('carbonate',wt2mol({'Li2CO3':32.12,'Na2CO3':33.36,'K2CO3':34.52}))}
SRC={'NaCl-KCl-MgCl2 (15.11/38.91/45.98 wt)':'Wang, Del Rincon, Li (2021) J. Sol. Energy Eng., doi 10.1115/1.4049253 (OSTI 1866380); Chung et al. 2023 arXiv 2309.15121',
     'FLiNaK (46.5/11.5/42 mol)':'Rudenko et al. (2022) Materials 15, 5603 (laser flash + DSC)',
     'Li2CO3-Na2CO3-K2CO3 (32.12/33.36/34.52 wt)':'An et al. (2016) Faraday Discuss. 190, as cited in critical assessment, preprints.org 202512.0902'}
def pts():
    P=[]   # (system, prop, T_K, value)
    n='NaCl-KCl-MgCl2 (15.11/38.91/45.98 wt)'
    for Tc in (450,500,550,600,630): P.append((n,'Cp',Tc+273.15,1.30138-0.0005*Tc))
    for Tc in (450,500,600,700): P.append((n,'k',Tc+273.15,0.5822-0.00026*Tc))
    P+= [(n,'k',450+273.15,0.506),(n,'k',650+273.15,0.400)]
    n='FLiNaK (46.5/11.5/42 mol)'
    for T in (760,790,820): P.append((n,'Cp',T,0.80536+1.09202e-3*T))
    for T in (743,783,823): P.append((n,'k',T,0.917-1.869e-4*T))
    n='Li2CO3-Na2CO3-K2CO3 (32.12/33.36/34.52 wt)'
    for T in (723,773,823,873): P.append((n,'Cp',T,1.61))
    return P
