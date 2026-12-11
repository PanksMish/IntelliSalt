"""Retrospective pool-based active learning for viscosity with the paper's own model (ideal mixing + Extra-Trees correction).
Usage: python run_al.py REP_START REP_END   (paper: 0 12)
       python run_al.py agg REP_START REP_END   -> results_be/active_learning_rev.pkl"""
import sys,pickle,warnings,numpy as np
warnings.filterwarnings('ignore')
from revision_eval import load
from intellisalt.selected import selected_model
d=load('mu'); usys=np.array(sorted({r[0] for r in d})); X={u:next(r[4] for r in d if r[0]==u) for u in usys}
bys={u:[r for r in d if r[0]==u] for u in usys}
INIT,BATCH,NENS=10,16,6
def recs(S): return [r for u in S for r in bys[u]]
def error(S,test):
    te=recs(test); y=np.array([r[3] for r in te]); p=selected_model('mu')(recs(S))(te); return float(np.median(np.abs(p-y)/y*100))
def disagreement(S,pool,rng):
    te=recs(pool); P=[]
    for b in range(NENS):
        boot=rng.choice(S,len(S),replace=True)
        rr=[]
        for j,u in enumerate(boot): rr+=[(f'{u}#{j}',)+r[1:] for r in bys[u]]
        P.append(np.log(selected_model('mu')(rr)(te)).clip(np.log(.2),np.log(2e3)))
    sd=np.std(P,0); sid=np.array([r[0] for r in te]); return np.array([sd[sid==u].mean() for u in pool])
def select(score,pool,k,diverse):
    if not diverse: return [pool[i] for i in np.argsort(-score)[:k]]
    ch=[]; Xp=np.stack([X[u] for u in pool]); avail=np.ones(len(pool),bool)
    pen=np.ones(len(pool))
    for _ in range(min(k,len(pool))):
        i=int(np.argmax(np.where(avail,score*pen,-1))); ch.append(pool[i]); avail[i]=False
        pen=np.minimum(pen,np.clip(np.linalg.norm(Xp-Xp[i],axis=1)/0.5,0,1))
    return ch
def one(rep):
    rng=np.random.default_rng(100+rep); order=rng.permutation(usys)
    ntest=int(round(0.3*len(usys))); test,pool0=list(order[:ntest]),list(order[ntest:])
    init=pool0[:INIT]; out={}
    for meth in ['random','uncertainty','diverse']:
        S=list(init); pool=[u for u in pool0 if u not in S]; r2=np.random.default_rng(1000+rep); curve=[(len(S),error(S,test))]
        while pool:
            k=min(BATCH,len(pool))
            if meth=='random': new=list(r2.choice(pool,k,replace=False))
            else: new=select(disagreement(S,pool,r2),pool,k,meth=='diverse')
            S+=new; pool=[u for u in pool if u not in set(new)]; curve.append((len(S),error(S,test)))
        out[meth]=curve
    return out,len(pool0),ntest
def aggregate(a,b):
    reps=[pickle.load(open(f'results_be/al_rep{r}.pkl','rb')) for r in range(a,b)]
    ns=[n for n,_ in reps[0][0]['random']]
    A={m:np.array([[e for _,e in r[0][m]] for r in reps]) for m in ['random','uncertainty','diverse']}
    pickle.dump(dict(ns=ns,A=A,npool=reps[0][1],ntest=reps[0][2]),open('results_be/active_learning_rev.pkl','wb'))
if __name__=='__main__':
    if sys.argv[1]=='agg':
        aggregate(int(sys.argv[2]),int(sys.argv[3])); sys.exit()
    for rep in range(int(sys.argv[1]),int(sys.argv[2])):
        pickle.dump(one(rep),open(f'results_be/al_rep{rep}.pkl','wb')); print('rep',rep,flush=True)
