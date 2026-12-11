"""All manuscript figures (revision). Run from the repository root: python scripts/make_figs.py [outdir]"""
import sys,os,pickle,collections,numpy as np,matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
sys.path.insert(0,'.')
import eq_model as EM, lit_cpk as L
OUT=sys.argv[1] if len(sys.argv)>1 else 'figures'; os.makedirs(OUT,exist_ok=True); RB='results_be/'
P=lambda n: pickle.load(open(RB+n,'rb'))
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':9,'legend.fontsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
 'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'savefig.dpi':300,'savefig.bbox':'tight','axes.titlelocation':'left','xtick.direction':'out','ytick.direction':'out'})
BLUE='#0072B2'; ORANGE='#D55E00'; GREY='#9a9a9a'; LB='#56B4E9'; GOLD='#E69F00'
FAM={'nitrate':('#0072B2','o'),'chloride':('#D55E00','s'),'fluoride':('#009E73','^'),'carbonate':('#CC79A7','D')}
def save(fig,n): fig.savefig(f'{OUT}/{n}.png'); plt.close(fig)
def lab(a,t,dx=-0.14): a.text(dx,1.05,t,transform=a.transAxes,fontsize=11,fontweight='bold')
R={k:P(f'rev_{k}.pkl') for k in ['rho','mu']}; T=P('rev_transfer.pkl')
MODS=['Ideal mixing (zero-fit)','Random forest','XGBoost','MLP','Ideal + RF residual','Ideal + XGB residual','Extra trees','Physics-structured','IntelliSalt']
SHORT=['Ideal mixing','Random forest','XGBoost','MLP','Ideal + RF res.','Ideal + XGB res.','Extra trees','Pair-term fit','IntelliSalt']
COL=[GREY,'#bdbdbd','#bdbdbd','#bdbdbd',GOLD,GOLD,'#bdbdbd',LB,BLUE]
def hbar(ax,vals,errs=None,title='',fmt='%.2f',names=True,xl='Median APE (%)'):
    y=np.arange(len(vals))
    ax.barh(y,vals,0.68,color=COL[-len(vals):],xerr=errs,error_kw=dict(lw=0.8,capsize=2))
    for i,v in enumerate(vals): ax.text(v+(errs[i] if errs else 0)+0.02*max(vals),i,fmt%v,va='center',fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels(SHORT[-len(vals):] if names else []); ax.invert_yaxis(); ax.set_xlim(0,max(vals)*1.25); ax.set_title(title); ax.set_xlabel(xl)
# framework
fig,ax=plt.subplots(figsize=(7.2,3.6)); ax.axis('off'); ax.set_xlim(0,100); ax.set_ylim(0,50)
def box(x,y,w,h,t,fc,fs=7): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.4,rounding_size=1.2',fc=fc,ec='#333',lw=0.8)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=fs,linespacing=1.35)
def arr(a,b,c,d): ax.add_patch(FancyArrowPatch((a,b),(c,d),arrowstyle='-|>',mutation_scale=9,lw=0.9,color='#333'))
box(0.5,18,17,15,'Composition $x$\nbinary to quinary\n24 salts, 4 families\n+ temperature $T$','#f2f2f2')
for i,t in enumerate(['Density\nideal mixing\n+ Extra-Trees correction','Viscosity\nideal mixing\n+ Extra-Trees correction','Heat capacity\nmass-additive + family calibration','Conductivity\nmass-additive + family calibration']):
    y=39-i*12.4; box(23,y,29,9,t,'#dfeaf5'); arr(18.2,25.5,22.3,y+4.5); arr(52.6,y+4.5,56.4,25.5+(1.5-i)*3)
box(57,16,21,19,'Equation outputs\n$\\rho=a-bT$\n$\\ln\\mu=A+B/T$\n$C_p$, $k$ linear in $T$\nvalidity window\nheld-out error','#fbe9d0')
box(83,29,16,12,'Conformal\nscreening of\ncandidates','#e4f1e4'); box(83,9,16,12,'Retrospective\nactive-learning\ntest','#e4f1e4'); arr(78.6,29,82.4,34); arr(78.6,21,82.4,16)
save(fig,'fig_framework')
# data
nr=P('nist_dens_records.pkl'); nm=P('nist_visc_records.pkl'); co=P('coauthor_records.pkl')
fig,axs=plt.subplots(1,3,figsize=(7.2,2.5))
for j,(rec,n_,c) in enumerate([(nr,'Density',BLUE),(nm,'Viscosity',LB)]):
    s=collections.defaultdict(set)
    for r in rec: s[r[1]].add(r[0])
    axs[0].bar(np.arange(4)+(j-.5)*.38,[len(s[f]) for f in FAM],.36,color=c,label=n_)
axs[0].set_xticks(range(4)); axs[0].set_xticklabels([f[:4]+'.' for f in FAM]); axs[0].set_title('NIST systems by family'); axs[0].legend(); axs[0].set_ylabel('Distinct systems')
sets=[('NIST ρ',nr,4,BLUE),('NIST μ',nm,4,LB),('Meas. ρ',co['rho'],5,ORANGE),('Meas. μ',co['mu'],5,GOLD)]
for j,(n_,rec,ix,c) in enumerate(sets):
    cnt=collections.Counter(int((x>1e-6).sum()) for x in {r[0]:r[ix] for r in rec}.values())
    axs[1].bar(np.arange(1,6)+(j-1.5)*.21,[cnt.get(k,0) for k in range(1,6)],.2,color=c,label=n_)
    for k in range(1,6):
        if cnt.get(k): axs[1].text(k+(j-1.5)*.21,cnt[k]*1.15,str(cnt[k]),ha='center',va='bottom',fontsize=7,rotation=90)
axs[1].set_yscale('log'); axs[1].set_xticks(range(1,6)); axs[1].set_ylim(0.8,3e4); axs[1].set_xlabel('Salts in mixture'); axs[1].set_ylabel('Systems (log)'); axs[1].set_title('Systems by component count'); axs[1].legend(ncol=2,fontsize=7,loc='upper right',columnspacing=0.8,handlelength=1)
for f,(c,m) in FAM.items(): axs[2].hist([r[2] for r in nr if r[1]==f],bins=np.arange(450,1700,50),histtype='step',color=c,lw=1.4,label=f)
axs[2].set_title('Density temperature span'); axs[2].set_xlabel('T (K)'); axs[2].set_ylabel('Records'); axs[2].legend(fontsize=7)
for a,l in zip(axs,'abc'): lab(a,l,-0.22)
fig.tight_layout(w_pad=1.2); save(fig,'fig_data')
# parity (split seed 11)
fig,axs=plt.subplots(1,2,figsize=(7.2,3.2))
for ax,k,t,lg in [(axs[0],'rho','Density (kg m$^{-3}$)',False),(axs[1],'mu','Viscosity (mPa s)',True)]:
    y=R[k]['y']; p=R[k]['pred']['IntelliSalt'][0]; fam=R[k]['fam']
    for f,(c,m) in FAM.items():
        i=fam==f; ax.scatter(y[i],p[i],s=8,c=c,marker=m,alpha=.6,linewidths=0,label=f)
    lo,hi=min(y.min(),p.min())*.95,max(y.max(),p.max())*1.05; ax.plot([lo,hi],[lo,hi],'k-',lw=.7)
    if lg:
        ax.set_xscale('log'); ax.set_yscale('log')
        for s_ in (1.1,1/1.1): ax.plot([lo,hi],[lo*s_,hi*s_],'k:',lw=.6)
    a=np.abs(p-y)/y*100; ax.set_title(t); ax.set_xlabel('Reference (system held out)'); ax.set_ylabel('Predicted')
    ax.text(.03,.97,'median APE %.2f%%\n%.1f%% within 10%%\nn = %d'%(np.median(a),(a<10).mean()*100,len(a)),transform=ax.transAxes,va='top',fontsize=7.5)
axs[0].legend(loc='lower right',markerscale=1.5); lab(axs[0],'a'); lab(axs[1],'b'); fig.tight_layout(); save(fig,'fig_parity')
# baselines
cpk=P('eval_cpk.pkl')
fig,axs=plt.subplots(2,2,figsize=(7.2,5.2))
for ax,k,t in [(axs[0,0],'rho','Density'),(axs[0,1],'mu','Viscosity')]:
    S=R[k]['summary']; hbar(ax,[S[m]['MedAPE'][0] for m in MODS],[S[m]['MedAPE'][1] for m in MODS],t,'%.2f')
for ax,prop,t in [(axs[1,0],'Cp','Heat capacity (nitrates)'),(axs[1,1],'k','Conductivity (nitrates)')]:
    B=cpk[prop]['baselines']; last=[n for n in B if 'proposed' in n or 'IntelliSalt' in n]
    ours='Additive + global scale' if prop=='Cp' else last[0]
    keys=['Table additive (zero-fit)','Random forest','XGBoost','MLP',ours]; nm_=['Table sum','Random forest','XGBoost','MLP','IntelliSalt']
    v=[B[x]['MedAPE'][0] for x in keys]; e=[B[x]['MedAPE'][1] for x in keys]
    ax.barh(range(5),v,.68,color=[GREY,'#bdbdbd','#bdbdbd','#bdbdbd',BLUE],xerr=e,error_kw=dict(lw=.8,capsize=2))
    for i,(vv,ee) in enumerate(zip(v,e)): ax.text(vv+ee+.02*max(v),i,'%.1f'%vv,va='center',fontsize=7.5)
    ax.set_yticks(range(5)); ax.set_yticklabels(nm_); ax.invert_yaxis(); ax.set_xlim(0,max(v)*1.3); ax.set_title(t); ax.set_xlabel('Median APE (%)')
for a,l in zip(axs.ravel(),'abcd'): lab(a,l,-0.3)
fig.tight_layout(); save(fig,'fig_baselines')
# family heatmap + ablation
fl=list(FAM); order=['nitrate','chloride','fluoride','carbonate']
fig,axs=plt.subplots(2,2,figsize=(7.2,5.8))
for ax,k,t in [(axs[0,0],'rho','Density: median APE (%)'),(axs[0,1],'mu','Viscosity: median APE (%)')]:
    S=R[k]['summary']; M=np.array([[S[m]['fam'][f] for f in order] for m in MODS])
    ax.imshow(np.log10(M),cmap='Blues',aspect='auto',vmin=-1,vmax=2.2)
    for i in range(len(MODS)):
        for j in range(4): ax.text(j,i,'%.1f'%M[i,j] if M[i,j]<100 else '%.0f'%M[i,j],ha='center',va='center',fontsize=7.5,color='white' if np.log10(M[i,j])>1.2 else 'black')
    ax.set_xticks(range(4)); ax.set_xticklabels([f[:4]+'.' for f in order]); ax.set_yticks(range(len(MODS))); ax.set_yticklabels(SHORT); ax.set_title(t)
for ax,k,t,extra in [(axs[1,0],'rho','Density: parts of the model',('with descriptors','+ descriptors')),
                     (axs[1,1],'mu','Viscosity: parts of the model',('without descriptors','− descriptors'))]:
    S=R[k]['summary']
    items=[('IntelliSalt','Full'),extra,('Ideal + RF residual','RF learner'),('Ideal + XGB residual','XGB learner'),('Extra trees','− ideal base'),('Ideal mixing (zero-fit)','− correction')]
    for i,(key,l) in enumerate(items):
        a,b=S[key]['MedAPE'][0],S[key]['MAPE'][0]; c=BLUE if i==0 else '#555'
        ax.plot([a,b],[i,i],color=c,lw=.9,alpha=.5); ax.scatter(a,i,s=28,color=c,zorder=3,label='median' if i==0 else None); ax.scatter(b,i,s=28,facecolor='white',edgecolor=c,lw=1.3,zorder=3,label='mean' if i==0 else None)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([l for _,l in items]); ax.set_ylim(len(items)-.4,-1.4); ax.set_xscale('log'); ax.set_title(t); ax.set_xlabel('APE (%, log)')
    ticks=[0.2,0.5,1,2] if k=='rho' else [3,10,30,100]
    ax.set_xticks(ticks); ax.set_xticklabels([str(v) for v in ticks]); ax.minorticks_off()
    ax.legend(ncol=2,loc='upper center',fontsize=7)
for a,l in zip(axs.ravel(),'abcd'): lab(a,l,-0.3)
fig.tight_layout(); save(fig,'fig_family_ablation')
# transfer
fig,axs=plt.subplots(2,2,figsize=(7.2,5.6))
for ax,(kind,test,sub,t) in zip(axs.ravel(),[('rho','measured','all','Density, literature set'),('mu','measured','all','Viscosity, literature set'),('rho','extrap3',None,'Density, 2 → 3 salts'),('mu','extrap3',None,'Viscosity, 2 → 3 salts')]):
    v=[T[(kind,test,sub,m) if sub else (kind,test,m)]['MedAPE'] for m in MODS]; hbar(ax,v,None,t,'%.2f' if kind=='rho' else '%.1f')
for a,l in zip(axs.ravel(),'abcd'): lab(a,l,-0.3)
fig.tight_layout(); save(fig,'fig_blind')
# equations
eqs=P('eq_predictions.pkl'); fig,axs=plt.subplots(2,2,figsize=(7.2,4.8)); cols=['#9ecae1','#6baed6','#2171b5','#08306b']
for ax,(p,yl) in zip(axs.ravel(),[('density','Density (kg m$^{-3}$)'),('viscosity','Viscosity (mPa s)'),('heat_capacity','$C_p$ (J g$^{-1}$ K$^{-1}$)'),('thermal_conductivity','$k$ (W m$^{-1}$ K$^{-1}$)')]):
    for i,(s,ls) in enumerate(zip(['E1','E2','E3','E4'],['-','--','-.',':'])):
        e=eqs[s]; Tg=np.linspace(*e['T_range_K'],60); ax.plot(Tg,[EM.evaluate(e,p,t) for t in Tg],color=cols[i],lw=1.6,ls=ls,label=s)
    ax.set_ylabel(yl); ax.set_xlabel('T (K)')
axs[0,0].legend(ncol=2); [lab(a,l,-0.17) for a,l in zip(axs.ravel(),'abcd')]; fig.tight_layout(); save(fig,'fig_equations')
# Cp / k literature check
lit=P('eval_lit_baselines.pkl'); w=EM.load_model(); fig,axs=plt.subplots(1,3,figsize=(7.2,2.6))
order_=['Table additive (zero-fit)','Random forest','XGBoost','MLP','IntelliSalt (before lit. calibration)']; x=np.arange(2)
for i,(k_,c,h,l) in enumerate(zip(order_,[GREY,GOLD,LB,'#CC79A7',BLUE],['//','..','\\\\','xx',''],['Table sum','RF','XGB','MLP','IntelliSalt (pre-cal.)'])):
    axs[0].bar(x+(i-2)*.16,[lit[k_]['Cp'].mean(),lit[k_]['k'].mean()],.15,color=c,hatch=h,edgecolor='#444',linewidth=.4,label=l)
axs[0].set_xticks(x); axs[0].set_xticklabels(['$C_p$','$k$']); axs[0].set_ylabel('Out-of-family MAPE (%)'); axs[0].set_ylim(0,52); axs[0].legend(fontsize=7,ncol=2,loc='upper left',handlelength=1,columnspacing=.6); axs[0].set_title('Before calibration')
SC={'NaCl-KCl-MgCl2 (15.11/38.91/45.98 wt)':(ORANGE,'s','NaCl–KCl–MgCl$_2$'),'FLiNaK (46.5/11.5/42 mol)':('#009E73','^','FLiNaK'),'Li2CO3-Na2CO3-K2CO3 (32.12/33.36/34.52 wt)':('#CC79A7','D','Li–Na–K carbonate')}
for ax,prop,pk,yl,tt in [(axs[1],'Cp','heat_capacity','$C_p$ (J g$^{-1}$K$^{-1}$)','$C_p$ after calibration'),(axs[2],'k','thermal_conductivity','$k$ (W m$^{-1}$K$^{-1}$)','$k$ after calibration')]:
    for s,(c,m,n) in SC.items():
        pts=[(t,v) for ss,p,t,v in L.pts() if ss==s and p==prop]
        if not pts: continue
        t_=np.array([a for a,_ in pts]); v=np.array([b for _,b in pts]); comp={nn:float(L.SYS[s][1][i]) for i,nn in enumerate(L.NAMES) if L.SYS[s][1][i]>0}
        e=EM.predict_equations(w,comp); Tg=np.linspace(t_.min(),t_.max(),20); ax.plot(Tg,[EM.evaluate(e,pk,t) for t in Tg],color=c,lw=1.4); ax.scatter(t_,v,color=c,marker=m,s=20,zorder=3,label=n)
    ax.set_xlabel('T (K)'); ax.set_ylabel(yl); ax.set_title(tt)
axs[1].legend(fontsize=7,loc='center right'); [lab(a,l,-0.25) for a,l in zip(axs,'abc')]; fig.tight_layout(w_pad=1.0); save(fig,'fig_cpk')
# design + active learning
D=P('design.pkl'); A=P('active_learning_rev.pkl'); fig,axs=plt.subplots(1,2,figsize=(7.2,3.0)); c=D['cloud']
ax=axs[0]; ax.scatter(c['dT'][c['adm']['point prediction']],c['Ev'][c['adm']['point prediction']],s=3,c='#c8c8c8',linewidths=0,label=f"point prediction ({D['admitted']['point prediction']:,})",rasterized=True)
m=c['adm']['measured-calibrated bound']; ax.scatter(c['dT'][m],c['Ev'][m],s=9,c=ORANGE,linewidths=0,label=f"literature-calibrated bound ({m.sum()})")
ax.set_xlabel('Window $\\Delta T$ (K)'); ax.set_ylabel('$E_v$ (MJ m$^{-3}$)'); ax.set_title('Screened nitrate mixtures'); ax.set_ylim(c['Ev'].min()*.95,c['Ev'].max()*1.22); ax.legend(loc='upper left',markerscale=2)
ax=axs[1]
for k_,col,ls,l in [('random',GREY,'-','random'),('uncertainty',ORANGE,'--','uncertainty'),('diverse',BLUE,'-.','diversity-aware')]:
    a=A['A'][k_]; mn=a.mean(0); se=a.std(0,ddof=1)/np.sqrt(len(a)); ax.plot(A['ns'],mn,color=col,ls=ls,lw=1.6,marker='o',ms=3,label=l); ax.fill_between(A['ns'],mn-se,mn+se,color=col,alpha=.18,lw=0)
ax.set_xlabel('Measured systems used for training'); ax.set_ylabel('Test median APE (%)'); ax.set_title('Retrospective active learning'); ax.legend()
lab(axs[0],'a'); lab(axs[1],'b'); fig.tight_layout(); save(fig,'fig_design')
print('figures written to',OUT)
