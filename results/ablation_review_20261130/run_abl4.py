import sys, warnings; sys.path.insert(0,'.'); warnings.filterwarnings('ignore')
from qk import *
import pandas as pd
def grad(F,y,W,b):
    n=len(y); pres,inv,cnt=np.unique(y,return_inverse=True,return_counts=True)
    cw=n/(len(pres)*cnt[inv]); cw=cw/cw.mean()
    S=F@W+b; corr=S[np.arange(n),y]; Mg=np.maximum(0,1+S-corr[:,None]); Mg[np.arange(n),y]=0
    G=Mg*cw[:,None]; G[np.arange(n),y]=-G.sum(1)
    return F.T@G/n, G.sum(0)/n
def train(F,y,Fv,yv,Fte,yte,eta,lam,steps,every):
    W=np.zeros((F.shape[1],9)); b=np.zeros(9); best=None
    for t in range(1,steps+1):
        gW,gb=grad(F,y,W,b); W-=eta*(gW+lam*W); b-=eta*gb
        if t%every==0:
            fv,bv=metr(yv,np.argmax(Fv@W+b,1)); key=(fv,bv,-t)
            if best is None or key>best[0]: best=(key,t,W.copy(),b.copy())
    _,t,W,b=best; ft,bt=metr(yte,np.argmax(Fte@W+b,1)); return t,ft,bt
def strat(y,n,rng):
    cls=np.unique(y); idx=[rng.choice(np.flatnonzero(y==c),1,replace=False)[0] for c in cls]
    rest=np.setdiff1d(np.arange(len(y)),idx); idx+=list(rng.choice(rest,n-len(idx),replace=False)); return np.array(idx)
rows=[]
fed={42:0.094912,123:0.151888,2026:0.151118}; cen={42:0.146199,123:0.166978,2026:0.228466}
for seed in [42,123,2026]:
    D=load(seed); ytr,yv,yte=D['ytr'],D['yv'],D['yte']
    rng=np.random.default_rng(seed); L=rng.uniform(0,np.pi,size=(16,4)); T=nystrom_T(L)
    F,Fv,Fte=(kern(D[z],L)@T for z in ('Ztr','Zv','Zte'))
    t,f,b=train(F,ytr,Fv,yv,Fte,yte,0.2,0.2,15,3); rows.append(dict(variant='central_GD_600_eta0.2_lam0.2_15steps',seed=seed,sel_step=t,test_f1=f,test_ba=b))
    idx=strat(ytr,192,np.random.default_rng(seed+7))
    t,f,b=train(F[idx],ytr[idx],Fv,yv,Fte,yte,0.2,0.2,15,3); rows.append(dict(variant='central_GD_192_eta0.2_lam0.2_15steps',seed=seed,sel_step=t,test_f1=f,test_ba=b))
    best=None
    for eta in [0.05,0.2,1.0]:
        for lam in [0.0,0.02,0.2]:
            W=np.zeros((F.shape[1],9)); bb=np.zeros(9)
            for tt in range(1,301):
                gW,gb=grad(F,ytr,W,bb); W-=eta*(gW+lam*W); bb-=eta*gb
                if tt%10==0:
                    fv,bv=metr(yv,np.argmax(Fv@W+bb,1)); key=(fv,bv,-tt)
                    if best is None or key>best[0]: best=(key,eta,lam,tt,W.copy(),bb.copy())
    _,eta,lam,tt,W,bb=best; f,b=metr(yte,np.argmax(Fte@W+bb,1))
    rows.append(dict(variant='central_GD_600_tuned_300steps',seed=seed,sel_step=tt,eta=eta,lam=lam,test_f1=f,test_ba=b))
    rows.append(dict(variant='E2_fed_sample_recorded',seed=seed,test_f1=fed[seed])); rows.append(dict(variant='E2_central_SVC_recorded',seed=seed,test_f1=cen[seed]))
d=pd.DataFrame(rows); d.to_csv('ablation_D.csv',index=False)
print(d.round(4).to_string()); print(d.groupby('variant')[['test_f1','test_ba']].agg(['mean','std']).round(4))
