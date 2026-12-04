import sys, json, time, warnings; sys.path.insert(0,'.'); warnings.filterwarnings('ignore')
from qk import *
from sklearn.metrics.pairwise import rbf_kernel
import pandas as pd
Cs=[0.1,1.0,5.0,10.0,50.0]; Ws=['balanced',None]
def select_eval(Ktr,Kv,Kte,ytr,yv,yte):
    best=None
    for C in Cs:
        for w in Ws:
            m=SVC(kernel='precomputed',C=C,class_weight=w).fit(Ktr,ytr)
            f,b=metr(yv,m.predict(Kv)); key=(f,b,-C)
            if best is None or key>best[0]: best=(key,C,w,m)
    _,C,w,m=best; ft,bt=metr(yte,m.predict(Kte))
    fx=SVC(kernel='precomputed',C=5,class_weight='balanced').fit(Ktr,ytr); f5,b5=metr(yte,fx.predict(Kte))
    return dict(sel_C=C,sel_w=str(w),test_f1=ft,test_ba=bt,fixed_f1=f5,fixed_ba=b5)
rows=[]
for seed in [42,123,2026]:
    D=load(seed); ytr,yv,yte=D['ytr'],D['yv'],D['yte']
    for k in [4,6,8]:
        P=Prep(k).fit(D['Xtr']); Ztr,Zv,Zte=(P.transform(D[x]) for x in ('Xtr','Xv','Xte'))
        g=1.0/(k*float(Ztr.var()))
        r=select_eval(rbf_kernel(Ztr,Ztr,gamma=g),rbf_kernel(Zv,Ztr,gamma=g),rbf_kernel(Zte,Ztr,gamma=g),ytr,yv,yte)
        rows.append(dict(exp='A_exact',model='RBF-SVM',k=k,c=None,seed=seed,**r))
        for c in [0.1,0.25,0.5,1.0]:
            t0=time.time()
            S=lambda A: states(A,scale=c)
            str_,sv,ste=S(Ztr),S(Zv),S(Zte)
            Ktr=np.abs(str_.conj()@str_.T)**2; np.fill_diagonal(Ktr,1.0); Kv=np.abs(sv.conj()@str_.T)**2; Kte=np.abs(ste.conj()@str_.T)**2
            off=Ktr[~np.eye(len(Ktr),dtype=bool)]
            # kernel-target alignment (centered)
            Y=np.eye(9)[ytr]; YY=Y@Y.T; H=np.eye(len(ytr))-1/len(ytr); Kc=H@Ktr@H; Yc=H@YY@H
            kta=float((Kc*Yc).sum()/np.sqrt((Kc*Kc).sum()*(Yc*Yc).sum()))
            r=select_eval(Ktr,Kv,Kte,ytr,yv,yte)
            rows.append(dict(exp='A_exact',model='QKSVM',k=k,c=c,seed=seed,offdiag_mean=float(off.mean()),offdiag_std=float(off.std()),kta=kta,sec=time.time()-t0,**r))
            print(seed,k,c,round(r['test_f1'],4),round(r['fixed_f1'],4),round(kta,4),round(float(off.mean()),4),flush=True)
pd.DataFrame(rows).to_csv('ablation_A.csv',index=False)
