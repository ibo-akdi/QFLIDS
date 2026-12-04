import sys, warnings; sys.path.insert(0,'.'); warnings.filterwarnings('ignore')
from qk import *
from run_abl_lib import select_eval
from sklearn.metrics.pairwise import rbf_kernel
import pandas as pd
rows=[]
for seed in [42,123,2026]:
    D=load(seed); ytr,yv,yte=D['ytr'],D['yv'],D['yte']; Ztr,Zv,Zte=D['Ztr'],D['Zv'],D['Zte']
    s1,s2,s3=states(Ztr),states(Zv),states(Zte)
    Kfull=np.abs(s1.conj()@s1.T)**2; np.fill_diagonal(Kfull,1.0)
    for src in ['synthetic','train']:
        for mm in [16,32,64,128,256]:
            rng=np.random.default_rng(seed)
            L=rng.uniform(0,np.pi,size=(mm,4)) if src=='synthetic' else Ztr[rng.choice(len(Ztr),mm,replace=False)]
            sl=states(L); KL=np.abs(sl.conj()@sl.T)**2; np.fill_diagonal(KL,1.0); KL=(KL+KL.T)/2
            w,V=np.linalg.eigh(KL); thr=max(w.max()*1e-8,1e-10); keep=w>thr
            T=V[:,keep]/np.sqrt(w[keep]+1e-6)[None,:]
            F1=(np.abs(s1.conj()@sl.T)**2)@T; F2=(np.abs(s2.conj()@sl.T)**2)@T; F3=(np.abs(s3.conj()@sl.T)**2)@T
            err=np.linalg.norm(Kfull-F1@F1.T)/np.linalg.norm(Kfull)
            r=select_eval(F1@F1.T,F2@F1.T,F3@F1.T,ytr,yv,yte)
            rows.append(dict(exp='B_nystrom',src=src,m=mm,rank=int(keep.sum()),rel_err=err,seed=seed,clf='linear(ΦΦT)',**r))
            if mm==16:
                g=1.0/(F1.shape[1]*float(F1.var()))
                r2=select_eval(rbf_kernel(F1,F1,gamma=g),rbf_kernel(F2,F1,gamma=g),rbf_kernel(F3,F1,gamma=g),ytr,yv,yte)
                rows.append(dict(exp='C_rbf_on_phi',src=src,m=mm,rank=int(keep.sum()),rel_err=err,seed=seed,clf='RBF(Φ)',**r2))
            print(seed,src,mm,int(keep.sum()),round(err,3),round(r['test_f1'],4),round(r['fixed_f1'],4),flush=True)
pd.DataFrame(rows).to_csv('ablation_B.csv',index=False)
