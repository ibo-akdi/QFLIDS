import sys, warnings; sys.path.insert(0,'.'); warnings.filterwarnings('ignore')
from qk import *
from run_abl_lib import select_eval
import pandas as pd
rows=[]
for seed in [42,123,2026]:
    D=load(seed); ytr,yv,yte=D['ytr'],D['yv'],D['yte']
    for k in [4,8]:
        P=Prep(k).fit(D['Xtr']); Ztr,Zv,Zte=(P.transform(D[x]) for x in ('Xtr','Xv','Xte'))
        for c in [1.5,2.0]:
            s1,s2,s3=states(Ztr,scale=c),states(Zv,scale=c),states(Zte,scale=c)
            Ktr=np.abs(s1.conj()@s1.T)**2; np.fill_diagonal(Ktr,1.0)
            r=select_eval(Ktr,np.abs(s2.conj()@s1.T)**2,np.abs(s3.conj()@s1.T)**2,ytr,yv,yte)
            off=Ktr[~np.eye(len(Ktr),dtype=bool)]
            rows.append(dict(exp='A_exact',model='QKSVM',k=k,c=c,seed=seed,offdiag_mean=float(off.mean()),**r)); print(seed,k,c,round(r['test_f1'],4),round(float(off.mean()),4),flush=True)
pd.DataFrame(rows).to_csv('ablation_A2.csv',index=False)
