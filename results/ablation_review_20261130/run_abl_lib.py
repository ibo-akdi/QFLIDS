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
