import sys; sys.path.insert(0,'.')
from qk import *
for seed in [42,123,2026]:
    D=load(seed)
    P=Prep(4).fit(D['Xtr']); Z=P.transform(D['Xtr'])
    print(seed,'prep max diff',np.abs(Z-D['Ztr']).max())
    Ktr=kern(D['Ztr']); Kte=kern(D['Zte'],D['Ztr'])
    m=SVC(kernel='precomputed',C=5,class_weight='balanced').fit(Ktr,D['ytr'])
    print(seed,'E1 QKSVM fixed',[round(v,4) for v in metr(D['yte'],m.predict(Kte))])
    rng=np.random.default_rng(seed); L=rng.uniform(0,np.pi,size=(16,4)); T=nystrom_T(L)
    Ftr=kern(D['Ztr'],L)@T; Fte=kern(D['Zte'],L)@T
    c=SVC(kernel='precomputed',C=5,class_weight='balanced').fit(Ftr@Ftr.T,D['ytr'])
    print(seed,'E2 central',[round(v,6) for v in metr(D['yte'],c.predict(Fte@Ftr.T))], T.shape)
