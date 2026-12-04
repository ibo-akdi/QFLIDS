import numpy as np
from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import f1_score, balanced_accuracy_score
from pathlib import Path
REPO=Path(__file__).resolve().parents[2]
U=str(REPO/'results'/'clean_revalidation'/'e1_rare_seed{}'/'data'/'clean_encoded_splits.npz')
def load(seed):
    z=np.load(U.format(seed)); return {k:z[k] for k in z.files}
class Prep:
    def __init__(s,k): s.k=k
    def fit(s,X):
        s.keep=np.where(X.std(0)>=1e-10)[0]; X=X[:,s.keep]
        s.rs=RobustScaler().fit(X); Z=s.rs.transform(X)
        s.pca=PCA(n_components=s.k,random_state=42).fit(Z); P=s.pca.transform(Z)
        s.mm=MinMaxScaler(feature_range=(0,np.pi),clip=True).fit(P); return s
    def transform(s,X): return s.mm.transform(s.pca.transform(s.rs.transform(X[:,s.keep])))
def states(X, reps=2, scale=1.0):
    X=np.asarray(X,float)*scale; N,n=X.shape; d=2**n
    bits=((np.arange(d)[:,None]>>(n-1-np.arange(n))[None,:])&1)  # wire0 = MSB
    z=1-2*bits  # (d,n)
    psi=np.zeros((N,d),complex); psi[:,0]=1
    pairs=[(i,i+1) for i in range(n-1)]+([(n-1,0)] if n>2 else [])
    for _ in range(reps):
        for q in range(n):
            c=np.cos(X[:,q]/2); s=np.sin(X[:,q]/2)
            psi=psi.reshape(N,2**q,2,2**(n-q-1))
            a=psi[:,:,0,:].copy(); b=psi[:,:,1,:].copy()
            psi[:,:,0,:]=c[:,None,None]*a-s[:,None,None]*b
            psi[:,:,1,:]=s[:,None,None]*a+c[:,None,None]*b
            psi=psi.reshape(N,d)
        phase=np.zeros((N,d))
        for i,j in pairs:
            th=X[:,i]*X[:,j]; phase+= -0.5*th[:,None]*(z[:,i]*z[:,j])[None,:]
        psi=psi*np.exp(1j*phase)
    return psi
def kern(A,B=None,scale=1.0):
    sa=states(A,scale=scale); sb=sa if B is None else states(B,scale=scale)
    K=np.abs(sa.conj()@sb.T)**2
    if B is None: K=(K+K.T)/2; np.fill_diagonal(K,1.0)
    return K
def metr(y,p): return f1_score(y,p,labels=list(range(9)),average='macro',zero_division=0), balanced_accuracy_score(y,p)
def nystrom_T(Zl,ridge=1e-6,scale=1.0):
    K=kern(Zl,scale=scale); K=(K+K.T)/2; w,V=np.linalg.eigh(K)
    thr=max(w.max()*1e-8,1e-10); keep=w>thr
    return V[:,keep]/np.sqrt(w[keep]+ridge)[None,:]
