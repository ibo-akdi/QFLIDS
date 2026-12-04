from pathlib import Path
import json, time, hashlib, sys
import numpy as np, pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.metrics.pairwise import rbf_kernel
from src.config import load_config
from src.data_pipeline import build_quantum_dataset
from src.quantum_kernel import compute_kernel_matrix

ROOT=Path('results/qksvm_diagnostics_natural_seed42_20261019')
ROOT.mkdir(parents=True, exist_ok=True)
(ROOT/'data').mkdir(exist_ok=True)
(ROOT/'kernels').mkdir(exist_ok=True)
# exact source config snapshot and split with same deterministic seeds
cfg=load_config('configs/academic_natural.yaml')
cache=ROOT/'data/encoded_splits.npz'
if cache.exists():
    z=np.load(cache,allow_pickle=True); Xtr=z['Xtr']; Xv=z['Xv']; Xte=z['Xte']; ytr=z['ytr']; yv=z['yv']; yte=z['yte']; names=z['names'].tolist()
else:
    ds=build_quantum_dataset(cfg.data, seed=42, results_dir=str(ROOT/'data'), preprocessor_save_path=str(ROOT/'data/preprocessor.pkl'))
    Xtr=np.asarray(ds['X_train_enc'],dtype=float); Xv=np.asarray(ds['X_val_enc'],dtype=float); Xte=np.asarray(ds['X_test_enc'],dtype=float)
    ytr=np.asarray(ds['y_train']); yv=np.asarray(ds['y_val']); yte=np.asarray(ds['y_test']); names=ds['class_names']
    np.savez_compressed(cache,Xtr=Xtr,Xv=Xv,Xte=Xte,ytr=ytr,yv=yv,yte=yte,names=np.asarray(names))
# Persist compact split identities and supports; use sampled encoded feature IDs as row fingerprints.
def arr_hash(X,y):
    return hashlib.sha256(np.ascontiguousarray(np.column_stack([X,y])).view(np.uint8)).hexdigest()
summary={'seed':42,'n_train':len(ytr),'n_validation':len(yv),'n_test':len(yte),'class_names':list(names),'train_support':{str(names[i]):int((ytr==i).sum()) for i in range(len(names))},'validation_support':{str(names[i]):int((yv==i).sum()) for i in range(len(names))},'test_support':{str(names[i]):int((yte==i).sum()) for i in range(len(names))},'split_hashes_encoded_and_labels':{'train':arr_hash(Xtr,ytr),'validation':arr_hash(Xv,yv),'test':arr_hash(Xte,yte)},'pca_fit':'train only','validation_use':'hyperparameter selection only','test_use':'final evaluation after selection only'}
(ROOT/'data/split_identity_supports.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
# PCA angle feature diagnostics
ang=[]
for j in range(Xtr.shape[1]):
    a=Xtr[:,j]
    ang.append({'feature':j,'train_min':float(a.min()),'train_max':float(a.max()),'train_mean':float(a.mean()),'train_std':float(a.std()),'train_fraction_near_0_or_pi':float(np.mean((a<0.05)|(a>np.pi-0.05))),'validation_mean':float(Xv[:,j].mean()),'validation_std':float(Xv[:,j].std()),'validation_fraction_near_0_or_pi':float(np.mean((Xv[:,j]<0.05)|(Xv[:,j]>np.pi-0.05)))})
pd.DataFrame(ang).to_csv(ROOT/'pca4_angle_diagnostics.csv',index=False)
# Kernel train and cross matrices. Test matrix deliberately deferred until val model selection completes.
Ktr,ttr=compute_kernel_matrix(Xtr,show_progress=False,desc='QKSVM diagnostic train kernel')
Kval,tval=compute_kernel_matrix(Xv,Xtr,show_progress=False,desc='QKSVM diagnostic validation kernel')
np.save(ROOT/'kernels/K_train.npy',Ktr); np.save(ROOT/'kernels/K_validation_train.npy',Kval)
# properties/eigen analysis
Ks=(Ktr+Ktr.T)/2
sym=float(np.max(np.abs(Ktr-Ktr.T)))
eig=np.linalg.eigvalsh(Ks)
pos=np.clip(eig,0,None); ps=pos/pos.sum(); entropy=float(-np.sum(ps[ps>0]*np.log(ps[ps>0])))
# Multiclass centered alignment with one-hot target kernel (valid for multiclass)
Y=np.eye(len(names))[ytr.astype(int)]; YK=Y@Y.T
H=np.eye(len(ytr))-np.ones_like(Ktr)/len(ytr)
Kc=H@Ks@H; Yc=H@YK@H
kta=float(np.sum(Kc*Yc)/(np.linalg.norm(Kc,'fro')*np.linalg.norm(Yc,'fro')))
# OvR centered alignment
ovr={}
for c,n in enumerate(names):
    yc=(ytr==c).astype(float); yc=yc-yc.mean(); T=np.outer(yc,yc)
    ovr[str(n)]=float(np.sum(Kc*T)/(np.linalg.norm(Kc,'fro')*np.linalg.norm(T,'fro'))) if np.linalg.norm(T)>0 else None
tri=np.triu_indices(len(ytr),1); same=(ytr[:,None]==ytr[None,:])[tri]; vals=Ktr[tri]
def describe(x):
 return {'n':int(len(x)),'mean':float(np.mean(x)),'std':float(np.std(x)),'median':float(np.median(x)),'q05':float(np.quantile(x,.05)),'q25':float(np.quantile(x,.25)),'q75':float(np.quantile(x,.75)),'q95':float(np.quantile(x,.95))}
pairs={'within_class_off_diagonal':describe(vals[same]),'between_class':describe(vals[~same]),'by_class_pair':[]}
for a in range(len(names)):
 for b in range(a,len(names)):
  m=((ytr[:,None]==a)&(ytr[None,:]==b)) | ((ytr[:,None]==b)&(ytr[None,:]==a))
  m=np.triu(m,1); q=Ktr[m]
  if len(q): pairs['by_class_pair'].append({'class_a':str(names[a]),'class_b':str(names[b]),**describe(q)})
kdiag={'matrix_shape':list(Ktr.shape),'validation_cross_shape':list(Kval.shape),'kernel_time_train_sec':ttr,'kernel_time_validation_sec':tval,'symmetry_max_abs_error':sym,'diagonal':describe(np.diag(Ktr)),'diagonal_max_abs_from_one':float(np.max(np.abs(np.diag(Ktr)-1))),'kernel_min':float(Ktr.min()),'kernel_max':float(Ktr.max()),'eigen_min':float(eig.min()),'eigen_max':float(eig.max()),'negative_eigenvalue_count_lt_minus_1e_10':int((eig < -1e-10).sum()),'negative_eigenvalue_mass_abs':float(np.abs(eig[eig<0]).sum()),'effective_rank_entropy':float(np.exp(entropy)),'effective_rank_entropy_normalized':float(np.exp(entropy)/len(eig)),'effective_rank_participation_ratio':float(pos.sum()**2/(pos@pos)),'top_10_eigenvalue_share':float(pos[-10:].sum()/pos.sum()),'kernel_target_alignment_centered_onehot':kta,'kernel_target_alignment_centered_ovr':ovr,'feature_state_dimension':16,'statevector_bytes_train_estimate_complex128':int(len(Xtr)*16*16)}
(ROOT/'kernel_diagnostics.json').write_text(json.dumps(kdiag,indent=2),encoding='utf-8'); (ROOT/'kernel_pair_similarity_summary.json').write_text(json.dumps(pairs,indent=2),encoding='utf-8'); pd.DataFrame(pairs['by_class_pair']).to_csv(ROOT/'kernel_class_pair_similarities.csv',index=False)
# Small validation-only tuning grid, identical train/val rows and class-weight options for both kernels.
Cs=[0.1,1.0,5.0,10.0,50.0]; weights=['balanced',None]
# Precompute RBF train/validation kernels using train-derived sklearn gamma='scale'.
gamma_scale=1.0/(Xtr.shape[1]*float(Xtr.var())); krbf=rbf_kernel(Xtr,Xtr,gamma=gamma_scale); krbfv=rbf_kernel(Xv,Xtr,gamma=gamma_scale)
rows=[]
for kernel_name,ktr,kv in [('QKSVM_IQP',Ktr,Kval),('PCA4_RBF_SVM',krbf,krbfv)]:
 for C in Cs:
  for cw in weights:
   model=SVC(kernel='precomputed',C=C,class_weight=cw,probability=True,random_state=42)
   model.fit(ktr,ytr); pred=model.predict(kv)
   rows.append({'model':kernel_name,'C':C,'class_weight':cw or 'none','validation_accuracy':accuracy_score(yv,pred),'validation_balanced_accuracy':balanced_accuracy_score(yv,pred),'validation_macro_f1':f1_score(yv,pred,average='macro',zero_division=0),'validation_pred_counts':json.dumps({str(names[i]):int((pred==i).sum()) for i in range(len(names))},ensure_ascii=False)})
sweep=pd.DataFrame(rows); sweep.to_csv(ROOT/'validation_sweep.csv',index=False)
selected={}
for m in ['QKSVM_IQP','PCA4_RBF_SVM']:
 sub=sweep[sweep.model==m].sort_values(['validation_macro_f1','validation_balanced_accuracy','C'],ascending=[False,False,True]); selected[m]={'C':float(sub.iloc[0].C),'class_weight':None if sub.iloc[0].class_weight=='none' else 'balanced','validation_macro_f1':float(sub.iloc[0].validation_macro_f1),'validation_balanced_accuracy':float(sub.iloc[0].validation_balanced_accuracy)}
# Once selection is complete, compute test features/kernel once and evaluate selected + original fixed C5 balanced configs.
Ktest,ttest=compute_kernel_matrix(Xte,Xtr,show_progress=False,desc='QKSVM diagnostic final test kernel')
np.save(ROOT/'kernels/K_test_train.npy',Ktest)
krbfte=rbf_kernel(Xte,Xtr,gamma=gamma_scale)
models=[]
for kernel_name,ktr,kte in [('QKSVM_IQP',Ktr,Ktest),('PCA4_RBF_SVM',krbf,krbfte)]:
 configs=[('E1_fixed_C5_balanced',5.0,'balanced')]
 s=selected[kernel_name]; configs.append(('validation_selected',s['C'],s['class_weight']))
 for label,C,cw in configs:
  model=SVC(kernel='precomputed',C=C,class_weight=cw,probability=True,random_state=42)
  t0=time.perf_counter(); model.fit(ktr,ytr); fit=time.perf_counter()-t0
  pred=model.predict(kte); proba=model.predict_proba(kte)
  cm=confusion_matrix(yte,pred,labels=np.arange(len(names)))
  report=classification_report(yte,pred,labels=np.arange(len(names)),target_names=list(names),output_dict=True,zero_division=0)
  models.append({'model':kernel_name,'setting':label,'C':C,'class_weight':cw or 'none','accuracy':accuracy_score(yte,pred),'balanced_accuracy':balanced_accuracy_score(yte,pred),'macro_f1':f1_score(yte,pred,average='macro',zero_division=0),'fit_sec':fit,'test_inference_sec_estimate':'included in total kernel test computation; SVC timing stored below','predicted_counts':{str(names[i]):int((pred==i).sum()) for i in range(len(names))},'per_class':report,'confusion_matrix':cm.tolist(),'proba_shape':list(proba.shape)})
(ROOT/'test_model_diagnostics.json').write_text(json.dumps(models,indent=2,ensure_ascii=False),encoding='utf-8')
(ROOT/'metadata.json').write_text(json.dumps({'seed':42,'config':'configs/academic_natural.yaml','config_sha256':hashlib.sha256(Path('configs/academic_natural.yaml').read_bytes()).hexdigest(),'rbf_gamma_scale_train_derived':gamma_scale,'validation_grid_C':Cs,'validation_class_weight':['balanced',None],'selected_validation_only':selected,'kernel_times_sec':{'train':ttr,'validation_cross':tval,'test_cross':ttest},'kernel_shapes':{'train':list(Ktr.shape),'validation':list(Kval.shape),'test':list(Ktest.shape)},'test_used_after_selection_only':True,'E2_E9_started':False,'rare_class_E1_started':False},indent=2),encoding='utf-8')
print(ROOT.resolve())
print(json.dumps(kdiag,indent=2))
print(json.dumps(selected,indent=2))
print(json.dumps([{k:m[k] for k in ['model','setting','C','class_weight','accuracy','balanced_accuracy','macro_f1','fit_sec','predicted_counts']} for m in models],indent=2,ensure_ascii=False))
print(f'KERNEL SECONDS train={ttr:.3f} val={tval:.3f} test={ttest:.3f}; total={ttr+tval+ttest:.3f}')

