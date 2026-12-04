from pathlib import Path
import json, time, hashlib, platform
import numpy as np, pandas as pd, yaml
from sklearn.svm import SVC
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report
from src.config import load_config
from src.data_pipeline import build_quantum_dataset
from src.baselines import run_classical_baselines, build_comparison_table
from src.quantum_kernel import compute_kernel_matrix, validate_kernel_matrix, compute_kernel_target_alignment
from src.metrics import evaluate_predictions, save_metrics_to_csv

SEED=42
OUT=Path('results/academic_e1_rare_class_seed42_20261019')
OUT.mkdir(parents=True,exist_ok=True)
for d in ['data','E1','classical_raw','classical_pca4','kernels']: (OUT/d).mkdir(exist_ok=True)
start=time.perf_counter()
config_path=Path('configs/academic_rare_class.yaml')
cfg=load_config(str(config_path))
cfg.seeds=[SEED]; cfg.data.random_seed=SEED
# Dataset sampling + train-only PCA; saves support, raw-source counts, hashes, preprocessing stats.
cache=OUT/'data/sampled_splits.npz'
if cache.exists():
 z=np.load(cache,allow_pickle=True); Xtr=z['Xtr']; Xv=z['Xv']; Xte=z['Xte']; Ztr=z['Ztr']; Zv=z['Zv']; Zte=z['Zte']; ytr=z['ytr']; yv=z['yv']; yte=z['yte']; names=z['names'].tolist()
else:
 ds=build_quantum_dataset(cfg.data,seed=SEED,results_dir=str(OUT/'data'),preprocessor_save_path=str(OUT/'data/preprocessor.pkl'))
 Xtr=np.asarray(ds['X_train']); Xv=np.asarray(ds['X_val']); Xte=np.asarray(ds['X_test'])
 Ztr=np.asarray(ds['X_train_enc']); Zv=np.asarray(ds['X_val_enc']); Zte=np.asarray(ds['X_test_enc'])
 ytr=np.asarray(ds['y_train']); yv=np.asarray(ds['y_val']); yte=np.asarray(ds['y_test']); names=ds['class_names']
 np.savez_compressed(cache,Xtr=Xtr,Xv=Xv,Xte=Xte,Ztr=Ztr,Zv=Zv,Zte=Zte,ytr=ytr,yv=yv,yte=yte,names=np.asarray(names))
def sample_hash(X,y): return hashlib.sha256(np.ascontiguousarray(np.column_stack([X,y])).view(np.uint8)).hexdigest()
def counts(y): return {str(names[i]):int((y==i).sum()) for i in range(len(names))}
# Save split identities using raw feature+label arrays, and same-row contract.
ident={'seed':SEED,'config':str(config_path),'sizes':{'train':len(ytr),'validation':len(yv),'test':len(yte)},'raw_feature_label_sha256':{'train':sample_hash(Xtr,ytr),'validation':sample_hash(Xv,yv),'test':sample_hash(Xte,yte)},'supports':{'train':counts(ytr),'validation':counts(yv),'test':counts(yte)},'pca_fit_split':'train_only','test_use':'final evaluation only','same_train_test_rows_all_models':True,'class_names':list(names)}
(OUT/'data/split_manifest.json').write_text(json.dumps(ident,indent=2,ensure_ascii=False),encoding='utf-8')
# Standard E1 models: 5 raw + 5 PCA4. All use the same row indices.
all_metrics=[]
all_metrics.extend(run_classical_baselines(Xtr,ytr,Xte,yte,names,task='multiclass',seed=SEED,experiment_name='E1_rare_class_raw',results_dir=str(OUT/'classical_raw')))
pca_metrics=run_classical_baselines(Ztr,ytr,Zte,yte,names,task='multiclass',seed=SEED,experiment_name='E1_rare_class_PCA4',results_dir=str(OUT/'classical_pca4'))
for m in pca_metrics: m.model_name='PCA4_'+m.model_name
all_metrics.extend(pca_metrics)
# Kernel matrices: train and validation first; no test kernel until selection is complete.
Ktr,tktr=compute_kernel_matrix(Ztr,show_progress=False,desc='Rare E1 train kernel')
Kv,tkv=compute_kernel_matrix(Zv,Ztr,show_progress=False,desc='Rare E1 validation kernel')
np.save(OUT/'kernels/K_train.npy',Ktr); np.save(OUT/'kernels/K_validation_train.npy',Kv)
# Matched PCA4 RBF-SVM kernels; gamma='scale' derived strictly from train features.
gamma=1.0/(Ztr.shape[1]*float(Ztr.var()))
Rtr=rbf_kernel(Ztr,Ztr,gamma=gamma); Rv=rbf_kernel(Zv,Ztr,gamma=gamma)
# Validation-only limited grid for both kernels.
Cs=[0.1,1.0,5.0,10.0,50.0]; weights=['balanced',None]
sweep=[]
for label,ktr,kval in [('QKSVM_IQP',Ktr,Kv),('PCA4_RBF_SVM',Rtr,Rv)]:
 for C in Cs:
  for weight in weights:
   svm=SVC(kernel='precomputed',C=C,class_weight=weight,probability=True,random_state=SEED)
   svm.fit(ktr,ytr); pred=svm.predict(kval)
   sweep.append({'model':label,'C':C,'class_weight':weight or 'none','validation_accuracy':accuracy_score(yv,pred),'validation_balanced_accuracy':balanced_accuracy_score(yv,pred),'validation_macro_f1':f1_score(yv,pred,average='macro',zero_division=0),'validation_pred_counts':json.dumps(counts(pred),ensure_ascii=False)})
pd.DataFrame(sweep).to_csv(OUT/'E1/validation_sweep.csv',index=False)
selected={}
for label in ['QKSVM_IQP','PCA4_RBF_SVM']:
 sub=pd.DataFrame([r for r in sweep if r['model']==label]).sort_values(['validation_macro_f1','validation_balanced_accuracy','C'],ascending=[False,False,True])
 best=sub.iloc[0]; selected[label]={'C':float(best.C),'class_weight':None if best.class_weight=='none' else 'balanced','validation_macro_f1':float(best.validation_macro_f1),'validation_balanced_accuracy':float(best.validation_balanced_accuracy)}
# Final test kernel only after validation selection is frozen.
Kt,tkt=compute_kernel_matrix(Zte,Ztr,show_progress=False,desc='Rare E1 final test kernel')
np.save(OUT/'kernels/K_test_train.npy',Kt)
Rt=rbf_kernel(Zte,Ztr,gamma=gamma)
# Build QKSVM fixed E1 config and validation-selected diagnostic; RBF equivalents.
extra=[]
all_confusions={}
for label,ktr,kte in [('QKSVM_Centralized_Clean',Ktr,Kt),('PCA4_ClassicalRBF_SVM',Rtr,Rt)]:
 kernel_label='QKSVM_IQP' if label.startswith('QKSVM') else 'PCA4_RBF_SVM'
 settings=[('fixed_E1_C5_balanced',5.0,'balanced'),('validation_selected',selected[kernel_label]['C'],selected[kernel_label]['class_weight'])]
 for setting,C,weight in settings:
  svm=SVC(kernel='precomputed',C=C,class_weight=weight,probability=True,random_state=SEED)
  tf=time.perf_counter(); svm.fit(ktr,ytr); fit=time.perf_counter()-tf
  ti=time.perf_counter(); pred=svm.predict(kte); proba=svm.predict_proba(kte); infer=time.perf_counter()-ti
  aligned=np.zeros((len(yte),len(names)))
  for j,c in enumerate(svm.classes_): aligned[:,int(c)]=proba[:,j]
  metric=evaluate_predictions(yte,pred,aligned,names,task='multiclass',model_name=label if setting.startswith('fixed') else label+'_validation_selected',experiment_name='E1_rare_class_seed42',seed=SEED,n_train=len(ytr),train_time_sec=fit,inference_time_sec=infer,kernel_time_sec=(tktr+tkt if kernel_label=='QKSVM_IQP' else 0),print_report=False)
  metric.total_time_sec=fit+infer+(tktr+tkt if kernel_label=='QKSVM_IQP' else 0)
  if setting.startswith('fixed') and kernel_label=='QKSVM_IQP': all_metrics.append(metric)
  extra.append({'model':kernel_label,'setting':setting,'C':C,'class_weight':weight or 'none','metrics':metric.to_flat_dict(),'predicted_counts':counts(pred),'per_class':classification_report(yte,pred,labels=np.arange(len(names)),target_names=list(names),output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(yte,pred,labels=np.arange(len(names))).tolist()})
  all_confusions[metric.model_name]=metric.confusion_matrix
# exactly 11 primary models expected
if len(all_metrics)!=11: raise RuntimeError(f'Expected 11 primary E1 models, got {len(all_metrics)}')
# Save primary metric records and comparison table; postprocess provides model names and core metrics.
save_metrics_to_csv(all_metrics,str(OUT/'E1/e1_raw_results.csv'))
comparison=build_comparison_table(all_metrics,output_path=str(OUT/'E1/table_model_comparison.csv'))
# Per-class metrics for every primary model; support and null if class not present and not predicted.
per=[]
for m in all_metrics:
 for n in names:
  per.append({'model':m.model_name,'class':n,'precision':m.per_class_precision.get(n),'recall':m.per_class_recall.get(n),'f1':m.per_class_f1.get(n),'support':m.per_class_support.get(n,0)})
pd.DataFrame(per).to_csv(OUT/'E1/e1_per_class_metrics.csv',index=False)
(OUT/'E1/e1_confusion_matrices.json').write_text(json.dumps({m.model_name:{'labels':names,'matrix':m.confusion_matrix} for m in all_metrics},indent=2,ensure_ascii=False),encoding='utf-8')
(OUT/'E1/validation_selected_results.json').write_text(json.dumps(extra,indent=2,ensure_ascii=False),encoding='utf-8')
# Kernel diagnostics (train only).
Ksym=(Ktr+Ktr.T)/2; eig=np.linalg.eigvalsh(Ksym); pos=np.clip(eig,0,None); probs=pos/pos.sum(); ent=-float(np.sum(probs[probs>0]*np.log(probs[probs>0])))
Y=np.eye(len(names))[ytr.astype(int)]; H=np.eye(len(ytr))-np.ones((len(ytr),len(ytr)))/len(ytr); Kc=H@Ksym@H; Yc=H@(Y@Y.T)@H
kta=float(np.sum(Kc*Yc)/(np.linalg.norm(Kc,'fro')*np.linalg.norm(Yc,'fro')))
tri=np.triu_indices(len(ytr),1); same=(ytr[:,None]==ytr[None,:])[tri]; vals=Ktr[tri]
def summary(a): return {'n':int(len(a)),'mean':float(a.mean()),'std':float(a.std()),'median':float(np.median(a)),'q05':float(np.quantile(a,.05)),'q95':float(np.quantile(a,.95))}
pairs={'within_class':summary(vals[same]),'between_class':summary(vals[~same]),'by_pair':[]}
for a in range(len(names)):
 for b in range(a,len(names)):
  mask=(((ytr[:,None]==a)&(ytr[None,:]==b))|((ytr[:,None]==b)&(ytr[None,:]==a)))
  q=Ktr[np.triu(mask,1)]
  if len(q): pairs['by_pair'].append({'class_a':names[a],'class_b':names[b],**summary(q)})
val_kernel={'matrix_shape':list(Ktr.shape),'symmetry_error':float(np.max(np.abs(Ktr-Ktr.T))),'diagonal_mean':float(np.diag(Ktr).mean()),'diagonal_min':float(np.diag(Ktr).min()),'diagonal_max':float(np.diag(Ktr).max()),'eigen_min':float(eig.min()),'eigen_max':float(eig.max()),'n_eigen_below_minus_1e_10':int((eig < -1e-10).sum()),'effective_rank_entropy':float(np.exp(ent)),'effective_rank_participation_ratio':float(pos.sum()**2/(pos@pos)),'top10_eigenvalue_share':float(pos[-10:].sum()/pos.sum()),'centered_onehot_kta':kta,'train_kernel_time_sec':tktr,'validation_kernel_time_sec':tkv,'test_kernel_time_sec':tkt,'rbf_gamma_train_only':gamma}
(OUT/'kernels/kernel_diagnostics.json').write_text(json.dumps(val_kernel,indent=2),encoding='utf-8'); (OUT/'kernels/class_similarity.json').write_text(json.dumps(pairs,indent=2,ensure_ascii=False),encoding='utf-8')
# Config, run manifest, concise report.
(OUT/'academic_rare_class.yaml').write_text(config_path.read_text(encoding='utf-8'),encoding='utf-8')
manifest={'experiment':'E1_rare_class_pilot','status':'success','seed':SEED,'config':'configs/academic_rare_class.yaml','config_sha256':hashlib.sha256(config_path.read_bytes()).hexdigest(),'runtime_sec':time.perf_counter()-start,'dataset_sizes':ident['sizes'],'supports':ident['supports'],'split_hashes':ident['raw_feature_label_sha256'],'preprocessing_fit':'train_only','test_role':'final evaluation only after validation selection','validation_grid':{'C':Cs,'class_weight':['balanced',None],'selection_metric':'validation_macro_f1'},'validation_selected':selected,'kernel_diagnostics':'kernels/kernel_diagnostics.json','models':[m.model_name for m in all_metrics],'same_train_test_rows_all_models':True,'E2_E9_started':False}
(OUT/'e1_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
print('OUT',OUT.resolve()); print('RUNTIME',manifest['runtime_sec']); print('SUPPORTS',json.dumps(ident['supports'],ensure_ascii=False)); print('KERNEL',json.dumps(val_kernel)); print('SELECTED',json.dumps(selected)); print(comparison.to_string(index=False)); print('PER_CLASS',str(OUT/'E1/e1_per_class_metrics.csv'))

