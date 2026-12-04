"""Seed-42 controlled diagnosis of rare-class Fed-QKSVM."""
import hashlib, json, pickle, time
import math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.svm import SVC
from src.config import load_config
from src.federation import FedQKSVMClient, FedQKSVMServer, _partition_evaluation_data, _sum_confusion_matrices
from src.metrics import evaluate_confusion_matrix
from src.quantum_kernel import compute_kernel_matrix

SEED=42
E1=Path('results/academic_e1_rare_class_seed42_20261019')
E2=Path('results/academic_e2_rare_class_seed42_20261019')
OUT=Path('results/fed_qksvm_diagnostics_rare_seed42_20261020_v3')
OUT.mkdir(parents=True,exist_ok=False)
for d in ('central','federated','features'): (OUT/d).mkdir()
cfg=load_config('configs/academic_rare_class.yaml'); cfg.data.random_seed=SEED
d=np.load(E1/'data/sampled_splits.npz',allow_pickle=True)
Xtr,Xv,Xte=d['Ztr'],d['Zv'],d['Zte']; ytr,yv,yte=d['ytr'],d['yv'],d['yte']; names=d['names'].tolist()
raw=[d[k] for k in ('Xtr','Xv','Xte')]
def sh(X,y): return hashlib.sha256(np.ascontiguousarray(np.column_stack([X,y])).view(np.uint8)).hexdigest()
hashes={k:sh(X,y) for k,X,y in zip(('train','validation','test'),raw,(ytr,yv,yte))}
e1m=json.loads((E1/'data/split_manifest.json').read_text(encoding='utf-8-sig'))
e2m=json.loads((E2/'e2_manifest.json').read_text(encoding='utf-8-sig'))
assert hashes==e1m['raw_feature_label_sha256']
assert hashes=={'train':e2m['split_raw_feature_label_sha256']['train'],'validation':e2m['split_raw_feature_label_sha256']['val'],'test':e2m['split_raw_feature_label_sha256']['test']}
idxrec=json.loads((E2/'clients/client_train_indices.json').read_text(encoding='utf-8-sig'))
idx=[np.asarray(x['train_indices'],int) for x in idxrec]
assert np.array_equal(np.sort(np.concatenate(idx)),np.arange(len(ytr)))
clients3=[(Xtr[i],ytr[i]) for i in idx]

def diag(K,y):
    K=np.asarray(K,float); Kc=K-K.mean(0,keepdims=True)-K.mean(1,keepdims=True)+K.mean()
    e=np.clip(np.linalg.eigvalsh((Kc+Kc.T)/2),0,None); p=e[e>0]/max(e.sum(),1e-300)
    Y=np.eye(len(names))[y.astype(int)]; Yc=Y-Y.mean(0,keepdims=True); T=Yc@Yc.T
    tri=np.triu_indices(len(y),1); same=y[tri[0]]==y[tri[1]]; sd=np.sqrt(np.maximum(np.diag(K),1e-15)); cos=K/np.outer(sd,sd); v=cos[tri]
    def st(a): return {'n':int(len(a)),'mean':float(np.mean(a)),'std':float(np.std(a)),'median':float(np.median(a)),'q05':float(np.quantile(a,.05)),'q95':float(np.quantile(a,.95))}
    return {'shape':list(K.shape),'diagonal_mean':float(np.diag(K).mean()),'effective_rank_entropy':float(np.exp(-np.sum(p*np.log(p)))) if len(p) else 0.,'effective_rank_participation_ratio':float(e.sum()**2/max((e**2).sum(),1e-300)),'centered_onehot_kta':float(np.sum(Kc*T)/max(np.linalg.norm(Kc)*np.linalg.norm(T),1e-300)),'within_class_cosine':st(v[same]),'between_class_cosine':st(v[~same]),'within_minus_between_mean':float(v[same].mean()-v[~same].mean()),'feature_variance_per_dimension':np.var(K,axis=0).tolist(),'mean_feature_variance':float(np.var(K,axis=0).mean())}
def metrics(y,pred,model):
    return {'model':model,'accuracy':float(accuracy_score(y,pred)),'balanced_accuracy':float(balanced_accuracy_score(y,pred)),'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),'confusion_matrix':confusion_matrix(y,pred,labels=np.arange(len(names))).tolist(),'per_class':classification_report(y,pred,labels=np.arange(len(names)),target_names=names,output_dict=True,zero_division=0)}

# Read-only fixed full-kernel reference, including validation-only fixed-C row.
e1rows=pd.read_csv(E1/'E1/e1_raw_results.csv'); full=e1rows[e1rows.model_name.eq('QKSVM_Centralized_Clean')].iloc[0].to_dict()
sweep=pd.read_csv(E1/'E1/validation_sweep.csv'); qv=sweep[(sweep.model=='QKSVM_IQP')&(sweep.C==5.)&(sweep.class_weight=='balanced')].iloc[0]
Kfull=np.load(E1/'kernels/K_train.npy'); exact_diag=json.loads((E1/'kernels/kernel_diagnostics.json').read_text(encoding='utf-8'))
np.save(OUT/'features/K_exact_train_reference.npy',Kfull)

# Construct exact same deterministic synthetic anchors and Nyström transform as E2.
states={}; central_rows=[]; test_rows=[]; central_models={}
for rank in (8,16):
    server=FedQKSVMServer(n_clients=3,C=cfg.svm.C,aggregation=cfg.federated.aggregation,class_weight_exp=cfg.federated.class_weight_exponent,noise_weight_exp=cfg.federated.noise_weight_exponent,max_sv=rank,seed=SEED)
    state=server.initialize(None,None,n_classes=len(names),landmark_source='synthetic',angle_min=0.0,angle_max=math.pi)
    if rank==8:
        with open(E2/'E2/federated/checkpoint_round_02.pkl','rb') as f: old=pickle.load(f)['global_state']
        assert np.array_equal(state.support_vectors,old.support_vectors) and np.array_equal(state.nystrom_transform,old.nystrom_transform)
    Kta,ttrain=compute_kernel_matrix(Xtr,state.support_vectors,show_progress=False,desc=f'r{rank}-train-landmarks'); Ptr=Kta@state.nystrom_transform
    Kva,tval=compute_kernel_matrix(Xv,state.support_vectors,show_progress=False,desc=f'r{rank}-val-landmarks'); Pv=Kva@state.nystrom_transform
    Kn=Ptr@Ptr.T; clf=SVC(kernel='precomputed',C=cfg.svm.C,class_weight=cfg.svm.class_weight,probability=False,random_state=SEED)
    t=time.perf_counter(); clf.fit(Kn,ytr); fit=time.perf_counter()-t
    pv=clf.predict(Pv@Ptr.T)
    row={'model':f'Central-Nystrom-SVC-rank{rank}','rank':rank,'landmark_source':'synthetic','landmark_seed':SEED,'landmark_sha256':hashlib.sha256(np.ascontiguousarray(state.support_vectors).view(np.uint8)).hexdigest(),'transform_sha256':hashlib.sha256(np.ascontiguousarray(state.nystrom_transform).view(np.uint8)).hexdigest(),'validation_accuracy':accuracy_score(yv,pv),'validation_balanced_accuracy':balanced_accuracy_score(yv,pv),'validation_macro_f1':f1_score(yv,pv,average='macro',zero_division=0),'fit_sec':fit,'C':cfg.svm.C,'class_weight':cfg.svm.class_weight,'optimizer':'sklearn precomputed-kernel SVC'}
    central_rows.append(row); central_models[rank]=clf
    kd=diag(Kn,ytr); kd['relative_frobenius_error_vs_exact']=float(np.linalg.norm(Kfull-Kn)/np.linalg.norm(Kfull)); kd['kernel_correlation_vs_exact']=float(np.corrcoef(Kfull.ravel(),Kn.ravel())[0,1]); kd['feature_variance_per_dimension']=np.var(Ptr,axis=0).tolist()
    states[rank]={'state':state,'Ptr':Ptr,'Pv':Pv,'diag':kd,'train_sec':ttrain,'val_sec':tval}
    np.savez_compressed(OUT/f'features/rank{rank}_train_features.npz',Phi_train=Ptr,anchors=state.support_vectors,transform=state.nystrom_transform)
    (OUT/f'central/rank{rank}_metrics.json').write_text(json.dumps({'validation':metrics(yv,pv,row['model']),'settings':row},indent=2,ensure_ascii=False),encoding='utf-8')

feature_diagnostics={'exact_full_kernel':diag(Kfull,ytr)}
for r in (8,16): feature_diagnostics[f'nystrom_rank_{r}']=states[r]['diag']
(OUT/'features/kernel_feature_diagnostics.json').write_text(json.dumps(feature_diagnostics,indent=2,ensure_ascii=False),encoding='utf-8')

# A single 10-round prefix run per rank captures 2/5/10 checkpoints. Additional
# two-round controls change only client count or the gradient working-set size.
specs=[{'name':'fed3_rank8_sub8','rank':8,'clients':clients3,'sub':8,'rounds':10},
       {'name':'fed3_rank16_sub8','rank':16,'clients':clients3,'sub':8,'rounds':10},
       {'name':'fed1_rank8_full','rank':8,'clients':[(Xtr,ytr)],'sub':len(ytr),'rounds':2},
       {'name':'fed3_rank8_full','rank':8,'clients':clients3,'sub':max(map(lambda p:len(p[1]),clients3)),'rounds':2}]
round_rows=[]; selected_rows=[]; weights_for_test=[]
for spec in specs:
    r=spec['rank']; n=len(spec['clients']); base=states[r]['state']
    srv=FedQKSVMServer(n_clients=n,C=cfg.svm.C,aggregation=cfg.federated.aggregation,class_weight_exp=cfg.federated.class_weight_exponent,noise_weight_exp=cfg.federated.noise_weight_exponent,max_sv=r,seed=SEED)
    state=srv.initialize(None,None,n_classes=len(names),landmark_source='synthetic',angle_min=0.0,angle_max=math.pi)
    assert np.array_equal(state.support_vectors,base.support_vectors) and np.array_equal(state.nystrom_transform,base.nystrom_transform)
    vs=_partition_evaluation_data(Xv,yv,n,SEED+71); ts=_partition_evaluation_data(Xte,yte,n,SEED+97)
    cs=[FedQKSVMClient(k,x,y,n_qubits=cfg.quantum.n_qubits,C=cfg.svm.C,kernel_subsample=spec['sub'],privacy_mode='locality',class_names=names,seed=SEED+k,X_validation_local=vs[k][0],y_validation_local=vs[k][1],X_test_local=ts[k][0],y_test_local=ts[k][1]) for k,(x,y) in enumerate(spec['clients'])]
    snapshots={}; t0=time.perf_counter()
    for rnd in range(1,spec['rounds']+1):
        before=state.global_coefficients.copy(); contrib=[c.local_round(state,rnd) for c in cs]; gradnorm=[float(np.linalg.norm(c.gradient)) for c in contrib]
        state,rm=srv.aggregate(contrib,rnd)
        reports=[c.evaluate_local_split(state,'validation') for c in cs]; cm=_sum_confusion_matrices(reports,len(names))
        vm=evaluate_confusion_matrix(cm,class_names=names,task='multiclass',model_name=spec['name'],experiment_name='diagnostic',seed=SEED,n_train=len(ytr),n_test=len(yv),print_report=False)
        rm=srv.record_local_evaluation(rm,'validation',cm,sum(z.get('report_upload_bytes',0) for z in reports))
        scores=[c.evaluate_broadcast_model(state) for c in cs]; rm=srv.record_client_scores(rm,scores)
        row={'condition':spec['name'],'clients':n,'rank':r,'kernel_subsample':spec['sub'],'round':rnd,'validation_accuracy':float(vm.accuracy),'validation_balanced_accuracy':float(vm.balanced_accuracy),'validation_macro_f1':float(vm.macro_f1),'global_model_norm':float(np.linalg.norm(state.global_coefficients)),'global_model_delta_norm':float(np.linalg.norm(state.global_coefficients-before)),'client_gradient_norms':gradnorm,'client_train_macro_f1':[float(x['macro_f1']) for x in scores],'aggregation_weights':rm['aggregation_weights'],'round_sec':float(rm['round_time_sec']),'communication_bytes_cumulative':int(rm['total_comm_bytes']),'state_hash':state.to_hash()}
        round_rows.append(row)
        if rnd in (2,5,10): snapshots[rnd]=state.global_coefficients.copy()
    wall=time.perf_counter()-t0
    allowed=[2,5,10] if spec['rounds']==10 else [spec['rounds']]
    def vrow(x): return next(z for z in round_rows if z['condition']==spec['name'] and z['round']==x)
    chosen=max(allowed,key=lambda x:(vrow(x)['validation_macro_f1'],vrow(x)['validation_balanced_accuracy'],-x))
    selected_rows.append({'condition':spec['name'],'rank':r,'clients':n,'kernel_subsample':spec['sub'],'rounds_run':spec['rounds'],'validation_selected_round':chosen,'validation_macro_f1':vrow(chosen)['validation_macro_f1'],'validation_balanced_accuracy':vrow(chosen)['validation_balanced_accuracy'],'validation_accuracy':vrow(chosen)['validation_accuracy'],'fit_rounds_wall_sec':wall})
    np.savez_compressed(OUT/f'federated/{spec["name"]}_weights.npz',**{f'round{k}':v for k,v in snapshots.items()})
    for checkpoint in allowed: weights_for_test.append({'model':f'{spec["name"]}_round{checkpoint}','condition':spec['name'],'rank':r,'round':checkpoint,'weights':snapshots[checkpoint],'selected':checkpoint==chosen})

pd.DataFrame(round_rows).to_json(OUT/'federated/round_diagnostics.json',orient='records',indent=2)
pd.DataFrame(selected_rows).to_csv(OUT/'federated/validation_selected_conditions.csv',index=False)

# Once validation checkpoints are frozen, compute final test maps once per rank.
test_maps={}
for r in (8,16):
    s=states[r]['state']; Kte,sec=compute_kernel_matrix(Xte,s.support_vectors,show_progress=False,desc=f'r{r}-final-test-landmarks'); test_maps[r]=Kte@s.nystrom_transform
    np.save(OUT/f'features/rank{r}_test_features.npy',test_maps[r])
    clf=central_models[r]; ptr=states[r]['Ptr']; pred=clf.predict(test_maps[r]@ptr.T)
    m=metrics(yte,pred,f'Central-Nystrom-SVC-rank{r}'); m['split']='test'; m['test_map_sec']=sec; test_rows.append(m)
for c in weights_for_test:
    if c['selected'] or c['condition']=='fed1_rank8_full':
        m=metrics(yte,np.argmax(test_maps[c['rank']]@c['weights'],axis=1),c['model']); m.update({'split':'test','condition':c['condition'],'round':c['round'],'validation_selected':c['selected']}); test_rows.append(m)
(OUT/'test_reports.json').write_text(json.dumps(test_rows,indent=2,ensure_ascii=False),encoding='utf-8')

# Comparison includes exact E1 test reference (read-only), matched Nystrom controls,
# validation-selected federation variants, and pre-registered round diagnostics.
comparison=[{'model':'Central-full-kernel-QKSVM','accuracy':full['accuracy'],'balanced_accuracy':full['balanced_accuracy'],'macro_f1':full['macro_f1'],'validation_macro_f1':float(qv.validation_macro_f1),'source':'matched E1; read-only'}]
for row,m in zip(central_rows,test_rows[:2]): comparison.append({'model':row['model'],'accuracy':m['accuracy'],'balanced_accuracy':m['balanced_accuracy'],'macro_f1':m['macro_f1'],'validation_accuracy':row['validation_accuracy'],'validation_balanced_accuracy':row['validation_balanced_accuracy'],'validation_macro_f1':row['validation_macro_f1'],'source':'final test; selection validation-only'})
for s in selected_rows:
    m=next(z for z in test_rows if z.get('condition')==s['condition'] and z.get('round')==s['validation_selected_round'])
    comparison.append({'model':m['model'],'accuracy':m['accuracy'],'balanced_accuracy':m['balanced_accuracy'],'macro_f1':m['macro_f1'],'validation_accuracy':s['validation_accuracy'],'validation_balanced_accuracy':s['validation_balanced_accuracy'],'validation_macro_f1':s['validation_macro_f1'],'source':'validation-selected round; test descriptive'})
pd.DataFrame(comparison).to_csv(OUT/'comparison_selected_test.csv',index=False)

manifest={'experiment':'Fed-QKSVM controlled rare-class diagnosis','seed':SEED,'source_config':'configs/academic_rare_class.yaml','sizes':{'train':600,'validation':1000,'test':5000},'split_raw_feature_label_sha256':hashes,'same_splits_as_e1_e2':True,'train_only_pca':True,'test_use':'descriptive final metrics after validation selection frozen; no tuning','central_exact_reference':'E1 fixed C=5 balanced QKSVM, read-only','landmarks':{'source':'synthetic','seed':SEED,'central_and_federated_map_identical_by_rank':True,'ranks':[8,16]},'federated_optimizer':{'loss':'class-balanced squared hinge','aggregation':cfg.federated.aggregation,'learning_rate':0.1,'regularization':1/cfg.svm.C,'class_weighting':'inverse frequency over classes locally present, normalized mean 1','client_kernel_subsample_configured':8,'rounds_inspected':[2,5,10]},'controls':['single client, all 600 train rows, rank8, 2 rounds','three clients, all local train rows, rank8, 2 rounds','three clients, configured subsample8, rank8 and rank16, one 10-round prefix run'], 'E3_E9_started':False}
(OUT/'diagnostic_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
print('OUTPUT',OUT); print(pd.DataFrame(comparison).to_string(index=False)); print(pd.DataFrame(selected_rows).to_string(index=False))
