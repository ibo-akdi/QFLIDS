"""Validation-first E2 check after fixing class-covering client subsampling."""
import hashlib, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, classification_report, f1_score
from sklearn.svm import SVC
from src.config import load_config
from src.federation import FedQKSVMClient, FedQKSVMServer, _partition_evaluation_data, _sum_confusion_matrices
from src.metrics import evaluate_confusion_matrix
from src.quantum_kernel import compute_kernel_matrix

SEED=42
E1=Path('results/academic_e1_rare_class_seed42_20261019')
E2=Path('results/academic_e2_rare_class_seed42_20261019')
OUT=Path('results/e2_subsample_fix_seed42_20261020')
OUT.mkdir(parents=True,exist_ok=False)
(OUT/'federated').mkdir(); (OUT/'central').mkdir()
cfg=load_config('configs/academic_rare_class.yaml'); cfg.data.random_seed=SEED
z=np.load(E1/'data/sampled_splits.npz',allow_pickle=True)
Xtr,Xv,Xte=z['Ztr'],z['Zv'],z['Zte']; ytr,yv,yte=z['ytr'],z['yv'],z['yte']; names=z['names'].tolist()
def split_hash(X,y): return hashlib.sha256(np.ascontiguousarray(np.column_stack((X,y))).view(np.uint8)).hexdigest()
raw=[z[k] for k in ('Xtr','Xv','Xte')]
hashes={k:split_hash(X,y) for k,X,y in zip(('train','validation','test'),raw,(ytr,yv,yte))}
e1m=json.loads((E1/'data/split_manifest.json').read_text(encoding='utf-8-sig'))
e2m=json.loads((E2/'e2_manifest.json').read_text(encoding='utf-8-sig'))
assert hashes==e1m['raw_feature_label_sha256']
assert hashes=={'train':e2m['split_raw_feature_label_sha256']['train'],'validation':e2m['split_raw_feature_label_sha256']['val'],'test':e2m['split_raw_feature_label_sha256']['test']}
client_ids=json.loads((E2/'clients/client_train_indices.json').read_text(encoding='utf-8-sig'))
indices=[np.asarray(x['train_indices'],int) for x in client_ids]
assert np.array_equal(np.sort(np.concatenate(indices)),np.arange(len(ytr)))
client_data=[(Xtr[i],ytr[i]) for i in indices]

def metric_row(y,pred,model,split,rank,round_id=None):
    return {'model':model,'split':split,'rank':rank,'round':round_id,
            'accuracy':float(accuracy_score(y,pred)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
            'confusion_matrix':confusion_matrix(y,pred,labels=np.arange(len(names))).tolist(),
            'per_class':classification_report(y,pred,labels=np.arange(len(names)),target_names=names,output_dict=True,zero_division=0)}

# Rank-specific central controls use the exact synthetic feature map broadcast
# to federated clients. Test scoring is deliberately postponed until validation
# selection for all conditions is frozen.
maps={}; central_models={}; central_val=[]; feature_ids={}
for rank in (8,16):
    init=FedQKSVMServer(n_clients=3,C=cfg.svm.C,aggregation=cfg.federated.aggregation,
          class_weight_exp=cfg.federated.class_weight_exponent,
          noise_weight_exp=cfg.federated.noise_weight_exponent,max_sv=rank,seed=SEED)
    state=init.initialize(None,None,n_classes=len(names),landmark_source='synthetic',angle_min=0.,angle_max=math.pi)
    if rank==8:
        import pickle
        with open(E2/'E2/federated/checkpoint_round_02.pkl','rb') as f: e2state=pickle.load(f)['global_state']
        assert np.array_equal(state.support_vectors,e2state.support_vectors)
        assert np.array_equal(state.nystrom_transform,e2state.nystrom_transform)
    kt,ttr=compute_kernel_matrix(Xtr,state.support_vectors,show_progress=False,desc=f'new-e2-r{rank}-train')
    kv,tv=compute_kernel_matrix(Xv,state.support_vectors,show_progress=False,desc=f'new-e2-r{rank}-validation')
    ptr=kt@state.nystrom_transform; pv=kv@state.nystrom_transform
    gram=ptr@ptr.T
    svc=SVC(kernel='precomputed',C=cfg.svm.C,class_weight=cfg.svm.class_weight,probability=False,random_state=SEED)
    t=time.perf_counter(); svc.fit(gram,ytr); fitsec=time.perf_counter()-t
    pred=svc.predict(pv@ptr.T)
    item=metric_row(yv,pred,f'Central-Nystrom-SVC-rank{rank}','validation',rank)
    item.update({'fit_sec':fitsec,'kernel_map_train_sec':ttr,'kernel_map_validation_sec':tv,'C':cfg.svm.C,'class_weight':cfg.svm.class_weight})
    central_val.append(item); central_models[rank]=svc
    maps[rank]={'state':state,'train':ptr,'validation':pv}
    feature_ids[rank]={'landmark_sha256':hashlib.sha256(np.ascontiguousarray(state.support_vectors).view(np.uint8)).hexdigest(),
                       'transform_sha256':hashlib.sha256(np.ascontiguousarray(state.nystrom_transform).view(np.uint8)).hexdigest()}
(OUT/'central/validation_metrics.json').write_text(json.dumps(central_val,indent=2,ensure_ascii=False),encoding='utf-8')

SUBSAMPLE=cfg.federated.kernel_subsample
ROUND_CHECKPOINTS=(2,5)
round_rows=[]; support_rows=[]; selected=[]; weights={}
for rank in (8,16):
    n=len(client_data)
    server=FedQKSVMServer(n_clients=n,C=cfg.svm.C,aggregation=cfg.federated.aggregation,
          class_weight_exp=cfg.federated.class_weight_exponent,
          noise_weight_exp=cfg.federated.noise_weight_exponent,max_sv=rank,seed=SEED)
    state=server.initialize(None,None,n_classes=len(names),landmark_source='synthetic',angle_min=0.,angle_max=math.pi)
    assert np.array_equal(state.support_vectors,maps[rank]['state'].support_vectors)
    assert np.array_equal(state.nystrom_transform,maps[rank]['state'].nystrom_transform)
    valshards=_partition_evaluation_data(Xv,yv,n,SEED+71)
    testshards=_partition_evaluation_data(Xte,yte,n,SEED+97)
    clients=[FedQKSVMClient(k,x,y,n_qubits=cfg.quantum.n_qubits,C=cfg.svm.C,
              kernel_subsample=SUBSAMPLE,privacy_mode='locality',class_names=names,seed=SEED+k,
              X_validation_local=valshards[k][0],y_validation_local=valshards[k][1],
              X_test_local=testshards[k][0],y_test_local=testshards[k][1]) for k,(x,y) in enumerate(client_data)]
    per_rank=[]; t0=time.perf_counter()
    for rnd in range(1,max(ROUND_CHECKPOINTS)+1):
        before=state.global_coefficients.copy()
        contributions=[c.local_round(state,rnd) for c in clients]
        state,rm=server.aggregate(contributions,rnd)
        for c in clients:
            counts={label:int(c.gradient_subsample_class_counts[label]) for label in names}
            support_rows.extend([{'rank':rank,'round':rnd,'client_id':c.client_id,
                    'client_train_n':len(c.y_local),'gradient_subsample_n':len(c.y_sub),
                    'class':label,'gradient_support':counts[label],
                    'client_train_support':int(np.sum(c.y_local==i))}
                    for i,label in enumerate(names)])
        reports=[c.evaluate_local_split(state,'validation') for c in clients]
        cm=_sum_confusion_matrices(reports,len(names))
        vm=evaluate_confusion_matrix(cm,class_names=names,task='multiclass',model_name=f'Fed-Nystrom-r{rank}',experiment_name='E2-subsample-fix',seed=SEED,n_train=len(ytr),n_test=len(yv),print_report=False)
        rm=server.record_local_evaluation(rm,'validation',cm,sum(r.get('report_upload_bytes',0) for r in reports))
        local_scores=[c.evaluate_broadcast_model(state) for c in clients]
        rm=server.record_client_scores(rm,local_scores)
        row={'condition':f'Fed-Nystrom-rank{rank}-sub{SUBSAMPLE}','rank':rank,'kernel_subsample':SUBSAMPLE,
             'round':rnd,'validation_accuracy':float(vm.accuracy),
             'validation_balanced_accuracy':float(vm.balanced_accuracy),
             'validation_macro_f1':float(vm.macro_f1),
             'validation_confusion_matrix':cm.tolist(),
             'validation_per_class':classification_report(yv,np.argmax(maps[rank]['validation']@state.global_coefficients,axis=1),labels=np.arange(len(names)),target_names=names,output_dict=True,zero_division=0),
             'client_gradient_norms':[float(np.linalg.norm(c.gradient)) for c in contributions],
             'global_model_norm':float(np.linalg.norm(state.global_coefficients)),
             'global_model_delta_norm':float(np.linalg.norm(state.global_coefficients-before)),
             'client_local_train_macro_f1':[float(s['macro_f1']) for s in local_scores],
             'client_gradient_subsample_class_counts':[{ 'client_id':c.client_id,'n':len(c.y_sub),**c.gradient_subsample_class_counts} for c in clients],
             'aggregation_weights':rm['aggregation_weights'],'round_sec':float(rm['round_time_sec']),
             'communication_bytes_cumulative':int(rm['total_comm_bytes'])}
        round_rows.append(row); per_rank.append(row); weights[(rank,rnd)]=state.global_coefficients.copy()
    elapsed=time.perf_counter()-t0
    best=max(per_rank,key=lambda r:(r['validation_macro_f1'],r['validation_balanced_accuracy'],-r['round']))
    selected.append({'rank':rank,'kernel_subsample':SUBSAMPLE,'rounds_run':max(ROUND_CHECKPOINTS),
       'selected_round':best['round'],'validation_macro_f1':best['validation_macro_f1'],
       'validation_balanced_accuracy':best['validation_balanced_accuracy'],
       'validation_accuracy':best['validation_accuracy'],'rounds_wall_sec':elapsed,
       'selection_rule':'validation Macro-F1, then Balanced Accuracy, then fewer rounds'})

# Freeze all validation-based choices, then evaluate held-out test only for these.
test_rows=[]
for rank in (8,16):
    st=maps[rank]['state']; kt,sec=compute_kernel_matrix(Xte,st.support_vectors,show_progress=False,desc=f'final-e2-test-r{rank}')
    pte=kt@st.nystrom_transform
    np.save(OUT/f'rank{rank}_test_features.npy',pte)
    ptr=maps[rank]['train']; clf=central_models[rank]
    cp=clf.predict(pte@ptr.T)
    cm=metric_row(yte,cp,f'Central-Nystrom-SVC-rank{rank}','test',rank); cm['test_kernel_map_sec']=sec; test_rows.append(cm)
    rnd=next(x['selected_round'] for x in selected if x['rank']==rank)
    fp=np.argmax(pte@weights[(rank,rnd)],axis=1)
    fm=metric_row(yte,fp,f'Fed-Nystrom-rank{rank}-sub{SUBSAMPLE}-round{rnd}','test',rank,rnd); fm['validation_selected']=True; test_rows.append(fm)

pd.DataFrame(round_rows).drop(columns=['validation_per_class','validation_confusion_matrix','client_gradient_subsample_class_counts']).to_csv(OUT/'federated/round_metrics.csv',index=False)
pd.DataFrame(support_rows).to_csv(OUT/'federated/round_client_gradient_class_support.csv',index=False)
(OUT/'federated/round_validation_detailed.json').write_text(json.dumps(round_rows,indent=2,ensure_ascii=False),encoding='utf-8')
(OUT/'validation_selected_conditions.json').write_text(json.dumps(selected,indent=2,ensure_ascii=False),encoding='utf-8')
(OUT/'test_metrics_selected.json').write_text(json.dumps(test_rows,indent=2,ensure_ascii=False),encoding='utf-8')

old=json.load(open(E2/'E2/federated/test_metrics.json',encoding='utf-8-sig'))
comparison=[]
comparison.append({'model':'Previous E2 Fed Nyström rank8 subsample8 round2','split':'test','accuracy':old['accuracy'],'balanced_accuracy':old['balanced_accuracy'],'macro_f1':old['macro_f1'],'validation_macro_f1':0.06730690305560082,'selection':'previous fixed reference'})
for m in central_val:
 t=next(x for x in test_rows if x['model']==m['model'])
 comparison.append({'model':m['model'],'split':'test','accuracy':t['accuracy'],'balanced_accuracy':t['balanced_accuracy'],'macro_f1':t['macro_f1'],'validation_macro_f1':m['macro_f1'],'selection':'fixed central control'})
for s in selected:
 t=next(x for x in test_rows if x['model']==f"Fed-Nystrom-rank{s['rank']}-sub{SUBSAMPLE}-round{s['selected_round']}")
 comparison.append({'model':t['model'],'split':'test','accuracy':t['accuracy'],'balanced_accuracy':t['balanced_accuracy'],'macro_f1':t['macro_f1'],'validation_macro_f1':s['validation_macro_f1'],'selection':'validation-selected; test descriptive'})
pd.DataFrame(comparison).to_csv(OUT/'comparison.csv',index=False)
manifest={'experiment':'E2 class-covering subsample validation pilot','source_config':'configs/academic_rare_class.yaml','seed':SEED,'sizes':{'train':600,'validation':1000,'test':5000},'split_hashes_raw_features_and_labels':hashes,'same_splits_as_e1_e2':True,'train_only_PCA':True,'landmark_source':'synthetic','landmark_seed':SEED,'rank_transform_hashes':feature_ids,'rank8_transform_matches_previous_E2':True,'kernel_subsample':SUBSAMPLE,'round_checkpoints':[2,5],'selection':'validation Macro-F1, tie-break Balanced Accuracy then fewer rounds','test_evaluation':'only after validation selection is frozen','optimizer':{'loss':'class-balanced squared hinge','aggregation':cfg.federated.aggregation,'learning_rate':0.1,'regularization':1/cfg.svm.C,'class_weighting':'inverse frequency over locally present classes, normalized mean one'},'E3_E9_started':False}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
print('OUTPUT',OUT); print(pd.DataFrame(comparison).to_string(index=False)); print(pd.DataFrame(selected).to_string(index=False))
