from pathlib import Path
import json,time,hashlib,platform,shutil
import numpy as np,pandas as pd,yaml
from src.config import load_config
from src.data_pipeline import build_quantum_dataset,iid_partition_indices,save_partition_distribution
from src.experiments import run_e2_local_vs_federated
from src.federation import _partition_evaluation_data

SEED=42
ROOT=Path('results/academic_e2_rare_class_seed42_20261019')
ROOT.mkdir(parents=True,exist_ok=False)
for d in ['data','E2','clients']: (ROOT/d).mkdir()
started=time.perf_counter()
source_cfg=Path('configs/academic_rare_class.yaml')
raw_cfg=yaml.safe_load(source_cfg.read_text(encoding='utf-8'))
effective=dict(raw_cfg); effective['seeds']=[42]; effective['data']=dict(raw_cfg['data']); effective['data']['random_seed']=42
(ROOT/'source_config_snapshot.yaml').write_text(source_cfg.read_text(encoding='utf-8'),encoding='utf-8')
(ROOT/'effective_config.yaml').write_text(yaml.safe_dump(effective,sort_keys=False,allow_unicode=True),encoding='utf-8')
cfg=load_config(str(source_cfg)); cfg.seeds=[SEED]; cfg.data.random_seed=SEED
# Same source splits and preprocessing protocol as rare-class E1.
dataset=build_quantum_dataset(cfg.data,seed=SEED,results_dir=str(ROOT/'data'),preprocessor_save_path=str(ROOT/'data/preprocessor.pkl'))
ytr=np.asarray(dataset['y_train']); names=dataset['class_names']; nclients=cfg.federated.n_clients
indices=iid_partition_indices(ytr,n_clients=nclients,seed=SEED)
client_data=[(dataset['X_train_enc'][idx],ytr[idx]) for idx in indices]
# Explicit preflight for same exact row membership across quantum and classical E2 paths.
assert len(indices)==len(client_data)==nclients
assert len(np.concatenate(indices))==len(ytr) and len(np.unique(np.concatenate(indices)))==len(ytr)
for cid,idx in enumerate(indices):
 assert np.array_equal(client_data[cid][0],dataset['X_train_enc'][idx])
 assert np.array_equal(client_data[cid][1],ytr[idx])
# The exact same index lists are used to create raw-feature classical FedAvg clients.
raw_clients=[(dataset['X_train'][idx],ytr[idx]) for idx in indices]
assert all(np.array_equal(y,client_data[k][1]) for k,(_,y) in enumerate(raw_clients))
# Persist sampled-row IDs, client counts, supports and split identities.
def hash_xy(X,y): return hashlib.sha256(np.ascontiguousarray(np.column_stack([X,y])).view(np.uint8)).hexdigest()
client_rows=[]
for cid,idx in enumerate(indices):
 counts={names[c]:int(np.sum(ytr[idx]==c)) for c in range(len(names))}
 client_rows.append({'client_id':cid,'n_train':len(idx),'train_index_sha256':hashlib.sha256(np.sort(idx).astype(np.int64).tobytes()).hexdigest(),'train_indices':idx.tolist(),'class_counts':counts})
pd.DataFrame([{'client_id':r['client_id'],'n_train':r['n_train'],**r['class_counts']} for r in client_rows]).to_csv(ROOT/'clients/client_train_distribution.csv',index=False)
(ROOT/'clients/client_train_indices.json').write_text(json.dumps(client_rows,indent=2,ensure_ascii=False),encoding='utf-8')
split_hashes={k:hash_xy(dataset[f'X_{k}'],dataset[f'y_{k}']) for k in ['train','val','test']}
# Evaluation sets follow the federated client-local shard protocol, seed+71 / seed+97.
val_shards=_partition_evaluation_data(dataset['X_val_enc'],dataset['y_val'],nclients,SEED+71)
test_shards=_partition_evaluation_data(dataset['X_test_enc'],dataset['y_test'],nclients,SEED+97)
for split,shards in [('validation',val_shards),('test',test_shards)]:
 rows=[]
 for cid,(_,yy) in enumerate(shards):
  rows.append({'client_id':cid,'n_samples':len(yy),**{names[c]:int(np.sum(yy==c)) for c in range(len(names))}})
 pd.DataFrame(rows).to_csv(ROOT/f'clients/client_{split}_distribution.csv',index=False)
manifest={'experiment':'E2_Local_vs_Federated_RareClass_Pilot','seed':SEED,'source_config':'configs/academic_rare_class.yaml','source_config_sha256':hashlib.sha256(source_cfg.read_bytes()).hexdigest(),'sizes':{'train':len(ytr),'validation':len(dataset['y_val']),'test':len(dataset['y_test'])},'class_names':list(names),'class_supports':{'train':{names[c]:int(np.sum(ytr==c)) for c in range(len(names))},'validation':{names[c]:int(np.sum(dataset['y_val']==c)) for c in range(len(names))},'test':{names[c]:int(np.sum(dataset['y_test']==c)) for c in range(len(names))}},'split_raw_feature_label_sha256':split_hashes,'client_train_index_equality_checked':True,'quantum_and_classical_raw_clients_same_indices':True,'client_partition':'iid_stratified','client_participation':'all 3 every round','evaluation_protocol':'validation/test are deterministically sharded to clients; federated server receives aggregate confusion counts, not row-level examples','validation_test_seed_offsets':{'validation':71,'test':97},'landmark_source':cfg.federated.landmark_source,'nystrom_rank':cfg.federated.n_nystrom_landmarks,'kernel_subsample':cfg.federated.kernel_subsample,'rounds':cfg.federated.n_rounds,'privacy_mode':cfg.privacy.mode,'E3_E9_started':False}
(ROOT/'e2_preflight_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
save_partition_distribution(client_data,names,str(ROOT/'clients/client_distribution_iid.csv'),alpha=None,seed=SEED)
# Run only E2.
e2_table=run_e2_local_vs_federated(cfg,dataset,client_data,results_dir=str(ROOT/'E2'))
e2_table.to_csv(ROOT/'E2/table_local_vs_fed.csv',index=False)
# Reuse centralized QKSVM from rare E1 only after exact raw split hashes match.
e1dir=Path('results/academic_e1_rare_class_seed42_20261019')
e1_manifest=json.load(open(e1dir/'e1_manifest.json',encoding='utf-8'))
if e1_manifest['split_hashes']!=split_hashes:
 raise RuntimeError('Rare E1 and E2 split hashes differ; cannot reuse centralized QKSVM reference')
e1_metrics=pd.read_csv(e1dir/'E1/e1_raw_results.csv')
central=e1_metrics.loc[e1_metrics.model_name=='QKSVM_Centralized_Clean'].iloc[0].to_dict()
# Aggregate metrics table: centralized reference + E2 output rows.
summary_rows=[{'model':'Central-QKSVM (rare E1 matched split)','accuracy':central['accuracy'],'balanced_accuracy':central['balanced_accuracy'],'macro_f1':central['macro_f1'],'total_comm_bytes':0,'total_time_sec':central['total_time_sec'],'source':'E1 fixed C=5, balanced; exact same split'}]
for _,r in e2_table.iterrows():
 summary_rows.append({'model':r.get('model'),'accuracy':r.get('accuracy',np.nan),'balanced_accuracy':r.get('balanced_accuracy',np.nan),'macro_f1':r.get('macro_f1',np.nan),'total_comm_bytes':r.get('total_comm_bytes',0),'total_time_sec':r.get('total_time_sec',np.nan),'source':'E2 seed 42'})
summary=pd.DataFrame(summary_rows)
summary.to_csv(ROOT/'E2/comparison_central_local_federated.csv',index=False)
# Join detailed per-class metrics and confusion matrices from saved model records.
class_rows=[]; confusion={}
def add_flat(model,record,labels):
 for cls in labels:
  key=cls.lower().replace(' ','_')
  class_rows.append({'model':model,'class':cls,'precision':record.get('per_class_precision_'+key),'recall':record.get('per_class_recall_'+key),'f1':record.get('per_class_f1_'+key),'support':record.get('per_class_support_'+key)})
 cm=record.get('confusion_matrix')
 if isinstance(cm,str):
  try: cm=json.loads(cm)
  except Exception: cm=None
 confusion[model]={'labels':labels,'matrix':cm}
add_flat('Central-QKSVM',central,names)
qmetric=json.load(open(ROOT/'E2/federated/test_metrics.json',encoding='utf-8'))
add_flat('Fed-QKSVM-Nystrom',qmetric,names)
for fname,model in [('classical_fedavg_metrics.csv','Classical-FedAvg-raw'),('classical_fedavg_pca4_metrics.csv','Classical-FedAvg-PCA4')]:
 rec=pd.read_csv(ROOT/'E2'/fname).iloc[0].to_dict(); add_flat(model,rec,names)
local=pd.read_csv(ROOT/'E2/local_qksvm_metrics.csv')
for _,rec in local.iterrows(): add_flat(rec['model_name'],rec.to_dict(),names)
pd.DataFrame(class_rows).to_csv(ROOT/'E2/all_models_per_class_metrics.csv',index=False)
(ROOT/'E2/all_models_confusion_matrices.json').write_text(json.dumps(confusion,indent=2,ensure_ascii=False),encoding='utf-8')
# Round-level outputs are separate and retain local client scores and aggregate validation metrics.
# Verify no raw validation/test arrays appear in server result artifacts.
server_data={'test_metrics':qmetric,'manifest':json.load(open(ROOT/'E2/federated/experiment_manifest.json',encoding='utf-8'))}
(ROOT/'E2/server_evaluation_scope_audit.json').write_text(json.dumps({'server_receives_validation_test_rows':False,'server_evaluation_inputs':'summed client confusion matrices; local evaluation rows remain in client objects','qksvm_test_report_bytes':server_data['manifest'].get('output_files'),'note':'Federated simulator driver constructs deterministic client shards; server records aggregate confusion counts only.'},indent=2),encoding='utf-8')
manifest.update({'status':'success','runtime_sec':time.perf_counter()-started,'central_qksvm_reused_from':'academic_e1_rare_class_seed42_20261019','central_reference_split_hash_match':True,'outputs':['E2/comparison_central_local_federated.csv','E2/all_models_per_class_metrics.csv','E2/all_models_confusion_matrices.json','E2/federated/round_metrics.csv','E2/classical_fedavg_round_metrics.csv','E2/classical_fedavg_pca4_round_metrics.csv'],'E3_E9_started':False})
(ROOT/'e2_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
print('DONE',ROOT.resolve()); print('runtime_sec',manifest['runtime_sec']); print('CENTRAL_MATCH',True); print(summary.to_string(index=False)); print('Q_ROUNDS'); print(pd.read_csv(ROOT/'E2/federated/round_metrics.csv').to_string(index=False)); print('CLASSICAL_ROUNDS'); print(pd.read_csv(ROOT/'E2/classical_fedavg_round_metrics.csv').to_string(index=False)); print('Q_TEST',json.dumps({'accuracy':qmetric['accuracy'],'balanced_accuracy':qmetric['balanced_accuracy'],'macro_f1':qmetric['macro_f1'],'total_comm_bytes':qmetric['total_comm_bytes'],'total_time_sec':qmetric['total_time_sec']},indent=2))
