from pathlib import Path
import json,hashlib,yaml
import numpy as np,pandas as pd
from src.config import load_config
from src.data_pipeline import build_quantum_dataset,iid_partition_indices
from src.federation import _partition_evaluation_data
from src.baselines import run_classical_federated_baseline
root=Path('results/academic_e2_rare_class_seed42_20261019'); cfg=load_config('configs/academic_rare_class.yaml'); cfg.seeds=[42]; cfg.data.random_seed=42; seed=42
D=build_quantum_dataset(cfg.data,seed=seed,results_dir=str(root/'data/fedavg_rebuild'),preprocessor_save_path=str(root/'data/fedavg_rebuild/preprocessor.pkl'))
def hash_xy(X,y): return hashlib.sha256(np.ascontiguousarray(np.column_stack([X,y])).view(np.uint8)).hexdigest()
rebuild={k:hash_xy(D[f'X_{k}'],D[f'y_{k}']) for k in ['train','val','test']}
expected=json.load(open(root/'e2_preflight_manifest.json',encoding='utf8'))['split_raw_feature_label_sha256']
if rebuild!={'train':expected['train'],'val':expected['val'],'test':expected['test']}: raise RuntimeError('Rebuilt baseline split differs from E2 run')
idx=iid_partition_indices(D['y_train'],cfg.federated.n_clients,seed=seed)
raw=[(D['X_train'][i],D['y_train'][i]) for i in idx]; pca=[(D['X_train_enc'][i],D['y_train'][i]) for i in idx]
valraw=_partition_evaluation_data(D['X_val'],D['y_val'],cfg.federated.n_clients,seed+71); valpca=_partition_evaluation_data(D['X_val_enc'],D['y_val'],cfg.federated.n_clients,seed+71)
testraw=_partition_evaluation_data(D['X_test'],D['y_test'],cfg.federated.n_clients,seed+97); testpca=_partition_evaluation_data(D['X_test_enc'],D['y_test'],cfg.federated.n_clients,seed+97)
for tag,clients,X,y,v,t in [('raw',raw,D['X_train'],D['y_train'],valraw,testraw),('pca4',pca,D['X_train_enc'],D['y_train'],valpca,testpca)]:
 metric=run_classical_federated_baseline(clients,X,y,D['X_test'] if tag=='raw' else D['X_test_enc'],D['y_test'],D['class_names'],task='multiclass',seed=seed,n_rounds=cfg.federated.n_rounds,client_validation_datasets=v,client_test_datasets=t,round_metrics_path=str(root/f'E2/classical_fedavg{("_pca4" if tag=="pca4" else "")}_round_metrics.csv'))
 metric.model_name='Classical-FedAvg-LogisticRegression' if tag=='raw' else 'Classical-FedAvg-LogisticRegression-PCA4'
 pd.DataFrame([metric.to_flat_dict()]).to_csv(root/f'E2/classical_fedavg{("_pca4" if tag=="pca4" else "")}_metrics.csv',index=False)
 print(tag,metric.accuracy,metric.balanced_accuracy,metric.macro_f1,metric.total_comm_bytes,metric.evaluation_report_upload_bytes)
