"""Matched DP-off/on utility pilot; interpretation is not end-to-end DP."""
from __future__ import annotations
import argparse, hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.config import load_config
from src.data_pipeline import build_quantum_dataset, dirichlet_partition, stratified_sample_indices
from src.federation import run_federated_experiment

def _digest(*arrays):
    h=hashlib.sha256()
    for value in arrays:
        a=np.ascontiguousarray(value); h.update(a.dtype.str.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()

def _paths():
    for root in (ROOT.parent/'CICIOT23', ROOT.parent.parent/'CICIOT23'):
        p=(root/'train/train.csv',root/'validation/validation.csv',root/'test/test.csv')
        if all(x.is_file() for x in p): return p
    raise FileNotFoundError('CICIoT2023 split CSVs not found')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',default='configs/academic_rare_class.yaml')
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--results-dir',required=True)
    args=ap.parse_args(); out=Path(args.results_dir).resolve()
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Refusing to overwrite {out}')
    out.mkdir(parents=True,exist_ok=True); cfg=load_config(args.config)
    cfg.data.train_csv,cfg.data.val_csv,cfg.data.test_csv=map(str,_paths()); cfg.data.random_seed=args.seed
    data=build_quantum_dataset(cfg.data,seed=args.seed,results_dir=str(out/'dataset'),preprocessor_save_path=str(out/'preprocessor.pkl'))
    clients,part=dirichlet_partition(data['X_train_enc'],data['y_train'],3,1.0,args.seed,class_names=data['class_names'])
    vi=stratified_sample_indices(data['y_val'],90,args.seed+701,10); ti=stratified_sample_indices(data['y_test'],90,args.seed+702,10)
    Xv,yv=data['X_val_enc'][vi],data['y_val'][vi]; Xt,yt=data['X_test_enc'][ti],data['y_test'][ti]
    (out/'protocol.json').write_text(json.dumps({'seed':args.seed,'train_digest':_digest(data['X_train_enc'],data['y_train']),'client_indices':part['indices_by_client'],'validation_digest':_digest(Xv,yv),'test_digest':_digest(Xt,yt),'supports':{'validation':{n:int(np.sum(yv==i)) for i,n in enumerate(data['class_names'])},'test':{n:int(np.sum(yt==i)) for i,n in enumerate(data['class_names'])}},'note':'90-row stratified pilot splits; test metrics outside DP accountant; simulator only'},indent=2,ensure_ascii=False),encoding='utf-8')
    rows=[]
    common=dict(client_datasets=clients,X_train_enc=data['X_train_enc'],y_train=data['y_train'],X_val_enc=Xv,y_val=yv,X_test_enc=Xt,y_test=yt,class_names=data['class_names'],n_rounds=5,C=cfg.svm.C,aggregation='uniform',privacy_mode='locality',kernel_subsample=16,max_sv=16,landmark_source='synthetic',seed=args.seed,optimizer='sgd',local_epochs=3,learning_rate=0.2,regularization=0.2,multiclass_strategy='crammer_singer',angle_min=cfg.data.angle_range_min,angle_max=cfg.data.angle_range_max,select_best_validation_checkpoint=True,federated_config=cfg.federated)
    for name,dp in [('dp_off',False),('dp_on_secure_rng',True)]:
        started=time.perf_counter(); params=dict(common)
        params.update(results_dir=str(out/name),privacy_mode='dp' if dp else 'locality')
        if dp: params.update(dp_epsilon=1.0,dp_delta=1e-5,dp_clip_norm=1.0,dp_randomness_mode='secure',checkpoint_every=0)
        result=run_federated_experiment(**params); manifest=json.loads((out/name/'experiment_manifest.json').read_text(encoding='utf-8'))
        config = manifest.get('config', {})
        rows.append({'seed':args.seed,'condition':name,'accuracy':result['test_metrics']['accuracy'],'balanced_accuracy':result['test_metrics']['balanced_accuracy'],'macro_f1':result['final_global_macro_f1'],'best_validation_round':result['best_validation_round'],'best_validation_macro_f1':result['best_validation_macro_f1'],'runtime_sec':time.perf_counter()-started,'total_comm_bytes':result['total_comm_bytes'],'landmark_sha256':manifest['landmark_sha256'],'nystrom_transform_sha256':manifest.get('nystrom_transform_sha256'),'dataset_fingerprint_sha256':manifest['dataset_fingerprint_sha256'],'dp_epsilon':config.get('dp_epsilon'),'dp_delta':config.get('dp_delta'),'dp_clip_norm':config.get('dp_clip_norm'),'dp_randomness_mode':config.get('dp_randomness_mode'),'status':manifest['completion_status']})
    pd.DataFrame(rows).to_csv(out/'raw_results.csv',index=False)
    (out/'run_manifest.json').write_text(json.dumps({'experiment':'paired secure-update-DP utility diagnostic','seed':args.seed,'aggregation':'uniform in both conditions','dp':{'epsilon':1.0,'delta':1e-5,'clip_norm':1.0,'randomness':'OS-backed secure RNG; no RNG seed/artifact','scope':'client update transcript only; validation selection and test metrics are outside accountant','not_end_to_end':True},'evaluation_support_per_class_floor':10,'simulation_only':True,'rows':rows,'completion_status':'success'},indent=2,ensure_ascii=False),encoding='utf-8')

if __name__=='__main__': main()
