"""Controlled seed-42 E3 Dirichlet pilot; validation-only checkpoint selection."""
from __future__ import annotations

import copy, csv, hashlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from sklearn.svm import SVC
from src.config import load_config
from src.data_pipeline import dirichlet_partition
from src.federation import (FedQKSVMClient, FedQKSVMServer,
    _evaluation_report_wire_roundtrip, _sum_confusion_matrices)
from src.metrics import evaluate_confusion_matrix
from src.quantum_kernel import compute_kernel_matrix

OUT = ROOT / "results" / "e3_noniid_pilot_seed42_20261020"
CONFIG = ROOT / "configs" / "academic_rare_class.yaml"
SPLIT = ROOT / "results" / "academic_e1_rare_class_seed42_20261019" / "data" / "sampled_splits.npz"
FEATURES = ROOT / "results" / "fed_qksvm_diagnostics_rare_seed42_20261020_v3" / "features" / "rank16_train_features.npz"
ALPHAS = (0.1, 0.5, 1.0, 10.0)
METHODS = ("fed_sample", "fed_class_noise")
SEED = 42

def sha(a):
    a=np.ascontiguousarray(a); h=hashlib.sha256(); h.update(str(a.shape).encode()); h.update(a.dtype.str.encode()); h.update(a.tobytes()); return h.hexdigest()

def metrics(cm, names):
    m=evaluate_confusion_matrix(cm,class_names=names,task="multiclass",model_name="E3",experiment_name="pilot",seed=SEED,n_train=600,n_test=int(cm.sum()),print_report=False)
    pc={}
    for i,n in enumerate(names):
        s=int(cm[i].sum()); tp=int(cm[i,i]); p=int(cm[:,i].sum()); pr=tp/p if p else 0.; re=tp/s if s else 0.; f=2*pr*re/(pr+re) if pr+re else 0.
        pc[n]={"precision":pr,"recall":re,"f1":f,"support":s}
    return {"accuracy":float(m.accuracy),"balanced_accuracy":float(m.balanced_accuracy),"macro_f1":float(m.macro_f1),"confusion_matrix":cm.astype(int).tolist(),"per_class":pc}

def eval_ix(y, k, seed):
    rng=np.random.default_rng(seed); rows=[[] for _ in range(k)]
    for c in np.unique(y):
        ids=np.flatnonzero(y==c); rng.shuffle(ids)
        for j,p in enumerate(np.array_split(ids,k)): rows[j].extend(p.tolist())
    for r in rows: rng.shuffle(r)
    return [np.asarray(r,dtype=int) for r in rows]

def local_cm(phi,y,indices,W,bias,names):
    reports=[]
    for k,ix in enumerate(indices):
        pred=np.argmax(phi[ix]@W+bias[None,:],axis=1); cm=np.zeros((len(names),len(names)),dtype=np.int64); np.add.at(cm,(y[ix],pred),1)
        reports.append(_evaluation_report_wire_roundtrip({"client_id":k,"confusion_matrix":cm,"n_examples":len(ix)}))
    return reports

def jsd(p,q):
    m=(p+q)/2
    def kl(a,b):
        mask=a>0
        return float(np.sum(a[mask]*np.log(a[mask]/b[mask])))
    return (kl(p,m)+kl(q,m))/2

def main():
    if OUT.exists(): raise FileExistsError(f"Refusing to overwrite: {OUT}")
    cfg=load_config(str(CONFIG)); raw=__import__("yaml").safe_load(CONFIG.read_text(encoding="utf-8"))
    assert (raw["data"]["n_train_quantum"],raw["data"]["n_val_quantum"],raw["data"]["n_test_quantum"])==(600,1000,5000)
    assert raw["federated"]["n_clients"]==3 and raw["federated"]["kernel_subsample"]==64
    d=np.load(SPLIT,allow_pickle=True); Xtr,Xv,Xte=d["Ztr"],d["Zv"],d["Zte"]; ytr,yv,yte=d["ytr"],d["yv"],d["yte"]; names=d["names"].tolist()
    assert (len(ytr),len(yv),len(yte),len(names))==(600,1000,5000,9)
    f=np.load(FEATURES); Phi_tr=f["Phi_train"]; landmarks=f["anchors"]; transform=f["transform"]
    # Match the archived E2 map; validation/test are projected only after it is fixed.
    Kv,_=compute_kernel_matrix(Xv,landmarks,show_progress=False,desc="E3 validation map"); Phi_v=Kv@transform
    val_ix=eval_ix(yv,3,SEED+71); test_ix=eval_ix(yte,3,SEED+97)
    OUT.mkdir(parents=True); rows=[]; partition_manifest={}; all_rounds=[]
    np.savez_compressed(OUT/"fixed_split_and_map.npz",Xtr=d["Xtr"],Ztr=Xtr,ytr=ytr,Xv=d["Xv"],Zv=Xv,yv=yv,Xte=d["Xte"],Zte=Xte,yte=yte,names=d["names"],landmarks=landmarks,transform=transform,Phi_train=Phi_tr)
    central=SVC(kernel="precomputed",C=5.,class_weight="balanced",random_state=SEED).fit(Phi_tr@Phi_tr.T,ytr)
    t0=time.perf_counter(); central_val_pred=central.predict(Phi_v@Phi_tr.T); central_val_cm=np.zeros((9,9),dtype=np.int64); np.add.at(central_val_cm,(yv,central_val_pred),1); central_val=metrics(central_val_cm,names); central_fit=time.perf_counter()-t0
    partitioner=dirichlet_partition
    for alpha in ALPHAS:
        # A sentinel partition gives exact row identities; actual data is independently
        # partitioned with the same RNG/labels and checked against those identities.
        sent=np.arange(len(ytr),dtype=np.int64)[:,None]
        sid_data,info=partitioner(sent,ytr,3,alpha,seed=SEED,class_names=names)
        ids=[x[:,0].astype(int) for x,_ in sid_data]
        chunks,actual_info=partitioner(Xtr,ytr,3,alpha,seed=SEED,class_names=names)
        if info["forced_rebalance"]!=actual_info["forced_rebalance"]: raise AssertionError("rebalance mismatch")
        for k,((xx,yy),ix) in enumerate(zip(chunks,ids)):
            if not np.array_equal(xx,Xtr[ix]) or not np.array_equal(yy,ytr[ix]): raise AssertionError("indexed Dirichlet rows mismatch")
        cat=np.concatenate(ids)
        if len(cat)!=600 or len(np.unique(cat))!=600 or not np.array_equal(np.sort(cat),np.arange(600)): raise AssertionError("partition must cover exact train rows once")
        clients_meta=[]; distributions=[]; global_p=np.bincount(ytr,minlength=9)/len(ytr)
        for k,ix in enumerate(ids):
            counts=np.bincount(ytr[ix],minlength=9); p=counts/max(1,len(ix)); distributions.append(p)
            src=actual_info["clients"][k]
            clients_meta.append({"client_id":k,"n_samples":len(ix),"class_counts":src["class_counts"],"class_diversity":int((counts>0).sum()),"missing_classes":[names[j] for j in np.flatnonzero(counts==0)],"normalized_entropy":float(src["normalized_entropy"]),"js_divergence_to_global":jsd(p,global_p),"small_client_below_subsample64":len(ix)<64})
        heterogeneity={"mean_normalized_entropy_weighted":float(np.average([x["normalized_entropy"] for x in clients_meta],weights=[x["n_samples"] for x in clients_meta])),"mean_client_jsd_weighted":float(np.average([x["js_divergence_to_global"] for x in clients_meta],weights=[x["n_samples"] for x in clients_meta])),"missing_client_class_pairs":int(sum(len(x["missing_classes"]) for x in clients_meta)),"client_size_cv":float(np.std([x["n_samples"] for x in clients_meta])/np.mean([x["n_samples"] for x in clients_meta])),"forced_empty_client_rebalance":actual_info["forced_rebalance"]}
        partition_manifest[str(alpha)]={"alpha":alpha,"seed":SEED,"train_indices_by_client":[x.tolist() for x in ids],"client_stats":clients_meta,"heterogeneity":heterogeneity,"partition_info":actual_info,"train_row_hash":sha(np.column_stack([d["Xtr"],ytr]))}
        client_objs=[]
        for k,ix in enumerate(ids):
            c=FedQKSVMClient(client_id=k,X_local_enc=Xtr[ix],y_local=ytr[ix],n_qubits=4,C=5.,kernel_subsample=64,privacy_mode="locality",class_names=names,seed=SEED+k,optimizer="sgd",local_epochs=3,learning_rate=.20,regularization=.2,multiclass_strategy="crammer_singer",X_validation_local=Xv[val_ix[k]],y_validation_local=yv[val_ix[k]],X_test_local=Xte[test_ix[k]],y_test_local=yte[test_ix[k]])
            c._cached_phi_local=Phi_tr[ix[c._idx_sub]].copy(); c._cached_feature_map_key=sha(np.concatenate([landmarks.ravel(),transform.ravel()]))
            expected=set(np.unique(ytr[ix]).tolist()); represented=set(np.unique(c.y_sub).tolist())
            if represented!=expected: raise AssertionError(f"client {k}: gradient subsample fails present-class coverage")
            client_objs.append(c)
        method_summaries={}; method_states={}
        for method in METHODS:
            server=FedQKSVMServer(n_clients=3,n_qubits=4,C=5.,aggregation=method,class_weight_exp=.5,noise_weight_exp=.5,max_sv=16,seed=SEED)
            initial=FedQKSVMServer(n_clients=3,n_qubits=4,C=5.,aggregation="fed_sample",class_weight_exp=.5,noise_weight_exp=.5,max_sv=16,seed=SEED).initialize(None,None,n_classes=9,landmark_source="synthetic",angle_min=0.,angle_max=float(np.pi))
            if not np.array_equal(initial.support_vectors,landmarks): raise AssertionError("archived rank16 landmarks differ from current seeded E2 map")
            initial.nystrom_transform=transform.copy(); server.global_state=copy.deepcopy(initial)
            candidates=[]; rounds=[]; mstart=time.perf_counter()
            for r in range(1,6):
                contributions=[c.local_round(server.global_state,r) for c in client_objs]; state,rm=server.aggregate(contributions,r)
                reports=local_cm(Phi_v,yv,val_ix,state.global_coefficients,state.global_bias,names); cm=_sum_confusion_matrices(reports,9); vm=metrics(cm,names)
                server.record_local_evaluation(rm,"validation",cm,sum(x["report_upload_bytes"] for x in reports)); scores=[c.evaluate_broadcast_model(state) for c in client_objs]; server.record_client_scores(rm,scores); server.global_state.round_metrics[-1]=rm
                candidates.append((vm["macro_f1"],r,copy.deepcopy(state)))
                entry={"alpha":alpha,"aggregation":method,"round":r,"validation":vm,"model_delta_norm":rm["model_delta_norm"],"client_update_norms":rm["client_update_norms"],"client_gradient_norms":[list(c._last_epoch_gradient_norms) for c in client_objs],"gradient_subsample_class_support":[dict(c.gradient_subsample_class_counts) for c in client_objs],"aggregation_weights":rm["aggregation_weights"],"round_upload_bytes":rm["round_upload_bytes"],"round_download_bytes":rm["round_download_bytes"],"round_time_sec":rm["round_time_sec"]}
                rounds.append(entry); all_rounds.append(entry)
            _,sr,selected=max(candidates,key=lambda x:(x[0],-x[1])); method_states[method]=(server,selected); method_summaries[method]={"selected_round":sr,"validation":next(x["validation"] for x in rounds if x["round"]==sr),"training_wall_sec":time.perf_counter()-mstart,"communication_before_test":{"upload_bytes":server.cumulative_upload_bytes,"download_bytes":server.cumulative_download_bytes,"total_bytes":server.cumulative_upload_bytes+server.cumulative_download_bytes}}
        # Test opened once per alpha after both validation-only checkpoints are fixed.
        Kte,_=compute_kernel_matrix(Xte,landmarks,show_progress=False,desc=f"E3 alpha{alpha} test map"); Phi_te=Kte@transform
        for method,(server,state) in method_states.items():
            reps=local_cm(Phi_te,yte,test_ix,state.global_coefficients,state.global_bias,names); cm=_sum_confusion_matrices(reps,9); tm=metrics(cm,names); method_summaries[method]["test"]=tm; method_summaries[method]["selected_round"]=int(state.round_num)
            method_summaries[method]["communication"]=method_summaries[method]["communication_before_test"] | {"test_report_upload_bytes":sum(x["report_upload_bytes"] for x in reps)}
            rows.append({"alpha":alpha,"model":method,"accuracy":tm["accuracy"],"balanced_accuracy":tm["balanced_accuracy"],"macro_f1":tm["macro_f1"],"selected_round":int(state.round_num),"communication_bytes":method_summaries[method]["communication"]["total_bytes"],"training_wall_sec":method_summaries[method]["training_wall_sec"]})
        rows.append({"alpha":alpha,"model":"Central-Nystrom-SVC-rank16","accuracy":None,"balanced_accuracy":None,"macro_f1":None,"selected_round":None,"communication_bytes":0,"training_wall_sec":central_fit})
        # Central test metrics are constant and deliberately evaluated after selection.
        central_pred=central.predict(Phi_te@Phi_tr.T); ccm=np.zeros((9,9),dtype=np.int64); np.add.at(ccm,(yte,central_pred),1); central_test=metrics(ccm,names)
        rows[-1].update({"accuracy":central_test["accuracy"],"balanced_accuracy":central_test["balanced_accuracy"],"macro_f1":central_test["macro_f1"]})
        (OUT/f"alpha_{alpha:g}_metrics.json").write_text(json.dumps({"alpha":alpha,"seed":SEED,"methods":method_summaries,"central_nystrom_rank16":{"validation":central_val,"test":central_test,"fit_sec":central_fit},"client_stats":clients_meta,"heterogeneity":heterogeneity,"same_client_rows_and_nystrom_map_for_both_methods":True,"test_used_only_after_validation_checkpoint_selection":True},indent=2),encoding="utf-8")
        with (OUT/f"alpha_{alpha:g}_client_rows.json").open("w",encoding="utf-8") as f: json.dump(partition_manifest[str(alpha)],f,indent=2)
    with (OUT/"test_comparison.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (OUT/"round_validation_and_diagnostics.json").write_text(json.dumps(all_rounds,indent=2),encoding="utf-8")
    (OUT/"partition_manifest.json").write_text(json.dumps(partition_manifest,indent=2),encoding="utf-8")
    (OUT/"run_manifest.json").write_text(json.dumps({"experiment":"E3 Dirichlet non-IID pilot","seed":SEED,"config":str(CONFIG.relative_to(ROOT)),"split_source":str(SPLIT.relative_to(ROOT)),"split_sizes":{"train":600,"validation":1000,"test":5000},"alphas":ALPHAS,"n_clients":3,"rank":16,"kernel_subsample":64,"learning_rate":.20,"local_epochs":3,"rounds":5,"optimizer":"sgd","regularization":.2,"aggregation_methods":METHODS,"landmarks_sha256":sha(landmarks),"transform_sha256":sha(transform),"train_rows_sha256":sha(np.column_stack([d["Xtr"],ytr])),"test_policy":"test evaluated after validation Macro-F1 checkpoint selection; no tuning on test","wall_sec":time.perf_counter()-t0},indent=2),encoding="utf-8")
    print(f"E3 pilot complete: {OUT}")

if __name__=="__main__": main()
