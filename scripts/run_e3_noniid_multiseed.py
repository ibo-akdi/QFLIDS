"""Three-seed E3 Dirichlet validation; test is evaluated after all checkpoints freeze."""
from __future__ import annotations
import copy, csv, hashlib, json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np, yaml
from sklearn.svm import SVC
from src.config import load_config
from src.data_pipeline import dirichlet_partition
from src.federation import FedQKSVMClient,FedQKSVMServer,_evaluation_report_wire_roundtrip,_sum_confusion_matrices
from src.metrics import evaluate_confusion_matrix
from src.quantum_kernel import compute_kernel_matrix

OUT=ROOT/"results"/"e3_noniid_multiseed_seed42_123_2026_20261020"
CONFIG=ROOT/"configs"/"academic_rare_class.yaml"
E2=ROOT/"results"/"e2_multiseed_aggregation_seed42_123_2026_20261020"
SEEDS=(42,123,2026); ALPHAS=(0.1,0.5,1.0,10.0); METHODS=("fed_sample","fed_class_noise")
EXPECTED_MAPS={
 "42":("380ee1347bbe16ff1beb84701a241cbe18a43724ab7f2a074f0d5ae3155b103e","266ef3be4652b85f6e0860ec3ead1434bf1f453cd1d8830b793f6608c5f18bcc"),
 "123":("f49ef2239d05e5b4d5e74e8754a66793e9b171dae358c30200c8c97373213b1e","7ed84a3bfdab04fc2bdfd7e885a0c401ba4c7277ef3f5b0e2e4cd4133fe5c0a5"),
 "2026":("8e79835c2df6b014a94ce8a652db112ee66d581e0426e0984ab581ede081756f","e6b77488e5c02977f5df7b906e67a565aeacddfd313ef5bf308e8a11e618ec54")}

def sha(a):
 a=np.ascontiguousarray(a); h=hashlib.sha256(); h.update(str(a.shape).encode("ascii")); h.update(a.dtype.str.encode("ascii")); h.update(a.tobytes()); return h.hexdigest()
def split_hash(X,y): return hashlib.sha256(np.ascontiguousarray(np.column_stack([X,y])).view(np.uint8)).hexdigest()
def metric(cm,names,seed):
 m=evaluate_confusion_matrix(cm,class_names=names,task="multiclass",model_name="E3",experiment_name="multiseed",seed=seed,n_train=600,n_test=int(cm.sum()),print_report=False); pc={}
 for i,n in enumerate(names):
  s=int(cm[i].sum()); tp=int(cm[i,i]); p=int(cm[:,i].sum()); pr=tp/p if p else 0.; re=tp/s if s else 0.; f=2*pr*re/(pr+re) if pr+re else 0.; pc[n]={"precision":pr,"recall":re,"f1":f,"support":s}
 return {"accuracy":float(m.accuracy),"balanced_accuracy":float(m.balanced_accuracy),"macro_f1":float(m.macro_f1),"confusion_matrix":cm.astype(int).tolist(),"per_class":pc}
def eval_ix(y,k,seed):
 rng=np.random.default_rng(seed); rows=[[] for _ in range(k)]
 for c in np.unique(y):
  ids=np.flatnonzero(y==c); rng.shuffle(ids)
  for j,p in enumerate(np.array_split(ids,k)): rows[j].extend(p.tolist())
 for r in rows:rng.shuffle(r)
 return [np.asarray(r,dtype=int) for r in rows]
def reports(phi,y,indices,W,bias,names):
 out=[]
 for k,ix in enumerate(indices):
  pred=np.argmax(phi[ix]@W+bias[None,:],axis=1); cm=np.zeros((len(names),len(names)),dtype=np.int64); np.add.at(cm,(y[ix],pred),1)
  out.append(_evaluation_report_wire_roundtrip({"client_id":k,"confusion_matrix":cm,"n_examples":len(ix)}))
 return out
def jsd(p,q):
 m=(p+q)/2
 def kl(a,b):
  mask=a>0; return float(np.sum(a[mask]*np.log(a[mask]/b[mask])))
 return (kl(p,m)+kl(q,m))/2
def write_csv(path,rows):
 with path.open("w",newline="",encoding="utf-8") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
 if OUT.exists():raise FileExistsError(f"Refusing to overwrite {OUT}")
 load_config(str(CONFIG)); cfg=yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
 assert (cfg["data"]["n_train_quantum"],cfg["data"]["n_val_quantum"],cfg["data"]["n_test_quantum"])==(600,1000,5000)
 assert cfg["federated"]["n_clients"]==3 and cfg["federated"]["kernel_subsample"]==64
 OUT.mkdir(parents=True); started=time.perf_counter(); all_rows=[]; all_rounds=[]; all_parts={}; seed_summaries={}
 for seed in SEEDS:
  sdir=OUT/f"seed_{seed}"; sdir.mkdir(); z=np.load(E2/f"seed_{seed}"/"sampled_splits.npz",allow_pickle=True)
  Xtr,Xv,Xte=z["Ztr"],z["Zv"],z["Zte"]; ytr,yv,yte=z["ytr"],z["yv"],z["yte"]; names=z["names"].tolist()
  if (len(ytr),len(yv),len(yte),len(names))!=(600,1000,5000,9):raise RuntimeError(f"seed {seed}: split sizes/classes invalid")
  split_hashes={"train":split_hash(z["Xtr"],ytr),"validation":split_hash(z["Xv"],yv),"test":split_hash(z["Xte"],yte)}
  old=json.loads((E2/f"seed_{seed}"/"metrics.json").read_text(encoding="utf-8"))
  if split_hashes!=old["split_hashes"]:raise RuntimeError(f"seed {seed}: split differs from archived E2 split")
  # Recreate the exact seed-specific rank-16 map from E2's deterministic initialization.
  init_server=FedQKSVMServer(n_clients=3,n_qubits=4,C=5.,aggregation="fed_sample",class_weight_exp=.5,noise_weight_exp=.5,max_sv=16,seed=seed)
  init=init_server.initialize(None,None,n_classes=9,landmark_source="synthetic",angle_min=0.,angle_max=float(np.pi)); landmarks=init.support_vectors.copy(); transform=init.nystrom_transform.copy()
  map_hashes=(sha(landmarks),sha(transform))
  if map_hashes!=EXPECTED_MAPS[str(seed)]:raise RuntimeError(f"seed {seed}: recreated Nyström map does not match E2")
  tmap=time.perf_counter(); Ktr,_=compute_kernel_matrix(Xtr,landmarks,show_progress=False,desc=f"E3 s{seed} train map"); Phi_tr=Ktr@transform
  Kv,_=compute_kernel_matrix(Xv,landmarks,show_progress=False,desc=f"E3 s{seed} val map"); Phi_v=Kv@transform; feature_build=time.perf_counter()-tmap
  val_ix=eval_ix(yv,3,seed+71); test_ix=eval_ix(yte,3,seed+97)
  np.savez_compressed(sdir/"fixed_split_and_map.npz",Xtr=z["Xtr"],Ztr=Xtr,ytr=ytr,Xv=z["Xv"],Zv=Xv,yv=yv,Xte=z["Xte"],Zte=Xte,yte=yte,names=z["names"],landmarks=landmarks,transform=transform,Phi_train=Phi_tr)
  central=SVC(kernel="precomputed",C=5.,class_weight="balanced",random_state=seed); cstart=time.perf_counter(); central.fit(Phi_tr@Phi_tr.T,ytr); central_val_pred=central.predict(Phi_v@Phi_tr.T); cvalcm=np.zeros((9,9),dtype=np.int64); np.add.at(cvalcm,(yv,central_val_pred),1); central_val=metric(cvalcm,names,seed); central_fit=time.perf_counter()-cstart
  seed_rows=[]; part_seed={}; seed_methods={}; frozen={}
  for alpha in ALPHAS:
   sent=np.arange(600,dtype=np.int64)[:,None]; sent_data,si=dirichlet_partition(sent,ytr,3,alpha,seed=seed,class_names=names); ids=[q[:,0].astype(int) for q,_ in sent_data]
   chunks,info=dirichlet_partition(Xtr,ytr,3,alpha,seed=seed,class_names=names)
   if si["forced_rebalance"]!=info["forced_rebalance"]:raise AssertionError("rebalance mismatch")
   for (xx,yy),ix in zip(chunks,ids):
    if not np.array_equal(xx,Xtr[ix]) or not np.array_equal(yy,ytr[ix]):raise AssertionError("client row identity mismatch")
   cat=np.concatenate(ids)
   if len(np.unique(cat))!=600 or not np.array_equal(np.sort(cat),np.arange(600)):raise AssertionError("Dirichlet split does not use each training row once")
   global_p=np.bincount(ytr,minlength=9)/len(ytr); cmeta=[]
   for k,ix in enumerate(ids):
    cc=np.bincount(ytr[ix],minlength=9); p=cc/len(ix); src=info["clients"][k]
    cmeta.append({"client_id":k,"n_samples":len(ix),"class_counts":src["class_counts"],"class_diversity":int((cc>0).sum()),"missing_classes":[names[j] for j in np.flatnonzero(cc==0)],"normalized_entropy":float(src["normalized_entropy"]),"js_divergence_to_global":jsd(p,global_p),"small_client_below_subsample64":len(ix)<64})
   hetero={"mean_normalized_entropy_weighted":float(np.average([q["normalized_entropy"] for q in cmeta],weights=[q["n_samples"] for q in cmeta])),"mean_client_jsd_weighted":float(np.average([jsd(np.bincount(ytr[ix],minlength=9)/len(ix),global_p) for ix in ids],weights=[len(ix) for ix in ids])),"missing_client_class_pairs":int(sum(len(q["missing_classes"]) for q in cmeta)),"client_size_cv":float(np.std([len(q) for q in ids])/np.mean([len(q) for q in ids])),"forced_empty_client_rebalance":info["forced_rebalance"],"empty_or_tiny_policy":"Existing explicit partition repair moves one row from largest client only to repair empty clients; every move logged. Non-empty clients below 64 use all rows for gradients and are explicitly flagged."}
   part={"alpha":alpha,"seed":seed,"train_indices_by_client":[q.tolist() for q in ids],"client_stats":cmeta,"heterogeneity":hetero,"partition_info":info,"train_row_hash":split_hash(z["Xtr"],ytr)}; part_seed[str(alpha)]=part
   clients=[]
   for k,ix in enumerate(ids):
    cl=FedQKSVMClient(client_id=k,X_local_enc=Xtr[ix],y_local=ytr[ix],n_qubits=4,C=5.,kernel_subsample=64,privacy_mode="locality",class_names=names,seed=seed+k,optimizer="sgd",local_epochs=3,learning_rate=.20,regularization=.2,multiclass_strategy="crammer_singer",X_validation_local=Xv[val_ix[k]],y_validation_local=yv[val_ix[k]],X_test_local=Xte[test_ix[k]],y_test_local=yte[test_ix[k]])
    cl._cached_phi_local=Phi_tr[ix[cl._idx_sub]].copy()
    # Exact digest algorithm used by local_round cache validation.
    h=hashlib.sha256()
    for a in (landmarks,transform):
     aa=np.ascontiguousarray(a); h.update(str(aa.shape).encode("ascii")); h.update(aa.dtype.str.encode("ascii")); h.update(aa.tobytes())
    cl._cached_feature_map_key=h.hexdigest()
    if set(np.unique(cl.y_sub).tolist())!=set(np.unique(ytr[ix]).tolist()):raise AssertionError("gradient subsample drops a present local class")
    clients.append(cl)
   results={};
   for method in METHODS:
    server=FedQKSVMServer(n_clients=3,n_qubits=4,C=5.,aggregation=method,class_weight_exp=.5,noise_weight_exp=.5,max_sv=16,seed=seed); server.global_state=copy.deepcopy(init); server.global_state.round_num=0; server.global_state.round_metrics=[]
    candidates=[]; method_rounds=[]; mt=time.perf_counter()
    for r in range(1,6):
     contrib=[cl.local_round(server.global_state,r) for cl in clients]; state,rm=server.aggregate(contrib,r)
     val_reports=reports(Phi_v,yv,val_ix,state.global_coefficients,state.global_bias,names); vcm=_sum_confusion_matrices(val_reports,9); vm=metric(vcm,names,seed)
     server.record_local_evaluation(rm,"validation",vcm,sum(q["report_upload_bytes"] for q in val_reports)); local_scores=[cl.evaluate_broadcast_model(state) for cl in clients]; server.record_client_scores(rm,local_scores); server.global_state.round_metrics[-1]=rm
     candidates.append((vm["macro_f1"],r,copy.deepcopy(state)))
     entry={"seed":seed,"alpha":alpha,"aggregation":method,"round":r,"validation":vm,"model_delta_norm":rm["model_delta_norm"],"client_update_norms":rm["client_update_norms"],"client_gradient_norms":[list(cl._last_epoch_gradient_norms) for cl in clients],"gradient_subsample_class_support":[dict(cl.gradient_subsample_class_counts) for cl in clients],"aggregation_weights":rm["aggregation_weights"],"round_upload_bytes":rm["round_upload_bytes"],"round_download_bytes":rm["round_download_bytes"],"round_time_sec":rm["round_time_sec"]}
     method_rounds.append(entry); all_rounds.append(entry)
    _,selected_round,selected=max(candidates,key=lambda q:(q[0],-q[1])); frozen[(alpha,method)]=(server,selected)
    summary={"selected_round":selected_round,"validation":next(q["validation"] for q in method_rounds if q["round"]==selected_round),"training_wall_sec":time.perf_counter()-mt,"communication_before_test":{"upload_bytes":server.cumulative_upload_bytes,"download_bytes":server.cumulative_download_bytes,"total_bytes":server.cumulative_upload_bytes+server.cumulative_download_bytes}}
    results[method]=summary
    seed_rows.append({"seed":seed,"alpha":alpha,"model":method,"accuracy":None,"balanced_accuracy":None,"macro_f1":None,"selected_round":selected_round,"communication_bytes":summary["communication_before_test"]["total_bytes"],"training_wall_sec":summary["training_wall_sec"]})
   seed_methods[str(alpha)]=results
  # All validation choices are now frozen. Project the test split once for this seed.
  Kte,_=compute_kernel_matrix(Xte,landmarks,show_progress=False,desc=f"E3 s{seed} test map"); Phi_te=Kte@transform; central_pred=central.predict(Phi_te@Phi_tr.T); ctestcm=np.zeros((9,9),dtype=np.int64); np.add.at(ctestcm,(yte,central_pred),1); central_test=metric(ctestcm,names,seed)
  for alpha in ALPHAS:
   for method in METHODS:
    server,state=frozen[(alpha,method)]; test_reports=reports(Phi_te,yte,test_ix,state.global_coefficients,state.global_bias,names); tcm=_sum_confusion_matrices(test_reports,9); tm=metric(tcm,names,seed); seed_methods[str(alpha)][method]["test"]=tm
    seed_methods[str(alpha)][method]["communication"]=seed_methods[str(alpha)][method]["communication_before_test"]|{"test_report_upload_bytes":sum(q["report_upload_bytes"] for q in test_reports)}
    row=next(q for q in seed_rows if q["alpha"]==alpha and q["model"]==method); row.update({"accuracy":tm["accuracy"],"balanced_accuracy":tm["balanced_accuracy"],"macro_f1":tm["macro_f1"]}); all_rows.append(row)
   all_rows.append({"seed":seed,"alpha":alpha,"model":"Central-Nystrom-SVC-rank16","accuracy":central_test["accuracy"],"balanced_accuracy":central_test["balanced_accuracy"],"macro_f1":central_test["macro_f1"],"selected_round":None,"communication_bytes":0,"training_wall_sec":central_fit})
   seed_methods[str(alpha)]["central_nystrom_rank16"]={"validation":central_val,"test":central_test,"fit_sec":central_fit}
   (sdir/f"alpha_{alpha:g}_metrics.json").write_text(json.dumps({"seed":seed,"alpha":alpha,"methods":seed_methods[str(alpha)],"client_stats":part_seed[str(alpha)]["client_stats"],"heterogeneity":part_seed[str(alpha)]["heterogeneity"],"same_client_rows_and_nystrom_map_for_both_methods":True,"test_used_only_after_validation_checkpoint_selection":True},indent=2),encoding="utf-8")
  (sdir/"partition_manifest.json").write_text(json.dumps(part_seed,indent=2),encoding="utf-8"); all_parts[str(seed)]=part_seed
  np.savez_compressed(sdir/"fixed_split_and_map.npz",Xtr=z["Xtr"],Ztr=Xtr,ytr=ytr,Xv=z["Xv"],Zv=Xv,yv=yv,Xte=z["Xte"],Zte=Xte,yte=yte,names=z["names"],landmarks=landmarks,transform=transform,Phi_train=Phi_tr)
  (sdir/"manifest.json").write_text(json.dumps({"seed":seed,"split_source":str((E2/f'seed_{seed}'/'sampled_splits.npz').relative_to(ROOT)),"split_hashes":split_hashes,"landmarks_sha256":map_hashes[0],"transform_sha256":map_hashes[1],"train_validation_test_sizes":[600,1000,5000],"feature_map_build_sec":feature_build,"central_fit_sec":central_fit,"central_validation":central_val,"central_test":central_test,"alpha_rows_identical_by_seed":True,"methods_same_client_rows":True,"test_used_only_after_all_validation_checkpoints_frozen":True},indent=2),encoding="utf-8")
  seed_summaries[str(seed)]={"central":central_test,"alphas":seed_methods}
  print(f"finished seed {seed}",flush=True)
 write_csv(OUT/"per_seed_test_comparison.csv",all_rows)
 # mean and sample SD across three independent seeds, separately by alpha/model.
 agg=[]
 for alpha in ALPHAS:
  for model in ("Central-Nystrom-SVC-rank16",*METHODS):
   rr=[q for q in all_rows if q["alpha"]==alpha and q["model"]==model]; row={"alpha":alpha,"model":model}
   for key in ("accuracy","balanced_accuracy","macro_f1","communication_bytes","training_wall_sec"):
    vals=np.asarray([q[key] for q in rr],dtype=float); row[f"{key}_mean"]=float(vals.mean()); row[f"{key}_sd"]=float(vals.std(ddof=1))
   agg.append(row)
 write_csv(OUT/"alpha_mean_sd.csv",agg)
 # Class-level scores retain per-seed supports and calculate seed-level means/SDs.
 class_rows=[]
 for alpha in ALPHAS:
  for model in METHODS:
   per_seed=[]
   for seed in SEEDS:
    rec=json.loads((OUT/f"seed_{seed}"/f"alpha_{alpha:g}_metrics.json").read_text(encoding="utf-8"))["methods"][model]["test"]["per_class"]
    for cname,sc in rec.items():class_rows.append({"alpha":alpha,"model":model,"seed":seed,"class":cname,**sc})
    per_seed.append(rec)
   for cname in per_seed[0]:
    for metric_name in ("precision","recall","f1"):
     vals=[q[cname][metric_name] for q in per_seed]; class_rows.append({"alpha":alpha,"model":model,"seed":"mean_sd","class":cname,"precision":"","recall":"","f1":"","support":per_seed[0][cname]["support"],f"{metric_name}_mean":float(np.mean(vals)),f"{metric_name}_sd":float(np.std(vals,ddof=1))})
 write_csv(OUT/"class_metrics_per_seed_and_mean_sd.csv",class_rows)
 paired=[]
 for alpha in ALPHAS:
  for seed in SEEDS:
   a=next(q for q in all_rows if q["seed"]==seed and q["alpha"]==alpha and q["model"]=="fed_sample"); b=next(q for q in all_rows if q["seed"]==seed and q["alpha"]==alpha and q["model"]=="fed_class_noise")
   paired.append({"alpha":alpha,"seed":seed,"accuracy_delta_quality_minus_avg":b["accuracy"]-a["accuracy"],"balanced_accuracy_delta_quality_minus_avg":b["balanced_accuracy"]-a["balanced_accuracy"],"macro_f1_delta_quality_minus_avg":b["macro_f1"]-a["macro_f1"]})
 write_csv(OUT/"paired_aggregation_differences.csv",paired)
 (OUT/"round_validation_and_diagnostics.json").write_text(json.dumps(all_rounds,indent=2),encoding="utf-8"); (OUT/"partition_manifest_all_seeds.json").write_text(json.dumps(all_parts,indent=2),encoding="utf-8")
 (OUT/"run_manifest.json").write_text(json.dumps({"experiment":"E3 Dirichlet non-IID multi-seed validation","config":str(CONFIG.relative_to(ROOT)),"seeds":SEEDS,"alphas":ALPHAS,"clients":3,"rank":16,"kernel_subsample":64,"learning_rate":.20,"local_epochs":3,"rounds":5,"optimizer":"sgd","regularization":.2,"split_source":"exact archived E2 seed splits; verified hashes","checkpoint":"validation Macro-F1; earliest round wins ties","test":"only projected/evaluated once each seed after all alpha/method checkpoints frozen","empty_small_client_policy":"existing explicit empty-client one-row rebalance recorded; non-empty clients <64 flagged and use all rows","wall_sec":time.perf_counter()-started},indent=2),encoding="utf-8")
 print(f"E3 multi-seed complete: {OUT}",flush=True)
if __name__=="__main__":main()
