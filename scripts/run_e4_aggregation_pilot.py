"""E4 aggregation pilot: paired client partitions, validation-only FedProx choice."""
from __future__ import annotations
import copy,csv,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,yaml
from sklearn.svm import SVC
from src.config import load_config
from src.data_pipeline import dirichlet_partition
from src.federation import FedQKSVMClient,FedQKSVMServer,_evaluation_report_wire_roundtrip,_sum_confusion_matrices
from src.metrics import evaluate_confusion_matrix
from src.quantum_kernel import compute_kernel_matrix

OUT=ROOT/"results"/"e4_aggregation_pilot_seed42_20261020"
CONFIG=ROOT/"configs"/"academic_rare_class.yaml"
SPLIT=ROOT/"results"/"e2_multiseed_aggregation_seed42_123_2026_20261020"/"seed_42"/"sampled_splits.npz"
FEATURE=ROOT/"results"/"e3_noniid_multiseed_seed42_123_2026_20261020"/"seed_42"/"fixed_split_and_map.npz"
SEED=42; ALPHAS=(.1,1.0); PROX_CANDIDATES=(.01,.1,1.0)
BASE_METHODS=("fed_sample","fed_class_noise","uniform","coordinate_median")

def digest(a):
 a=np.ascontiguousarray(a);h=hashlib.sha256();h.update(str(a.shape).encode("ascii"));h.update(a.dtype.str.encode("ascii"));h.update(a.tobytes());return h.hexdigest()
def metric(cm,names):
 m=evaluate_confusion_matrix(cm,class_names=names,task="multiclass",model_name="E4",experiment_name="pilot",seed=SEED,n_train=600,n_test=int(cm.sum()),print_report=False);pc={}
 for i,n in enumerate(names):
  sup=int(cm[i].sum());tp=int(cm[i,i]);pred=int(cm[:,i].sum());p=tp/pred if pred else 0.;r=tp/sup if sup else 0.;f=2*p*r/(p+r) if p+r else 0.;pc[n]={"precision":p,"recall":r,"f1":f,"support":sup}
 return {"accuracy":float(m.accuracy),"balanced_accuracy":float(m.balanced_accuracy),"macro_f1":float(m.macro_f1),"confusion_matrix":cm.astype(int).tolist(),"per_class":pc}
def eval_ix(y,k,seed):
 rng=np.random.default_rng(seed);rows=[[] for _ in range(k)]
 for c in np.unique(y):
  ix=np.flatnonzero(y==c);rng.shuffle(ix)
  for j,q in enumerate(np.array_split(ix,k)):rows[j].extend(q.tolist())
 for q in rows:rng.shuffle(q)
 return [np.asarray(q,dtype=int) for q in rows]
def make_reports(phi,y,ix,W,b,names):
 out=[]
 for k,ids in enumerate(ix):
  pred=np.argmax(phi[ids]@W+b[None,:],axis=1);cm=np.zeros((len(names),len(names)),dtype=np.int64);np.add.at(cm,(y[ids],pred),1)
  out.append(_evaluation_report_wire_roundtrip({"client_id":k,"confusion_matrix":cm,"n_examples":len(ids)}))
 return out
def write_csv(path,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with path.open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def local_clients(Xtr,ytr,Phi,ids,Xv,yv,Xte,yte,val_ids,test_ids,names,mu):
 clients=[]
 # Match local_round's feature-cache digest so only gradients are recomputed.
 with np.load(FEATURE) as fm: lm=fm["landmarks"];transform=fm["transform"]
 h=hashlib.sha256()
 for a in (lm,transform):
  a=np.ascontiguousarray(a);h.update(str(a.shape).encode("ascii"));h.update(a.dtype.str.encode("ascii"));h.update(a.tobytes())
 for k,ix in enumerate(ids):
  c=FedQKSVMClient(client_id=k,X_local_enc=Xtr[ix],y_local=ytr[ix],n_qubits=4,C=5.,kernel_subsample=64,privacy_mode="locality",class_names=names,seed=SEED+k,optimizer="sgd",local_epochs=3,learning_rate=.2,regularization=.2,proximal_mu=mu,multiclass_strategy="crammer_singer",X_validation_local=Xv[val_ids[k]],y_validation_local=yv[val_ids[k]],X_test_local=Xte[test_ids[k]],y_test_local=yte[test_ids[k]])
  c._cached_phi_local=Phi[ix[c._idx_sub]].copy();c._cached_feature_map_key=h.hexdigest()
  if set(np.unique(c.y_sub))!=set(np.unique(ytr[ix])):raise AssertionError("local gradient sample omits a present class")
  clients.append(c)
 return clients

def main():
 if OUT.exists():raise FileExistsError(f"Refusing to overwrite {OUT}")
 load_config(str(CONFIG));cfg=yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
 assert (cfg["data"]["n_train_quantum"],cfg["data"]["n_val_quantum"],cfg["data"]["n_test_quantum"])==(600,1000,5000)
 assert cfg["federated"]["n_clients"]==3 and cfg["federated"]["kernel_subsample"]==64
 z=np.load(SPLIT,allow_pickle=True);fm=np.load(FEATURE); Xtr,Xv,Xte=z["Ztr"],z["Zv"],z["Zte"];ytr,yv,yte=z["ytr"],z["yv"],z["yte"];names=z["names"].tolist();Phi_tr=fm["Phi_train"];lm=fm["landmarks"];transform=fm["transform"]
 assert digest(lm)==json.loads((ROOT/"results/e2_multiseed_aggregation_seed42_123_2026_20261020/seed_42/metrics.json").read_text())["landmarks_sha256"]
 assert digest(transform)==json.loads((ROOT/"results/e2_multiseed_aggregation_seed42_123_2026_20261020/seed_42/metrics.json").read_text())["nystrom_transform_sha256"]
 val_ids=eval_ix(yv,3,SEED+71);test_ids=eval_ix(yte,3,SEED+97)
 OUT.mkdir(parents=True);start=time.perf_counter();comparison=[];rounds=[];partitions={};detail={}
 # Central reference (same fixed map) is trained using train only.
 central=SVC(kernel="precomputed",C=5.,class_weight="balanced",random_state=SEED).fit(Phi_tr@Phi_tr.T,ytr)
 for alpha in ALPHAS:
  sent=np.arange(600,dtype=np.int64)[:,None];sent_chunks,si=dirichlet_partition(sent,ytr,3,alpha,seed=SEED,class_names=names);ids=[q[:,0].astype(int) for q,_ in sent_chunks]
  chunks,pi=dirichlet_partition(Xtr,ytr,3,alpha,seed=SEED,class_names=names)
  if si["forced_rebalance"]!=pi["forced_rebalance"]:raise AssertionError("partition index replay differs")
  for (xx,yy),ix in zip(chunks,ids):
   if not np.array_equal(xx,Xtr[ix]) or not np.array_equal(yy,ytr[ix]):raise AssertionError("partition row mismatch")
  cat=np.concatenate(ids)
  if len(np.unique(cat))!=600 or not np.array_equal(np.sort(cat),np.arange(600)):raise AssertionError("client partition must cover train once")
  client_stats=[]
  for k,ix in enumerate(ids):
   counts=np.bincount(ytr[ix],minlength=9);client_stats.append({"client_id":k,"n_samples":len(ix),"class_counts":{names[j]:int(counts[j]) for j in range(9)},"missing_classes":[names[j] for j in range(9) if counts[j]==0],"class_diversity":int(np.count_nonzero(counts)),"small_below_kernel_subsample64":len(ix)<64})
  partitions[str(alpha)]={"seed":SEED,"alpha":alpha,"indices_by_client":[q.tolist() for q in ids],"client_stats":client_stats,"forced_empty_client_rebalance":pi["forced_rebalance"],"train_rows_hash":digest(np.column_stack([z["Xtr"],ytr]))}
  Phi_v=np.empty((len(yv),16)) if False else None
  # Feature map held fixed across every method/alpha.
  Kval,_=compute_kernel_matrix(Xv,lm,show_progress=False,desc=f"E4 alpha{alpha} validation map");Phi_v=Kval@transform
  model_specs=[(m,0.) for m in BASE_METHODS]+[(f"fedprox_mu_{mu:g}",mu) for mu in PROX_CANDIDATES]
  candidate_data={};selected_states={}
  for label,mu in model_specs:
   strategy=label if label in BASE_METHODS else "fed_sample"
   clients=local_clients(Xtr,ytr,Phi_tr,ids,Xv,yv,Xte,yte,val_ids,test_ids,names,mu)
   server=FedQKSVMServer(n_clients=3,n_qubits=4,C=5.,aggregation=strategy,class_weight_exp=.5,noise_weight_exp=.5,max_sv=16,seed=SEED);server.global_state=copy.deepcopy(FedQKSVMServer(n_clients=3,n_qubits=4,C=5.,aggregation="fed_sample",max_sv=16,seed=SEED).initialize(None,None,n_classes=9,landmark_source="synthetic",angle_min=0.,angle_max=float(np.pi)))
   if not np.array_equal(server.global_state.support_vectors,lm):raise AssertionError("landmark mismatch")
   server.global_state.nystrom_transform=transform.copy();cands=[];rdiag=[];t0=time.perf_counter()
   for r in range(1,6):
    contrib=[c.local_round(server.global_state,r) for c in clients];state,rm=server.aggregate(contrib,r)
    vr=make_reports(Phi_v,yv,val_ids,state.global_coefficients,state.global_bias,names);vcm=_sum_confusion_matrices(vr,9);vm=metric(vcm,names)
    server.record_local_evaluation(rm,"validation",vcm,sum(q["report_upload_bytes"] for q in vr));scores=[c.evaluate_broadcast_model(state) for c in clients];server.record_client_scores(rm,scores);server.global_state.round_metrics[-1]=rm
    cands.append((vm["macro_f1"],r,copy.deepcopy(state)))
    entry={"alpha":alpha,"method_label":label,"aggregation_strategy":strategy,"proximal_mu":mu,"round":r,"validation":vm,"aggregation_weights":rm["aggregation_weights"],"aggregation_rule":rm.get("aggregation_rule"),"client_update_norms":rm["client_update_norms"],"model_delta_norm":rm["model_delta_norm"],"round_upload_bytes":rm["round_upload_bytes"],"round_download_bytes":rm["round_download_bytes"],"round_time_sec":rm["round_time_sec"]};rdiag.append(entry);rounds.append(entry)
   _,sr,ss=max(cands,key=lambda q:(q[0],-q[1]));summary={"label":label,"aggregation":strategy,"proximal_mu":mu,"selected_round":sr,"validation":next(e["validation"] for e in rdiag if e["round"]==sr),"training_wall_sec":time.perf_counter()-t0,"communication_before_test":{"upload_bytes":server.cumulative_upload_bytes,"download_bytes":server.cumulative_download_bytes,"total_bytes":server.cumulative_upload_bytes+server.cumulative_download_bytes}}
   candidate_data[label]={"summary":summary,"validation_by_round":[{"round":e["round"],"macro_f1":e["validation"]["macro_f1"],"balanced_accuracy":e["validation"]["balanced_accuracy"]} for e in rdiag]}
   if label in BASE_METHODS:selected_states[label]=(server,ss)
   else:selected_states[label]=(server,ss)
  # Choose FedProx mu strictly by its best validation Macro-F1, ties to smaller mu/earlier round.
  prox_label=max((f"fedprox_mu_{mu:g}" for mu in PROX_CANDIDATES),key=lambda lab:(candidate_data[lab]["summary"]["validation"]["macro_f1"],-float(lab.rsplit("_",1)[1]),-candidate_data[lab]["summary"]["selected_round"]))
  for mu in PROX_CANDIDATES:
   lab=f"fedprox_mu_{mu:g}"
   if lab!=prox_label:selected_states.pop(lab)
  for lab in [*BASE_METHODS,prox_label]:
   if lab.startswith("fedprox_mu_"):name="fedprox"
   elif lab=="fed_sample":name="fedavg"
   elif lab=="fed_class_noise":name="kernel_quality"
   elif lab=="uniform":name="uniform"
   else:name="coordinate_median"
   selected_states[name]=selected_states.pop(lab)
  Kte,_=compute_kernel_matrix(Xte,lm,show_progress=False,desc=f"E4 alpha{alpha} test map");Phi_te=Kte@transform;results={}
  for name,(server,state) in selected_states.items():
   tr=make_reports(Phi_te,yte,test_ids,state.global_coefficients,state.global_bias,names);cm=_sum_confusion_matrices(tr,9);tm=metric(cm,names)
   label="fedprox" if name=="fedprox" else {"fedavg":"fed_sample","kernel_quality":"fed_class_noise","uniform":"uniform","coordinate_median":"coordinate_median"}[name]
   candidate_label=prox_label if name=="fedprox" else label
   summ=candidate_data[candidate_label]["summary"];results[name]={**summ,"test":tm,"test_report_upload_bytes":sum(q["report_upload_bytes"] for q in tr),"method_label":label}
   comparison.append({"alpha":alpha,"model":name,"accuracy":tm["accuracy"],"balanced_accuracy":tm["balanced_accuracy"],"macro_f1":tm["macro_f1"],"selected_round":state.round_num,"selected_proximal_mu":summ["proximal_mu"],"communication_before_test_bytes":summ["communication_before_test"]["total_bytes"],"training_wall_sec":summ["training_wall_sec"]})
  cp=central.predict(Phi_te@Phi_tr.T);ccm=np.zeros((9,9),dtype=np.int64);np.add.at(ccm,(yte,cp),1);central_metrics=metric(ccm,names)
  comparison.append({"alpha":alpha,"model":"central_nystrom_rank16","accuracy":central_metrics["accuracy"],"balanced_accuracy":central_metrics["balanced_accuracy"],"macro_f1":central_metrics["macro_f1"],"selected_round":None,"selected_proximal_mu":None,"communication_before_test_bytes":0,"training_wall_sec":None})
  detail[str(alpha)]={"seed":SEED,"client_stats":client_stats,"same_client_rows_all_methods":True,"same_nystrom_transform_all_methods":True,"selected_fedprox_candidate":prox_label,"fedprox_validation_candidates":{f"mu_{mu:g}":candidate_data[f"fedprox_mu_{mu:g}"] for mu in PROX_CANDIDATES},"methods":results,"central_nystrom_rank16_test":central_metrics,"robust_method":{"algorithm":"coordinate-wise median of the joint coefficient-and-bias update","assumptions":"at least 3 clients; coordinate-wise median; no malicious-client simulation","limitation":"with K=3, estimates are fragile; no statistical or Byzantine resilience guarantee is claimed","scalar_coefficients":"per-client 1/K are nominal participation weights only; median has coordinate-specific selection, not a single scalar coefficient"}}
  (OUT/f"alpha_{alpha:g}_metrics.json").write_text(json.dumps(detail[str(alpha)],indent=2),encoding="utf-8");(OUT/f"alpha_{alpha:g}_client_partition.json").write_text(json.dumps(partitions[str(alpha)],indent=2),encoding="utf-8")
 write_csv(OUT/"test_comparison.csv",comparison);(OUT/"round_validation_and_update_norms.json").write_text(json.dumps(rounds,indent=2),encoding="utf-8");(OUT/"client_partitions.json").write_text(json.dumps(partitions,indent=2),encoding="utf-8")
 (OUT/"run_manifest.json").write_text(json.dumps({"experiment":"E4 aggregation strategies pilot","seed":SEED,"config":str(CONFIG.relative_to(ROOT)),"split_source":str(SPLIT.relative_to(ROOT)),"split_sizes":[600,1000,5000],"alphas":ALPHAS,"rank":16,"kernel_subsample":64,"learning_rate":.2,"local_epochs":3,"rounds":5,"regularization":.2,"fedprox_mu_candidates_validation_only":PROX_CANDIDATES,"selected_checkpoint":"validation Macro-F1; ties earliest round","robust_method":"coordinate median; minimum 3 clients; no guarantee claimed","wall_sec":time.perf_counter()-start},indent=2),encoding="utf-8")
 print(f"E4 pilot complete: {OUT}")
if __name__=="__main__":main()
