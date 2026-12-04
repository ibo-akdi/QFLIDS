"""Three-seed E4 aggregation comparison with validation-only selection."""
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

OUT=ROOT/"results"/"e4_aggregation_multiseed_seed42_123_2026_20261020"
CONFIG=ROOT/"configs"/"academic_rare_class.yaml"
E2=ROOT/"results"/"e2_multiseed_aggregation_seed42_123_2026_20261020"
SEEDS=(42,123,2026);ALPHAS=(.1,1.0);METHODS=("fedavg","kernel_quality","uniform","coordinate_median","fedprox");PROX=(.01,.1,1.0)
EXPECTED_MAPS={
 "42":("380ee1347bbe16ff1beb84701a241cbe18a43724ab7f2a074f0d5ae3155b103e","266ef3be4652b85f6e0860ec3ead1434bf1f453cd1d8830b793f6608c5f18bcc"),
 "123":("f49ef2239d05e5b4d5e74e8754a66793e9b171dae358c30200c8c97373213b1e","7ed84a3bfdab04fc2bdfd7e885a0c401ba4c7277ef3f5b0e2e4cd4133fe5c0a5"),
 "2026":("8e79835c2df6b014a94ce8a652db112ee66d581e0426e0984ab581ede081756f","e6b77488e5c02977f5df7b906e67a565aeacddfd313ef5bf308e8a11e618ec54")}

def sha(a):
 a=np.ascontiguousarray(a);h=hashlib.sha256();h.update(str(a.shape).encode("ascii"));h.update(a.dtype.str.encode("ascii"));h.update(a.tobytes());return h.hexdigest()
def split_hash(X,y):return hashlib.sha256(np.ascontiguousarray(np.column_stack([X,y])).view(np.uint8)).hexdigest()
def score(cm,names,seed):
 m=evaluate_confusion_matrix(cm,class_names=names,task="multiclass",model_name="E4",experiment_name="multiseed",seed=seed,n_train=600,n_test=int(cm.sum()),print_report=False);pc={}
 for i,n in enumerate(names):
  s=int(cm[i].sum());tp=int(cm[i,i]);q=int(cm[:,i].sum());p=tp/q if q else 0.;r=tp/s if s else 0.;f=2*p*r/(p+r) if p+r else 0.;pc[n]={"precision":p,"recall":r,"f1":f,"support":s}
 return {"accuracy":float(m.accuracy),"balanced_accuracy":float(m.balanced_accuracy),"macro_f1":float(m.macro_f1),"confusion_matrix":cm.astype(int).tolist(),"per_class":pc}
def shard_ids(y,k,seed):
 rng=np.random.default_rng(seed);rows=[[] for _ in range(k)]
 for c in np.unique(y):
  ix=np.flatnonzero(y==c);rng.shuffle(ix)
  for j,p in enumerate(np.array_split(ix,k)):rows[j].extend(p.tolist())
 for row in rows:rng.shuffle(row)
 return [np.asarray(row,dtype=int) for row in rows]
def local_reports(phi,y,indices,W,b,names):
 out=[]
 for k,ix in enumerate(indices):
  pred=np.argmax(phi[ix]@W+b[None,:],axis=1);cm=np.zeros((len(names),len(names)),dtype=np.int64);np.add.at(cm,(y[ix],pred),1)
  out.append(_evaluation_report_wire_roundtrip({"client_id":k,"confusion_matrix":cm,"n_examples":len(ix)}))
 return out
def write_csv(path,rows):
 fields=list(dict.fromkeys(k for row in rows for k in row))
 with path.open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def clients_for(seed,mu,Xtr,ytr,Phi,ids,Xv,yv,Xte,yte,valids,testids,names,lm,transform):
 h=hashlib.sha256()
 for a in (lm,transform):
  a=np.ascontiguousarray(a);h.update(str(a.shape).encode("ascii"));h.update(a.dtype.str.encode("ascii"));h.update(a.tobytes())
 out=[]
 for k,ix in enumerate(ids):
  c=FedQKSVMClient(client_id=k,X_local_enc=Xtr[ix],y_local=ytr[ix],n_qubits=4,C=5.,kernel_subsample=64,privacy_mode="locality",class_names=names,seed=seed+k,optimizer="sgd",local_epochs=3,learning_rate=.2,regularization=.2,multiclass_strategy="crammer_singer",X_validation_local=Xv[valids[k]],y_validation_local=yv[valids[k]],X_test_local=Xte[testids[k]],y_test_local=yte[testids[k]],proximal_mu=mu)
  c._cached_phi_local=Phi[ix[c._idx_sub]].copy();c._cached_feature_map_key=h.hexdigest()
  if set(np.unique(c.y_sub))!=set(np.unique(ytr[ix])):raise AssertionError("client gradient subsample omits a local class")
  out.append(c)
 return out

def main():
 if OUT.exists():raise FileExistsError(f"Refusing to overwrite {OUT}")
 load_config(str(CONFIG));cfg=yaml.safe_load(CONFIG.read_text(encoding="utf-8"));assert (cfg["data"]["n_train_quantum"],cfg["data"]["n_val_quantum"],cfg["data"]["n_test_quantum"])==(600,1000,5000);assert cfg["federated"]["n_clients"]==3 and cfg["federated"]["kernel_subsample"]==64
 OUT.mkdir(parents=True);t_all=time.perf_counter();all_rows=[];all_rounds=[];all_parts={};all_candidates=[]
 for seed in SEEDS:
  sd=OUT/f"seed_{seed}";sd.mkdir();z=np.load(E2/f"seed_{seed}"/"sampled_splits.npz",allow_pickle=True);Xtr,Xv,Xte=z["Ztr"],z["Zv"],z["Zte"];ytr,yv,yte=z["ytr"],z["yv"],z["yte"];names=z["names"].tolist()
  assert (len(ytr),len(yv),len(yte),len(names))==(600,1000,5000,9)
  hashes={"train":split_hash(z["Xtr"],ytr),"validation":split_hash(z["Xv"],yv),"test":split_hash(z["Xte"],yte)};old=json.loads((E2/f"seed_{seed}"/"metrics.json").read_text(encoding="utf-8"));assert hashes==old["split_hashes"],f"seed {seed} split hash mismatch"
  init_server=FedQKSVMServer(n_clients=3,n_qubits=4,C=5.,aggregation="fed_sample",class_weight_exp=.5,noise_weight_exp=.5,max_sv=16,seed=seed);initial=init_server.initialize(None,None,n_classes=9,landmark_source="synthetic",angle_min=0.,angle_max=float(np.pi));lm=initial.support_vectors.copy();transform=initial.nystrom_transform.copy();map_hash=(sha(lm),sha(transform));assert map_hash==EXPECTED_MAPS[str(seed)],f"seed {seed} Nyström map mismatch"
  kt,_=compute_kernel_matrix(Xtr,lm,show_progress=False,desc=f"E4 s{seed} train map");Phi_tr=kt@transform;kv,_=compute_kernel_matrix(Xv,lm,show_progress=False,desc=f"E4 s{seed} val map");Phi_v=kv@transform
  valids=shard_ids(yv,3,seed+71);testids=shard_ids(yte,3,seed+97)
  np.savez_compressed(sd/"fixed_splits_and_map.npz",Xtr=z["Xtr"],Ztr=Xtr,ytr=ytr,Xv=z["Xv"],Zv=Xv,yv=yv,Xte=z["Xte"],Zte=Xte,yte=yte,names=z["names"],landmarks=lm,transform=transform,Phi_train=Phi_tr)
  alpha_parts={};alpha_results={};alpha_states={};seed_start=time.perf_counter()
  for alpha in ALPHAS:
   sent=np.arange(600,dtype=np.int64)[:,None];si,_=dirichlet_partition(sent,ytr,3,alpha,seed=seed,class_names=names);ids=[q[:,0].astype(int) for q,_ in si];chunks,pi=dirichlet_partition(Xtr,ytr,3,alpha,seed=seed,class_names=names)
   if si[0][0].shape[0] < 0:raise AssertionError("unreachable")
   for (xx,yy),ix in zip(chunks,ids):
    if not np.array_equal(xx,Xtr[ix]) or not np.array_equal(yy,ytr[ix]):raise AssertionError("Dirichlet index replay mismatch")
   cat=np.concatenate(ids);assert len(np.unique(cat))==600 and np.array_equal(np.sort(cat),np.arange(600))
   cstats=[]
   for k,ix in enumerate(ids):
    counts=np.bincount(ytr[ix],minlength=9);cstats.append({"client_id":k,"n_samples":len(ix),"class_counts":{names[i]:int(counts[i]) for i in range(9)},"missing_classes":[names[i] for i in range(9) if counts[i]==0],"class_diversity":int(np.count_nonzero(counts)),"small_below_kernel_subsample64":len(ix)<64})
   alpha_parts[str(alpha)]={"seed":seed,"alpha":alpha,"train_indices_by_client":[q.tolist() for q in ids],"client_stats":cstats,"forced_empty_client_rebalance":pi["forced_rebalance"],"train_rows_hash":hashes["train"]};alpha_parts[str(alpha)]["same_rows_and_map_across_methods"]=True
   variants=[("fedavg","fed_sample",0.) ,("kernel_quality","fed_class_noise",0.),("uniform","uniform",0.),("coordinate_median","coordinate_median",0.)]+[(f"fedprox_mu_{mu:g}","fed_sample",mu) for mu in PROX]
   cand_summaries={};cand_states={}
   for label,strategy,mu in variants:
    clients=clients_for(seed,mu,Xtr,ytr,Phi_tr,ids,Xv,yv,Xte,yte,valids,testids,names,lm,transform)
    server=FedQKSVMServer(n_clients=3,n_qubits=4,C=5.,aggregation=strategy,class_weight_exp=.5,noise_weight_exp=.5,max_sv=16,seed=seed);server.global_state=copy.deepcopy(initial);server.global_state.round_num=0;server.global_state.round_metrics=[]
    best=[];method_rounds=[];t0=time.perf_counter()
    for rnd in range(1,6):
     contrib=[c.local_round(server.global_state,rnd) for c in clients];state,rm=server.aggregate(contrib,rnd);rr=local_reports(Phi_v,yv,valids,state.global_coefficients,state.global_bias,names);cm=_sum_confusion_matrices(rr,9);vm=score(cm,names,seed)
     server.record_local_evaluation(rm,"validation",cm,sum(q["report_upload_bytes"] for q in rr));scores=[c.evaluate_broadcast_model(state) for c in clients];server.record_client_scores(rm,scores);server.global_state.round_metrics[-1]=rm
     best.append((vm["macro_f1"],rnd,copy.deepcopy(state)))
     entry={"seed":seed,"alpha":alpha,"method":label,"aggregation_strategy":strategy,"proximal_mu":mu,"round":rnd,"validation":vm,"aggregation_weights":rm["aggregation_weights"],"aggregation_rule":rm.get("aggregation_rule"),"client_update_norms":rm["client_update_norms"],"model_delta_norm":rm["model_delta_norm"],"round_upload_bytes":rm["round_upload_bytes"],"round_download_bytes":rm["round_download_bytes"],"round_time_sec":rm["round_time_sec"]}
     method_rounds.append(entry);all_rounds.append(entry)
    _,selected_round,selected=max(best,key=lambda q:(q[0],-q[1]));summary={"label":label,"aggregation":strategy,"proximal_mu":mu,"selected_round":selected_round,"validation":next(q["validation"] for q in method_rounds if q["round"]==selected_round),"validation_macro_f1_by_round":[q["validation"]["macro_f1"] for q in method_rounds],"client_update_norms_by_round":[q["client_update_norms"] for q in method_rounds],"aggregation_weights_by_round":[q["aggregation_weights"] for q in method_rounds],"training_wall_sec":time.perf_counter()-t0,"communication_before_test":{"upload_bytes":server.cumulative_upload_bytes,"download_bytes":server.cumulative_download_bytes,"total_bytes":server.cumulative_upload_bytes+server.cumulative_download_bytes}}
    cand_summaries[label]=summary;cand_states[label]=(server,selected)
    if label in METHODS and label!="fedprox":pass
   chosen_prox=max((f"fedprox_mu_{mu:g}" for mu in PROX),key=lambda lab:(cand_summaries[lab]["validation"]["macro_f1"],-float(lab.rsplit("_",1)[1]),-cand_summaries[lab]["selected_round"]))
   selected={m:cand_states[m] for m in ("fedavg","kernel_quality","uniform","coordinate_median")};selected["fedprox"]=cand_states[chosen_prox]
   alpha_results[str(alpha)]={"seed":seed,"alpha":alpha,"client_stats":cstats,"same_client_rows_and_nystrom_map_for_all_methods":True,"methods_validation_selected":{m:cand_summaries[m] for m in selected if m!="fedprox"}|{"fedprox":cand_summaries[chosen_prox]},"fedprox_candidates_validation_only":{f"mu_{mu:g}":cand_summaries[f"fedprox_mu_{mu:g}"] for mu in PROX},"selected_fedprox_candidate":chosen_prox,"method_states_internal":None}
   alpha_states[str(alpha)]=selected;all_candidates.append({"seed":seed,"alpha":alpha,"selected_mu":float(chosen_prox.rsplit("_",1)[1]),"selected_mu_candidate":chosen_prox,"validation_macro_f1_by_mu":{f"{mu:g}":cand_summaries[f"fedprox_mu_{mu:g}"]["validation"]["macro_f1"] for mu in PROX}})
  # Only after both alpha conditions have frozen every checkpoint do we project test rows.
  kte,_=compute_kernel_matrix(Xte,lm,show_progress=False,desc=f"E4 s{seed} test map");Phi_te=kte@transform
  for alpha in ALPHAS:
   res=alpha_results[str(alpha)];res.pop("method_states_internal",None);metrics={}
   for name,(server,state) in alpha_states[str(alpha)].items():
    tr=local_reports(Phi_te,yte,testids,state.global_coefficients,state.global_bias,names);cm=_sum_confusion_matrices(tr,9);tm=score(cm,names,seed);summary=res["methods_validation_selected"][name];metrics[name]={**summary,"test":tm,"test_report_upload_bytes":sum(q["report_upload_bytes"] for q in tr)}
    all_rows.append({"seed":seed,"alpha":alpha,"model":name,"accuracy":tm["accuracy"],"balanced_accuracy":tm["balanced_accuracy"],"macro_f1":tm["macro_f1"],"selected_round":int(state.round_num),"selected_proximal_mu":summary["proximal_mu"],"communication_before_test_bytes":summary["communication_before_test"]["total_bytes"],"test_report_upload_bytes":sum(q["report_upload_bytes"] for q in tr),"training_wall_sec":summary["training_wall_sec"]})
   res["methods"]=metrics;res["test_used_only_after_all_alpha_checkpoints_frozen"]=True
   (sd/f"alpha_{alpha:g}_metrics.json").write_text(json.dumps(res,indent=2),encoding="utf-8")
  (sd/"client_partitions.json").write_text(json.dumps(alpha_parts,indent=2),encoding="utf-8");all_parts[str(seed)]=alpha_parts
  (sd/"seed_manifest.json").write_text(json.dumps({"seed":seed,"split_source":str((E2/f"seed_{seed}"/"sampled_splits.npz").relative_to(ROOT)),"split_hashes":hashes,"landmarks_sha256":map_hash[0],"transform_sha256":map_hash[1],"sizes":[600,1000,5000],"within_seed_alpha_splits_shared":True,"wall_sec":time.perf_counter()-seed_start},indent=2),encoding="utf-8")
  print(f"completed seed {seed}",flush=True)
 write_csv(OUT/"per_seed_alpha_method_comparison.csv",all_rows)
 aggregate=[]
 for a in ALPHAS:
  for m in METHODS:
   rows=[q for q in all_rows if q["alpha"]==a and q["model"]==m];r={"alpha":a,"model":m}
   for k in ("accuracy","balanced_accuracy","macro_f1","communication_before_test_bytes","training_wall_sec"):
    v=np.asarray([q[k] for q in rows],float);r[f"{k}_mean"]=float(v.mean());r[f"{k}_sd"]=float(v.std(ddof=1))
   aggregate.append(r)
 write_csv(OUT/"mean_sd_by_alpha_method.csv",aggregate)
 paired=[]
 for a in ALPHAS:
  base={q["seed"]:q for q in all_rows if q["alpha"]==a and q["model"]=="fedavg"}
  for m in METHODS:
   if m=="fedavg":continue
   for q in [q for q in all_rows if q["alpha"]==a and q["model"]==m]:
    b=base[q["seed"]];paired.append({"alpha":a,"seed":q["seed"],"model":m,**{f"{k}_delta_vs_fedavg":q[k]-b[k] for k in ("accuracy","balanced_accuracy","macro_f1")}})
 write_csv(OUT/"paired_differences_vs_fedavg.csv",paired)
 class_rows=[]
 for a in ALPHAS:
  for m in METHODS:
   per_seed=[]
   for seed in SEEDS:
    obj=json.loads((OUT/f"seed_{seed}"/f"alpha_{a:g}_metrics.json").read_text(encoding="utf-8"))["methods"][m]["test"]["per_class"];per_seed.append(obj)
    for cname,v in obj.items():class_rows.append({"alpha":a,"model":m,"seed":seed,"class":cname,**v})
   for cname in per_seed[0]:
    for key in ("precision","recall","f1"):
     vals=[q[cname][key] for q in per_seed];class_rows.append({"alpha":a,"model":m,"seed":"mean_sd","class":cname,"support":per_seed[0][cname]["support"],f"{key}_mean":float(np.mean(vals)),f"{key}_sd":float(np.std(vals,ddof=1))})
 write_csv(OUT/"class_metrics_mean_sd.csv",class_rows)
 (OUT/"round_validation_update_norms.json").write_text(json.dumps(all_rounds,indent=2),encoding="utf-8");(OUT/"all_seed_client_partitions.json").write_text(json.dumps(all_parts,indent=2),encoding="utf-8");(OUT/"fedprox_validation_candidates.json").write_text(json.dumps(all_candidates,indent=2),encoding="utf-8")
 (OUT/"run_manifest.json").write_text(json.dumps({"experiment":"E4 aggregation multiseed pilot","config":str(CONFIG.relative_to(ROOT)),"seeds":SEEDS,"alphas":ALPHAS,"rank":16,"kernel_subsample":64,"learning_rate":.2,"local_epochs":3,"rounds":5,"regularization":.2,"fedprox_mu_candidates_validation_only":PROX,"checkpoint":"validation Macro-F1; earliest round tie break","test_policy":"all per-seed alpha/method checkpoints selected before test mapping/evaluation","robust_method":"coordinate-wise median; K=3; no attack simulation or resilience guarantee","wall_sec":time.perf_counter()-t_all},indent=2),encoding="utf-8")
 print(f"E4 multiseed complete: {OUT}",flush=True)
if __name__=="__main__":main()
