"""Three-seed E5 utility validation with secure client-update DP noise."""
from __future__ import annotations
import copy, hashlib, json, math, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import yaml
from src.config import load_config
from src.federation import FedQKSVMClient, FedQKSVMServer
from src.metrics import evaluate_confusion_matrix
from src.quantum_kernel import compute_kernel_matrix

CONFIG=ROOT/"configs"/"academic_rare_class.yaml"
E4=ROOT/"results"/"e4_aggregation_multiseed_seed42_123_2026_20261020"
OUT=ROOT/"results"/"e5_dp_multiseed_utility_20261021"
SEEDS=(42,123,2026); EPSILONS=(0.5,1.0,2.0,5.0); DELTA=1e-5; CLIP=1.0
CONDITIONS=("dp_off",)+tuple(f"epsilon_{e:g}" for e in EPSILONS)

def digest(a):
    a=np.ascontiguousarray(a); h=hashlib.sha256(); h.update(str(a.shape).encode()); h.update(a.dtype.str.encode()); h.update(a.tobytes()); return h.hexdigest()
def split_digest(x,y): return hashlib.sha256(np.ascontiguousarray(np.column_stack([x,y])).view(np.uint8)).hexdigest()
def make_shards(y,n,seed):
    rng=np.random.default_rng(seed); rows=[[] for _ in range(n)]
    for cls in np.unique(y):
        ids=np.flatnonzero(y==cls); rng.shuffle(ids)
        for k,part in enumerate(np.array_split(ids,n)): rows[k].extend(part.tolist())
    for row in rows: rng.shuffle(row)
    return [np.asarray(x,dtype=int) for x in rows]
def evaluate(phi,y,shards,state,names,seed,split):
    cm=np.zeros((len(names),len(names)),dtype=np.int64)
    for ids in shards:
        pred=np.argmax(phi[ids]@state.global_coefficients+state.global_bias[None,:],axis=1)
        np.add.at(cm,(y[ids],pred),1)
    m=evaluate_confusion_matrix(cm,class_names=names,task="multiclass",model_name="Fed-QKSVM-Nystrom",
        experiment_name=f"E5-DP-multiseed-{split}",seed=seed,n_train=600,n_test=int(cm.sum()),print_report=False)
    per={}
    for i,name in enumerate(names):
        support,predicted,tp=int(cm[i].sum()),int(cm[:,i].sum()),int(cm[i,i])
        precision=tp/predicted if predicted else 0.; recall=tp/support if support else 0.
        per[name]={"precision":precision,"recall":recall,"f1":2*precision*recall/(precision+recall) if precision+recall else 0.,
                   "support":support,"predicted_count":predicted}
    return {"accuracy":float(m.accuracy),"balanced_accuracy":float(m.balanced_accuracy),"macro_f1":float(m.macro_f1),
            "confusion_matrix":cm.tolist(),"per_class":per,
            "predicted_class_count":{name:int(cm[:,i].sum()) for i,name in enumerate(names)}}
def sample_stats(vals):
    vals=np.asarray(vals,dtype=float); return {"mean":float(vals.mean()),"sample_std":float(vals.std(ddof=1)) if len(vals)>1 else 0.}
def summarize(results,names):
    summary={}
    metric_names=("accuracy","balanced_accuracy","macro_f1")
    for cond in CONDITIONS:
        perseed={s:results[str(s)][cond]["test"] for s in SEEDS}
        row={m:sample_stats([perseed[s][m] for s in SEEDS]) for m in metric_names}
        row["per_class"]={c:{metric:sample_stats([perseed[s]["per_class"][c][metric] for s in SEEDS])
                              for metric in ("recall","f1")} for c in names}
        row["paired_delta_vs_dp_off"]={}
        if cond!="dp_off":
            for metric in metric_names:
                deltas=[results[str(s)][cond]["test"][metric]-results[str(s)]["dp_off"]["test"][metric] for s in SEEDS]
                row["paired_delta_vs_dp_off"][metric]={"by_seed":{str(s):float(results[str(s)][cond]["test"][metric]-results[str(s)]["dp_off"]["test"][metric]) for s in SEEDS},**sample_stats(deltas)}
        summary[cond]=row
    return summary

def main():
    if not OUT.exists(): raise FileNotFoundError("Create and ACL-restrict the result folder before running; see PRIVACY_POLICY.md")
    allowed={"PRIVACY_POLICY.md"}
    unexpected=[p.name for p in OUT.iterdir() if p.name not in allowed]
    if unexpected: raise FileExistsError(f"Refusing to overwrite existing output(s): {unexpected}")
    import subprocess
    acl_check = subprocess.run(["powershell","-NoProfile","-Command",
        f"$a=Get-Acl -LiteralPath '{OUT}'; $o=@{{protected=$a.AreAccessRulesProtected; access=$a.Access | ForEach-Object {{ @{{identity=$_.IdentityReference.ToString(); type=$_.AccessControlType.ToString(); inherited=$_.IsInherited}} }} }}; $o | ConvertTo-Json -Compress -Depth 4"],
        capture_output=True,text=True,check=True)
    acl_info=json.loads(acl_check.stdout)
    permitted={"NT AUTHORITY\\SYSTEM","BUILTIN\\Administrators",
               "DESKTOP-GP47UVP\\acer","DESKTOP-GP47UVP\\CodexSandboxOffline"}
    actual={row["identity"] for row in acl_info["access"]}
    if (not acl_info["protected"] or actual!=permitted or
            any(row["type"]!="Allow" or row["inherited"] for row in acl_info["access"])):
        raise PermissionError("Output folder ACL must be protected and limited to the documented principals")
    load_config(str(CONFIG)); cfg=yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert [cfg["data"][k] for k in ("n_train_quantum","n_val_quantum","n_test_quantum")] == [600,1000,5000]
    assert cfg["federated"]["n_clients"]==3
    started=time.perf_counter(); results={}; manifests={}
    for seed in SEEDS:
        source=E4/f"seed_{seed}"; z=np.load(source/"fixed_splits_and_map.npz",allow_pickle=True)
        Xtr,Xv,Xte=z["Ztr"],z["Zv"],z["Zte"]; ytr,yv,yte=z["ytr"],z["yv"],z["yte"]
        names=z["names"].tolist(); landmarks,transform=z["landmarks"],z["transform"]
        assert (len(ytr),len(yv),len(yte),len(names))==(600,1000,5000,9)
        old=json.loads((source/"seed_manifest.json").read_text(encoding="utf-8"))
        split_hashes={"train":split_digest(z["Xtr"],ytr),"validation":split_digest(z["Xv"],yv),"test":split_digest(z["Xte"],yte)}
        assert split_hashes==old["split_hashes"]
        parts_doc=json.loads((source/"client_partitions.json").read_text(encoding="utf-8"))["1.0"]
        client_rows=[np.asarray(ids,dtype=int) for ids in parts_doc["train_indices_by_client"]]
        assert parts_doc["same_rows_and_map_across_methods"] and len(client_rows)==3 and sum(len(x) for x in client_rows)==600
        assert digest(landmarks)==old["landmarks_sha256"] and digest(transform)==old["transform_sha256"]
        # Shared feature map fit from archived synthetic landmarks, before test is accessed.
        Ktr,_=compute_kernel_matrix(Xtr,landmarks,show_progress=False,desc=f"E5 seed {seed} train map"); Phitr=Ktr@transform
        Kv,_=compute_kernel_matrix(Xv,landmarks,show_progress=False,desc=f"E5 seed {seed} validation map"); Phiv=Kv@transform
        vparts=make_shards(yv,3,seed+71); chosen={}; row={}; train_sec={}
        for cond in CONDITIONS:
            eps=None if cond=="dp_off" else float(cond.removeprefix("epsilon_"))
            dp=eps is not None
            server=FedQKSVMServer(n_clients=3,n_qubits=4,C=5.0,aggregation="uniform",class_weight_exp=.5,noise_weight_exp=.5,max_sv=16,seed=seed)
            state=server.initialize(None,None,n_classes=9,landmark_source="synthetic",angle_min=0.,angle_max=float(np.pi))
            assert np.array_equal(state.support_vectors,landmarks) and np.array_equal(state.nystrom_transform,transform)
            clients=[]
            for k,ids in enumerate(client_rows):
                client=FedQKSVMClient(client_id=k,X_local_enc=Xtr[ids],y_local=ytr[ids],n_qubits=4,C=5.0,kernel_subsample=64,
                    privacy_mode="dp" if dp else "locality",dp_epsilon=eps if dp else float("inf"),dp_delta=DELTA,dp_clip_norm=CLIP,dp_rounds=5,
                    dp_randomness_mode="secure" if dp else None,class_names=names,seed=seed+k,optimizer="sgd",local_epochs=3,
                    learning_rate=.20,regularization=.20,multiclass_strategy="crammer_singer",
                    X_validation_local=Xv[vparts[k]],y_validation_local=yv[vparts[k]])
                client._cached_phi_local=Phitr[ids[client._idx_sub]].copy(); clients.append(client)
            runs=[]; candidates=[]; t0=time.perf_counter()
            for r in range(1,6):
                contributions=[c.local_round(server.global_state,r) for c in clients]
                state,rm=server.aggregate(contributions,r)
                if not np.allclose(rm["aggregation_weights"],[1/3]*3): raise AssertionError("Uniform averaging changed")
                val=evaluate(Phiv,yv,vparts,state,names,seed,"validation")
                record={"round":r,"validation":val,"postmechanism_update_norms":rm["client_update_norms"],
                        "model_delta_norm":rm["model_delta_norm"],"aggregation_weights":rm["aggregation_weights"],
                        "round_upload_bytes":rm["round_upload_bytes"],"round_download_bytes":rm["round_download_bytes"],
                        "round_time_sec":rm["round_time_sec"]}
                if dp:
                    diag=clients[0]._last_dp_diagnostics
                    record["public_accounting"]={k:diag[k] for k in ("randomness_mode","per_round_epsilon","per_round_delta","l2_sensitivity","noise_std")}
                    forbidden={"noise_seed","preclip_norm","clip_scale","realized_noise_norm"}
                    if any(set(c._last_dp_diagnostics)&forbidden for c in clients): raise AssertionError("Private RNG/diagnostic data exposed")
                runs.append(record); candidates.append((val["macro_f1"],r,copy.deepcopy(state)))
            _,selected,selected_state=max(candidates,key=lambda t:(t[0],-t[1]))
            chosen[cond]=selected_state; train_sec[cond]=time.perf_counter()-t0
            row[cond]={"epsilon":eps,"selected_round":selected,
                "selected_validation":next(x["validation"] for x in runs if x["round"]==selected),
                "validation_macro_f1_by_round":[x["validation"]["macro_f1"] for x in runs],"rounds":runs,
                "training_wall_sec":train_sec[cond],"communication_bytes":{"upload":server.cumulative_upload_bytes,
                    "download":server.cumulative_download_bytes,"total":server.cumulative_upload_bytes+server.cumulative_download_bytes}}
        # All validation selections for this seed are frozen before test data/map is touched.
        Kte,_=compute_kernel_matrix(Xte,landmarks,show_progress=False,desc=f"E5 seed {seed} test map after selection"); Phite=Kte@transform
        tparts=make_shards(yte,3,seed+97)
        for cond in CONDITIONS: row[cond]["test"]=evaluate(Phite,yte,tparts,chosen[cond],names,seed,"test")
        results[str(seed)]=row
        manifests[str(seed)]={"split_hashes":split_hashes,"landmark_sha256":digest(landmarks),"transform_sha256":digest(transform),
            "same_archived_alpha1_client_partition":True}
        print(f"Completed E5 seed {seed} ({time.perf_counter()-started:.1f}s total)",flush=True)
    summary=summarize(results,names)
    payload={"experiment":"E5 client-update DP utility validation","config":"configs/academic_rare_class.yaml","seeds":list(SEEDS),"alpha":1.0,
        "sizes":{"train":600,"validation":1000,"test":5000},"clients":3,"rank":16,"kernel_subsample":64,
        "learning_rate":.20,"local_epochs":3,"rounds":5,"aggregation":"uniform equal client weights",
        "delta":DELTA,"clip_norm":CLIP,"conditions":CONDITIONS,"per_seed":results,"summary_mean_sample_std":summary,
        "reproducibility_manifests":manifests,"elapsed_sec":time.perf_counter()-started,
        "privacy_scope":{"unit":"one fixed participating client's entire local dataset; replacement adjacency",
            "protected_transcript":"five sequential client-side joint coefficient/bias deltas, each L2 clipped at 1.0 and perturbed with analytic Gaussian noise",
            "sensitivity":2.0,"composition":"basic; per client epsilon/5 and delta/5; every client participates in all five rounds; no sampling amplification",
            "rng":"DP open uses OS-backed SystemRandom; no noise seed or noise samples stored; DP-off uses no noise",
            "out_of_scope":["client identity and participation","validation metrics and checkpoint selection","test metrics, class supports and confusion matrices","split/client/map fingerprints","data preprocessing","timing and communication sizes"],
            "secure_aggregation":False,"server_sees":"client ID, constant redacted count fields, and each client's separately clipped/noised update; global model and postprocessed update norms",
            "formal_claim":"no end-to-end DP claim; only the update transcript can satisfy the stated client-level bound under assumptions; validation/test and metadata are not protected"}}
    (OUT/"results.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding="utf-8")
    # Minimal public-facing report; detailed per-class values remain in the restricted JSON.
    lines = ["# E5 multi-seed DP utility validation", "",
             "Aggregate validation/test outputs are outside the DP accountant and are stored in this ACL-restricted folder.",
             "", "| Condition | Macro-F1 mean +/- sample SD | Balanced accuracy mean +/- sample SD | Accuracy mean +/- sample SD |",
             "|---|---:|---:|---:|"]
    for cond in CONDITIONS:
        s=summary[cond]; lines.append(f"| {cond} | {s['macro_f1']['mean']:.4f} ? {s['macro_f1']['sample_std']:.4f} | {s['balanced_accuracy']['mean']:.4f} ? {s['balanced_accuracy']['sample_std']:.4f} | {s['accuracy']['mean']:.4f} ? {s['accuracy']['sample_std']:.4f} |")
    lines += ["", "Secure aggregation yoktur; sunucu istemci ba??na ayr? DP g?ncellemeyi g?r?r. Multi-seed ??kt?s? yaln?zca utility de?erlendirmesidir; validation/test raporlar? i?in formal DP garantisi ileri s?r?lmez."]
    (OUT/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps({c:summary[c]["macro_f1"] for c in CONDITIONS},indent=2)); print(f"ELAPSED={payload['elapsed_sec']:.1f}s OUTPUT={OUT}")
if __name__=="__main__": main()
