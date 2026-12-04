"""E5 secure-RNG DP mechanism audit; writes a new, non-overwriting result folder."""
from __future__ import annotations
import copy, hashlib, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import yaml
from src.config import load_config
from src.federation import FedQKSVMClient, FedQKSVMServer
from src.metrics import evaluate_confusion_matrix
from src.quantum_kernel import compute_kernel_matrix

CONFIG = ROOT / "configs" / "academic_rare_class.yaml"
SOURCE = ROOT / "results" / "e4_aggregation_multiseed_seed42_123_2026_20261020" / "seed_42"
OUT = ROOT / "results" / "e5_dp_security_audit_seed42_alpha1_20261021"
EPSILONS = (0.5, 1.0, 2.0, 5.0)
DELTA, CLIP, SEED = 1e-5, 1.0, 42

def digest(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(); h.update(str(a.shape).encode()); h.update(a.dtype.str.encode()); h.update(a.tobytes())
    return h.hexdigest()

def split_digest(x, y):
    return hashlib.sha256(
        np.ascontiguousarray(np.column_stack([x, y])).view(np.uint8)
    ).hexdigest()

def shards(y, n, seed):
    rng = np.random.default_rng(seed); rows = [[] for _ in range(n)]
    for cls in np.unique(y):
        ids = np.flatnonzero(y == cls); rng.shuffle(ids)
        for i, part in enumerate(np.array_split(ids, n)): rows[i].extend(part.tolist())
    for row in rows: rng.shuffle(row)
    return [np.asarray(row, dtype=int) for row in rows]

def metrics(phi, y, parts, state, names, split):
    cm = np.zeros((len(names), len(names)), dtype=np.int64)
    for ids in parts:
        pred = np.argmax(phi[ids] @ state.global_coefficients + state.global_bias[None, :], axis=1)
        np.add.at(cm, (y[ids], pred), 1)
    m = evaluate_confusion_matrix(cm, class_names=names, task="multiclass", model_name="Fed-QKSVM-Nystrom",
        experiment_name=f"E5-secure-{split}", seed=SEED, n_train=600, n_test=int(cm.sum()), print_report=False)
    pc = {}
    for i, name in enumerate(names):
        support, predicted, tp = int(cm[i].sum()), int(cm[:, i].sum()), int(cm[i, i])
        precision = tp / predicted if predicted else 0.0; recall = tp / support if support else 0.0
        pc[name] = {"precision": precision, "recall": recall,
                    "f1": 2*precision*recall/(precision+recall) if precision+recall else 0.0,
                    "support": support, "predicted_count": predicted}
    return {"accuracy": float(m.accuracy), "balanced_accuracy": float(m.balanced_accuracy),
            "macro_f1": float(m.macro_f1), "confusion_matrix": cm.tolist(), "per_class": pc,
            "predicted_class_count": {name: int(cm[:, i].sum()) for i, name in enumerate(names)}}

def main():
    if OUT.exists(): raise FileExistsError(f"Refusing to overwrite {OUT}")
    load_config(str(CONFIG)); cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert [cfg["data"][k] for k in ("n_train_quantum", "n_val_quantum", "n_test_quantum")] == [600,1000,5000]
    z = np.load(SOURCE / "fixed_splits_and_map.npz", allow_pickle=True)
    Xtr, Xv, Xte = z["Ztr"], z["Zv"], z["Zte"]; ytr, yv, yte = z["ytr"], z["yv"], z["yte"]
    names = z["names"].tolist(); landmarks, transform = z["landmarks"], z["transform"]
    assert (len(ytr),len(yv),len(yte),len(names)) == (600,1000,5000,9)
    old_manifest = json.loads((SOURCE / "seed_manifest.json").read_text(encoding="utf-8"))
    split_hashes = {"train": split_digest(z["Xtr"],ytr), "validation":split_digest(z["Xv"],yv), "test":split_digest(z["Xte"],yte)}
    assert split_hashes == old_manifest["split_hashes"]
    pdoc = json.loads((SOURCE / "client_partitions.json").read_text(encoding="utf-8"))["1.0"]
    client_ids = [np.asarray(ids,dtype=int) for ids in pdoc["train_indices_by_client"]]
    assert pdoc["same_rows_and_map_across_methods"] and len(client_ids)==3 and sum(map(len,client_ids))==600
    assert digest(landmarks)==old_manifest["landmarks_sha256"] and digest(transform)==old_manifest["transform_sha256"]
    # Train and validation map use only the archived, pre-test fixed transform.
    Ktr,_=compute_kernel_matrix(Xtr,landmarks,show_progress=False,desc="security audit train map"); Phitr=Ktr@transform
    Kv,_=compute_kernel_matrix(Xv,landmarks,show_progress=False,desc="security audit validation map"); Phiv=Kv@transform
    vparts=shards(yv,3,SEED+71)
    conditions=[("A_clip_off_noise_off",False,None),("B_clip_on_noise_off",True,None)]+[(f"{letter}_epsilon_{e:g}",True,e) for letter,e in zip("CDEF",EPSILONS)]
    out={}; chosen={}; all_rounds={}; started=time.perf_counter()
    for label,clip_on,eps in conditions:
        dp=eps is not None; server=FedQKSVMServer(n_clients=3,n_qubits=4,C=5.0,aggregation="uniform",class_weight_exp=.5,noise_weight_exp=.5,max_sv=16,seed=SEED)
        state=server.initialize(None,None,n_classes=9,landmark_source="synthetic",angle_min=0.0,angle_max=float(np.pi))
        assert np.array_equal(state.support_vectors,landmarks) and np.array_equal(state.nystrom_transform,transform)
        clients=[]
        for k,ids in enumerate(client_ids):
            c=FedQKSVMClient(client_id=k,X_local_enc=Xtr[ids],y_local=ytr[ids],n_qubits=4,C=5.0,kernel_subsample=64,
                privacy_mode="dp" if dp else ("clip" if clip_on else "locality"),dp_epsilon=float(eps) if dp else float("inf"),
                dp_delta=DELTA,dp_clip_norm=CLIP,dp_rounds=5,dp_randomness_mode="secure" if dp else None,
                class_names=names,seed=SEED+k,optimizer="sgd",local_epochs=3,learning_rate=.20,regularization=.20,
                multiclass_strategy="crammer_singer",X_validation_local=Xv[vparts[k]],y_validation_local=yv[vparts[k]])
            c._cached_phi_local=Phitr[ids[c._idx_sub]].copy(); clients.append(c)
        candidates=[]; rounds=[]; train_start=time.perf_counter()
        for r in range(1,6):
            contributions=[c.local_round(server.global_state,r) for c in clients]
            ns=server.aggregate(contributions,r); state=ns[0]; rm=ns[1]
            if not np.allclose(rm["aggregation_weights"],[1/3]*3): raise AssertionError("aggregation ceased to be uniform")
            val=metrics(Phiv,yv,vparts,state,names,"validation")
            rec={"round":r,"validation":val,"postmechanism_update_norms":rm["client_update_norms"],
                 "model_delta_norm":rm["model_delta_norm"],"aggregation_weights":rm["aggregation_weights"],
                 "round_upload_bytes":rm["round_upload_bytes"],"round_download_bytes":rm["round_download_bytes"],
                 "round_time_sec":rm["round_time_sec"]}
            if dp:
                # Public mechanism parameters only. Never read or export client pre-clip norms, noise values, or seeds.
                d=clients[0]._last_dp_diagnostics
                rec["mechanism"]={k:d[k] for k in ("randomness_mode","per_round_epsilon","per_round_delta","l2_sensitivity","noise_std")}
                if any(c._last_dp_diagnostics.keys() & {"preclip_norm","noise_seed","realized_noise_norm"} for c in clients):
                    raise AssertionError("secure DP diagnostics unexpectedly contain private values")
            rounds.append(rec); candidates.append((val["macro_f1"],r,copy.deepcopy(state)))
        _,selected,state=max(candidates,key=lambda x:(x[0],-x[1]))
        chosen[label]=state; all_rounds[label]=rounds
        out[label]={"epsilon":eps,"delta":DELTA if dp else None,"selected_round":selected,
            "selected_validation":next(x["validation"] for x in rounds if x["round"]==selected),
            "validation_macro_f1_by_round":[x["validation"]["macro_f1"] for x in rounds],
            "rounds":rounds,"training_wall_sec":time.perf_counter()-train_start,
            "communication_bytes":{"upload":server.cumulative_upload_bytes,"download":server.cumulative_download_bytes,
                                    "total":server.cumulative_upload_bytes+server.cumulative_download_bytes},
            "aggregation":"uniform_equal_client_weights"}
    # Test features and labels are first touched only after all validation selections are frozen.
    Kte,_=compute_kernel_matrix(Xte,landmarks,show_progress=False,desc="security audit test after checkpoint selection"); Phite=Kte@transform
    tparts=shards(yte,3,SEED+97)
    for label,_,_ in conditions: out[label]["test"]=metrics(Phite,yte,tparts,chosen[label],names,"test")
    OUT.mkdir(parents=True)
    payload={"experiment":"E5 secure RNG DP mechanism audit","seed":SEED,"alpha":1.0,"sizes":{"train":600,"validation":1000,"test":5000},
        "rank":16,"kernel_subsample":64,"learning_rate":.20,"local_epochs":3,"rounds":5,"clients":3,
        "same_archived_splits_and_nystrom_map":True,"split_hashes":split_hashes,
        "same_archived_client_partition_as_e4":True,"landmark_sha256":digest(landmarks),"transform_sha256":digest(transform),
        "aggregation":"uniform","conditions":out,"elapsed_sec":time.perf_counter()-started,
        "privacy_scope":{"unit":"one fixed participating client's complete local dataset; replacement adjacency",
          "protected_release":"joint coefficient+bias client model delta clipped to L2=1 then analytic Gaussian mechanism",
          "sensitivity":2.0,"composition":"basic; epsilon/5 and delta/5 per round for each client, five sequential releases; all 3 clients participate every round; no sampling amplification",
          "formal_scope":"only the five-update transcript for a fixed client under stated adjacency, trusted client-side clipping and secure noise, and correct accounting; not end-to-end application DP",
          "out_of_scope":["client identity/participation metadata","validation confusion matrices, scores, checkpoint choice and any validation-based adaptive decisions","test confusion matrices, class supports, metrics and prediction counts","split and landmark/transform fingerprints","training data preprocessing/feature encoders unless public or separately protected","landmark creation if derived from private data; this run uses archived synthetic landmarks","timing, communication sizes, software/runtime metadata","logs or artifacts from prior diagnostic runs"],
          "noise_seed_or_samples_written":False,"preclip_norms_written_or_uploaded":False},
        "reference_check":{"previous_dp_off_uniform_macro_f1":.19878146865173496,"current_dp_off_macro_f1":out["A_clip_off_noise_off"]["test"]["macro_f1"],
                           "within_1e_12":abs(out["A_clip_off_noise_off"]["test"]["macro_f1"]-.19878146865173496)<1e-12}}
    (OUT/"results.json").write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding="utf-8")
    (OUT/"README.md").write_text("# E5 secure DP audit\n\nThis directory contains new seed-42 results only. It does not overwrite prior E1?E5 artifacts. Validation is outside the update-only DP accounting and was used for checkpoint selection; test metrics are also outside the accounting. Restrict access to this directory if validation/test confidentiality is required. No DP noise seed/sample or pre-clipping update norm is stored.\n",encoding="utf-8")
    print(json.dumps({k:{"test_accuracy":v["test"]["accuracy"],"test_balanced_accuracy":v["test"]["balanced_accuracy"],"test_macro_f1":v["test"]["macro_f1"],"selected_round":v["selected_round"],"training_wall_sec":v["training_wall_sec"]} for k,v in out.items()},indent=2))
    print(f"OUTPUT={OUT}")
if __name__=="__main__": main()
