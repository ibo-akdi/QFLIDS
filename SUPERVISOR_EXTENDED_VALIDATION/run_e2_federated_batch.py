"""Serial fail-closed E2 federated extension for the 15 predeclared new seeds."""
from __future__ import annotations
import ast, csv, hashlib, json, math, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (7, 11, 17, 23, 29, 31, 37, 43, 47, 53, 59, 61, 67, 71, 73)
ARMS = ("fed_sample", "fed_class_noise")
RUN_ROOT = ROOT / "results/supervisor_extended_validation/e2_federated_attempt01"
BATCH = ROOT / "results/supervisor_extended_validation/e2_federated_batch_attempt01"
DRIVER = ROOT / "SUPERVISOR_EXTENDED_VALIDATION/run_e2_extended_federated.py"

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()

def close(a,b): return math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-10)

def validate(seed):
    out=RUN_ROOT/f"seed{seed}_attempt01"
    m=json.loads((out/"run_manifest.json").read_text(encoding="utf-8"))
    res_path=out/"results.json"; doc=json.loads(res_path.read_text(encoding="utf-8"))
    if m.get("status")!="COMPLETED" or not m.get("legacy_cache_used") is False: raise RuntimeError("run manifest incomplete or legacy cache used")
    if sha(res_path)!=m.get("results_sha256"): raise RuntimeError("E2 result SHA-256 mismatch")
    if set(doc.get("aggregation_results",{}))!=set(ARMS): raise RuntimeError("Unexpected E2 arms")
    provenance=doc.get("shared_provenance",{})
    if [x.get("n_samples") for x in provenance.get("partition",[])] and sum(x["n_samples"] for x in provenance["partition"])!=600: raise RuntimeError("Client partition coverage differs from 600")
    shared=[]
    for arm in ARMS:
        d=doc["aggregation_results"][arm]
        if len(d.get("round_metrics",[]))!=5 or not d.get("selected_state_matches_final_test_state"): raise RuntimeError(f"Checkpoint/round validation failed: {arm}")
        if d.get("selected_model_state_hash")!=d.get("final_test_model_state_hash"): raise RuntimeError(f"Selected/test state mismatch: {arm}")
        cp=out/d["checkpoint_path"]
        if not cp.is_file() or sha(cp)!=d.get("checkpoint_sha256"): raise RuntimeError(f"Checkpoint SHA mismatch: {arm}")
        met=d["test_metrics"]; names=("benign","ddos","dos","mirai","recon","spoofing","web","bruteforce","malware")
        recalls=[float(met[f"per_class_recall_{n}"]) for n in names]
        f1s=[float(met[f"per_class_f1_{n}"]) for n in names]
        supports=[int(met[f"per_class_support_{n}"]) for n in names]
        if sum(supports)!=5000 or not close(sum(recalls)/9,met["balanced_accuracy"]) or not close(sum(f1s)/9,met["macro_f1"]):
            raise RuntimeError(f"Fixed-nine-class metric check failed: {arm}")
        if d.get("validation_selected_round") not in range(1,6): raise RuntimeError("Selected round out of range")
        child=json.loads((out/arm/"experiment_manifest.json").read_text(encoding="utf-8"))
        if child.get("completion_status")!="success" or child.get("resumed_from") is not None: raise RuntimeError("Child manifest not a fresh success")
        rows=list(csv.DictReader((out/arm/"round_metrics.csv").open(encoding="utf-8")))
        if len(rows)!=5: raise RuntimeError("Expected five round-metric rows")
        for row in rows:
            samples=ast.literal_eval(row["client_gradient_subsample_class_counts"])
            if len(samples)!=3 or any(int(x["n_gradient_samples"])!=64 for x in samples): raise RuntimeError("Actual per-client gradient subsample was not 64")
        shared.append((d.get("landmark_sha256"),d.get("nystrom_transform_sha256"),d.get("dataset_fingerprint_sha256"),
                       doc["shared_provenance"].get("initial_state_hash"),
                       [x.get("partition_sha256") for x in provenance.get("partition",[])]))
    if shared[0]!=shared[1]: raise RuntimeError("Aggregation arms do not share initialization/partition/kernel provenance")
    return {"seed":seed,"status":"COMPLETED","results_sha256":sha(res_path),
            "selected_rounds":{a:doc["aggregation_results"][a]["validation_selected_round"] for a in ARMS},
            "macro_f1":{a:doc["aggregation_results"][a]["test_metrics"]["macro_f1"] for a in ARMS},
            "balanced_accuracy":{a:doc["aggregation_results"][a]["test_metrics"]["balanced_accuracy"] for a in ARMS},
            "checkpoint_sha256":{a:doc["aggregation_results"][a]["checkpoint_sha256"] for a in ARMS},
            "partition_sizes":[x.get("n_samples") for x in provenance.get("partition",[])],
            "gradient_subsample_per_client_per_round":64}

def main():
    if BATCH.exists(): raise FileExistsError(f"Refusing existing E2 batch directory: {BATCH}")
    BATCH.mkdir(parents=True,exist_ok=False)
    path=BATCH/"batch_manifest.json"
    manifest={"status":"RUNNING","planned_new_seeds":list(SEEDS),"completed_seeds":[],"failed_seed":None,
              "not_run_seeds":[],"prior_completed_seed42_raw_off_clip_only_eps05":True}
    # Seed 7 already passed a standalone dry-run and one execution before this driver was added.
    manifest["completed_seeds"].append(validate(7))
    path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    for i,seed in enumerate(SEEDS):
        if seed==7: continue
        out=RUN_ROOT/f"seed{seed}_attempt01"
        if out.exists():
            manifest["status"]="FAILED"; manifest["failed_seed"]={"seed":seed,"reason":"unexpected existing output"}
            manifest["not_run_seeds"]=list(SEEDS[i+1:]); path.write_text(json.dumps(manifest,indent=2),encoding="utf-8"); return 2
        drylog=BATCH/f"seed{seed}_dry_run.log"
        with drylog.open("xb") as f: dry=subprocess.run([sys.executable,str(DRIVER),"--seed",str(seed),"--dry-run"],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=False)
        if dry.returncode!=0:
            manifest["status"]="FAILED"; manifest["failed_seed"]={"seed":seed,"stage":"dry-run","returncode":dry.returncode,"log":drylog.name}; manifest["not_run_seeds"]=list(SEEDS[i+1:]); path.write_text(json.dumps(manifest,indent=2),encoding="utf-8"); return 2
        exelog=BATCH/f"seed{seed}_execute.log"
        started=time.perf_counter()
        with exelog.open("xb") as f: execute=subprocess.run([sys.executable,str(DRIVER),"--seed",str(seed),"--execute"],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=False)
        if execute.returncode!=0:
            manifest["status"]="FAILED"; manifest["failed_seed"]={"seed":seed,"stage":"execute_or_verify","returncode":execute.returncode,"log":exelog.name}; manifest["not_run_seeds"]=list(SEEDS[i+1:]); path.write_text(json.dumps(manifest,indent=2),encoding="utf-8"); return 2
        try:
            row=validate(seed); row["elapsed_seconds"]=time.perf_counter()-started
        except Exception as exc:
            manifest["status"]="FAILED"; manifest["failed_seed"]={"seed":seed,"stage":"artifact_validation","error":f"{type(exc).__name__}: {exc}","log":exelog.name}; manifest["not_run_seeds"]=list(SEEDS[i+1:]); path.write_text(json.dumps(manifest,indent=2),encoding="utf-8"); return 2
        manifest["completed_seeds"].append(row); path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        print(f"COMPLETED E2 seed={seed}",flush=True)
    manifest["status"]="COMPLETED"; manifest["finished_unix"]=time.time(); path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("E2 EXTENDED FEDERATED MATRIX COMPLETED: 15 new seeds",flush=True); return 0

if __name__=="__main__": raise SystemExit(main())
