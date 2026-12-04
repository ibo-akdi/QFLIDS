"""Matched binary/multiclass and IID/Non-IID aggregation robustness study."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aggregation_robustness import (
    PARTITIONS, arrays_sha256, build_partition_indices, client_distribution,
    map_task_labels, verify_paired_artifacts,
)
from src.config import CATEGORIES, FederatedConfig
from src.data_pipeline import stratified_sample_indices
from src.federated_preprocessing import prepare_federated_preprocessor
from src import federation as federation_module
from src.federation import NISQNoiseConfig, run_federated_experiment
from src.noise_study import compute_depolarizing_kernel_matrix

SEEDS = (42, 123, 2026)
METHODS = (
    ("fedavg", "fed_sample", 0.0, 0.0),
    ("class_aware", "fed_class", 0.5, 0.0),
    ("noise_aware", "fed_noise", 0.0, 0.5),
    ("class_and_noise_aware", "fed_class_noise_aware", 0.5, 0.5),
)
SOURCE_DIR = ROOT / "results/academic_e1_rare_class_seed42_20261019/data"
PREVIOUS_FULL = ROOT / "results/extended_validation/homogeneous_vs_heterogeneous_noise/three_seed_full_support"


def expected_run_count(smoke: bool) -> int:
    """Return the number of task × partition × seed × method rows."""
    if smoke:
        return 2 * 2 * 1 * len(METHODS)
    return 2 * len(PARTITIONS) * len(SEEDS) * len(METHODS)


def _sha_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode("utf-8")).hexdigest()


def _load_arrays():
    path = SOURCE_DIR / "sampled_splits.npz"
    if not path.is_file():
        raise FileNotFoundError(f"preserved sampled split unavailable: {path}")
    z = np.load(path, allow_pickle=False)
    arrays = {"X_train": np.asarray(z["Xtr"], dtype=float),
              "y_train": np.asarray(z["ytr"], dtype=int),
              "X_val": np.asarray(z["Xv"], dtype=float),
              "y_val": np.asarray(z["yv"], dtype=int),
              "X_test": np.asarray(z["Xte"], dtype=float),
              "y_test": np.asarray(z["yte"], dtype=int)}
    stats_path = SOURCE_DIR / "dataset_stats.json"
    if not stats_path.is_file():
        stats_path = ROOT / "results/extended_validation/federated_preprocessing/pilot_manifest.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    names = stats.get("raw_dataset", {}).get("train", {}).get("feature_names")
    if not names:
        names = stats.get("source_split_manifest", {}).get("feature_names")
    if not names:
        names = [f"feature_{i}" for i in range(arrays["X_train"].shape[1])]
    if len(names) != arrays["X_train"].shape[1]:
        raise ValueError("feature names do not match archived train rows")
    return arrays, path, list(names)


def _select_eval(X, y, seed, smoke):
    if not smoke:
        return X.copy(), y.copy(), np.arange(len(y), dtype=int)
    idx = stratified_sample_indices(y, min(180, len(y)), seed=seed, min_per_class=20)
    return X[idx].copy(), y[idx].copy(), idx


def _class_metrics(metrics, names, key):
    return {name: metrics.get(f"per_class_{key}_{name.lower()}") for name in names}


def _cached_kernel(compute_fn):
    cache, stat = {}, {"hits": 0, "misses": 0, "stochastic_bypasses": 0}
    def wrapped(X1, X2=None, kernel_fn=None, n_qubits=4, noise_cfg=None,
                show_progress=True, desc="Kernel"):
        if kernel_fn is not None or (noise_cfg is not None and noise_cfg.n_shots):
            stat["stochastic_bypasses"] += 1
            return compute_fn(X1, X2, kernel_fn, n_qubits, noise_cfg, show_progress, desc)
        h = hashlib.sha256()
        for a in (np.asarray(X1), None if X2 is None else np.asarray(X2)):
            if a is None:
                h.update(b"symmetric")
            else:
                a = np.ascontiguousarray(a)
                h.update(a.dtype.str.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
        h.update(str(n_qubits).encode())
        if noise_cfg is not None:
            cfg = noise_cfg.to_dict(); cfg.pop("seed", None)
            h.update(json.dumps(cfg, sort_keys=True).encode())
        k = h.hexdigest()
        if k in cache:
            stat["hits"] += 1
            return cache[k].copy(), 0.0
        stat["misses"] += 1
        result = compute_fn(X1, X2, kernel_fn, n_qubits, noise_cfg, show_progress, desc)
        cache[k] = np.asarray(result[0], dtype=float).copy()
        return result
    return wrapped, stat


def _make_seed_context(arrays, names, task, partition, seed, smoke):
    ytr, task_names = map_task_labels(arrays["y_train"], CATEGORIES, task)
    yv, _ = map_task_labels(arrays["y_val"], CATEGORIES, task)
    yte, _ = map_task_labels(arrays["y_test"], CATEGORIES, task)
    indices, pinfo = build_partition_indices(
        arrays["X_train"], ytr, class_names=task_names,
        partition=partition, seed=seed, n_clients=3)
    client_raw = [(arrays["X_train"][ix], ytr[ix]) for ix in indices]
    preprocessor, stats, ranges = prepare_federated_preprocessor(
        [x for x, _ in client_raw], n_components=4,
        angle_range=(0.0, float(np.pi)), feature_names=names)
    clients = [(preprocessor.transform(x), y.copy()) for x, y in client_raw]
    Xtr = preprocessor.transform(arrays["X_train"])
    Xv, yv, val_ix = _select_eval(arrays["X_val"], yv, seed + 701, smoke)
    Xte, yte, test_ix = _select_eval(arrays["X_test"], yte, seed + 702, smoke)
    context = {
        "task": task, "class_names": task_names, "y_train": ytr,
        "y_val": yv, "y_test": yte, "X_train_enc": Xtr,
        "X_val_enc": preprocessor.transform(Xv),
        "X_test_enc": preprocessor.transform(Xte),
        "clients": clients, "indices": indices, "partition_info": pinfo,
        "preprocessor": preprocessor, "client_stats": stats,
        "client_ranges": ranges, "val_indices": val_ix, "test_indices": test_ix,
        "raw_hashes": {
            "train_sha256": arrays_sha256(arrays["X_train"], ytr),
            "validation_sha256": arrays_sha256(Xv, yv),
            "test_sha256": arrays_sha256(Xte, yte),
            "partition_sha256": _sha_json([x.tolist() for x in indices]),
            "preprocessing_sha256": preprocessor.state_sha256(),
        },
    }
    return context


def _reuse_multiclass_alpha1(context, seed, partition, smoke):
    """Reuse prior full-support matched alpha=1 multiclass/homogeneous rows."""
    if smoke or context["task"] != "multiclass" or partition != "dirichlet_1.0":
        return None
    raw = pd.read_csv(PREVIOUS_FULL / "raw_results.csv")
    selected = raw[(raw.seed == seed) & (raw.scenario == "homogeneous")]
    if len(selected) != len(METHODS) or set(selected.strategy) != {x[0] for x in METHODS}:
        raise ValueError(f"cannot reuse complete prior alpha=1 records for seed {seed}")
    seed_manifest = json.loads((PREVIOUS_FULL / f"seed_{seed}/seed_manifest.json").read_text(encoding="utf-8"))
    info = context["partition_info"]
    checks = {
        "train_fingerprint": arrays_sha256(context["X_train_enc"], context["y_train"]),
        "validation_fingerprint": arrays_sha256(context["X_val_enc"], context["y_val"]),
        "test_fingerprint": arrays_sha256(context["X_test_enc"], context["y_test"]),
        "partition_fingerprint": _sha_json(info["indices_by_client"]),
        "preprocessing_state_sha256": context["preprocessor"].state_sha256(),
    }
    # The previous runner fingerprints raw samples before encoding, so check its
    # label-independent partition/preprocessing identities directly from its manifest.
    expected = {"partition_fingerprint": seed_manifest["partition_fingerprint"],
                "preprocessing_state_sha256": seed_manifest["preprocessing_state_sha256"]}
    expected_actual = {"partition_fingerprint": checks["partition_fingerprint"],
                       "preprocessing_state_sha256": checks["preprocessing_state_sha256"]}
    if expected != expected_actual:
        raise ValueError(f"prior alpha=1 artifacts do not match current setup for seed {seed}: {expected} != {expected_actual}")
    if seed_manifest["data_sizes"] != {"train": 600, "validation": 1000, "test": 5000}:
        raise ValueError("prior alpha=1 run does not use full support")
    for row in selected.itertuples():
        if json.loads(row.client_depolarizing_rates) != [0.02, 0.02, 0.02]:
            raise ValueError("prior row is not homogeneous p=0.02")
        if row.completion_status != "success":
            raise ValueError("prior row is not successful")
    return selected


def _run_condition(context, output, seed, partition, smoke, cache_stats):
    task, classes = context["task"], context["class_names"]
    fit = {"n_clients": 3, "n_rounds": 1 if smoke else 5,
           "partition": partition, "seed": seed,
           "rank": 8 if smoke else 16,
           "kernel_subsample": 16 if smoke else 64,
           "optimizer": "SGD", "local_epochs": 1 if smoke else 3,
           "learning_rate": 0.20, "regularization": 0.20,
           "multiclass_strategy": "crammer_singer",
           "landmark_source": "synthetic", "C": 5.0,
           "noise_profile": [0.02, 0.02, 0.02],
           "preprocessing": "federated_statistics", "privacy_mode": "locality"}
    cond = output / f"task_{task}" / f"{partition}" / f"seed_{seed}"
    cond.mkdir(parents=True, exist_ok=True)
    (cond / "partition_manifest.json").write_text(json.dumps({
        "task": task, "partition": partition, "seed": seed,
        "alpha": PARTITIONS[partition], "clients": client_distribution(
            context["y_train"], context["indices"], classes),
        "forced_rebalance": context["partition_info"].get("forced_rebalance", []),
        "train_support": {k: int(v) for k, v in zip(classes, np.bincount(
            context["y_train"], minlength=len(classes)))},
        "validation_indices": context["val_indices"].tolist(),
        "test_indices": context["test_indices"].tolist(),
        "selection": "validation Macro-F1 only; test evaluated after selection",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    reuse = _reuse_multiclass_alpha1(context, seed, partition, smoke)
    rows = []
    if reuse is not None:
        (cond / "reuse_provenance.json").write_text(json.dumps({
            "source": str((PREVIOUS_FULL / "raw_results.csv").relative_to(ROOT)),
            "matched_condition": "multiclass, Dirichlet alpha=1.0, homogeneous p=.02",
            "reason": "reuse verified full-support condition; avoid rerunning prior completed work",
            "hash_checks": "partition and federated preprocessing hashes matched; prior manifests record same split/landmark/transform across methods",
        }, indent=2), encoding="utf-8")
        for old in reuse.to_dict("records"):
            old["source_run_manifest"] = old.get("run_manifest")
            old.update({"task": "multiclass", "partition": partition,
                        "alpha": 1.0, "noise_profile": "homogeneous_p_0.02",
                        "source_origin": "reused_verified_prior_full_run",
                        "completion_status": "success",
                        "class_support": old.get("test_support"),
                        "preprocessing_sha256": context["preprocessor"].state_sha256(),
                        "partition_sha256": context["raw_hashes"]["partition_sha256"]})
            rows.append(old)
        return rows

    profiles = [NISQNoiseConfig(
        p_depolarizing=.02, p_phase_damping=0., p_amplitude_damping=0.,
        p_readout_error=0., n_shots=0, seed=seed) for _ in range(3)]
    baseline_hash = dict(context["raw_hashes"])
    rows_for_hash = []
    for label, agg, class_exp, noise_exp in METHODS:
        run_dir = cond / label
        tic = time.perf_counter()
        cfg = FederatedConfig(
            n_clients=3, n_rounds=fit["n_rounds"],
            partition_type="iid" if partition == "iid" else "dirichlet",
            dirichlet_alpha=PARTITIONS[partition] or 1.0,
            aggregation=agg, optimizer="sgd", local_epochs=fit["local_epochs"],
            learning_rate=.20, regularization=.20,
            multiclass_strategy="crammer_singer", n_nystrom_landmarks=fit["rank"],
            kernel_subsample=fit["kernel_subsample"], landmark_source="synthetic",
            random_seed=seed)
        result = run_federated_experiment(
            client_datasets=context["clients"],
            X_train_enc=context["X_train_enc"], y_train=context["y_train"],
            X_val_enc=context["X_val_enc"], y_val=context["y_val"],
            X_test_enc=context["X_test_enc"], y_test=context["y_test"],
            class_names=classes, n_rounds=fit["n_rounds"], C=5.0,
            aggregation=agg, class_weight_exp=class_exp,
            noise_weight_exp=noise_exp, noise_configs=profiles,
            privacy_mode="locality", kernel_subsample=fit["kernel_subsample"],
            max_sv=fit["rank"], seed=seed, results_dir=str(run_dir),
            checkpoint_every=0, optimizer="sgd",
            local_epochs=fit["local_epochs"], learning_rate=.20,
            regularization=.20, multiclass_strategy="crammer_singer",
            landmark_source="synthetic", select_best_validation_checkpoint=True,
            federated_config=cfg)
        elapsed = time.perf_counter() - tic
        m = result["test_metrics"]
        manifest_path = run_dir / "experiment_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        row = {
            "seed": seed, "task": task, "partition": partition,
            "alpha": PARTITIONS[partition], "strategy": label,
            "accuracy": float(m["accuracy"]),
            "balanced_accuracy": float(m["balanced_accuracy"]),
            "macro_f1": float(m["macro_f1"]),
            "per_class_precision": json.dumps(_class_metrics(m, classes, "precision"), ensure_ascii=False),
            "per_class_recall": json.dumps(_class_metrics(m, classes, "recall"), ensure_ascii=False),
            "per_class_f1": json.dumps(_class_metrics(m, classes, "f1"), ensure_ascii=False),
            "class_support": json.dumps({c: int((context["y_test"] == i).sum()) for i,c in enumerate(classes)}, ensure_ascii=False),
            "confusion_matrix": json.dumps(m["confusion_matrix"]),
            "best_validation_macro_f1": float(result["best_validation_macro_f1"]),
            "best_validation_round": int(result["best_validation_round"]),
            "round_metrics": json.dumps(result["round_metrics"]),
            "aggregation_weights_by_round": json.dumps([x.get("aggregation_weights") for x in result["round_metrics"]]),
            "client_noise_quality_by_round": json.dumps([x.get("client_noise_quality_components") for x in result["round_metrics"]]),
            "runtime_sec": float(elapsed), "total_comm_bytes": int(result["total_comm_bytes"]),
            "dataset_fingerprint_sha256": manifest.get("dataset_fingerprint_sha256"),
            "landmark_sha256": manifest.get("landmark_sha256"),
            "nystrom_transform_sha256": manifest.get("nystrom_transform_sha256"),
            "preprocessing_sha256": context["preprocessor"].state_sha256(),
            "partition_sha256": baseline_hash["partition_sha256"],
            "source_origin": "new_run", "completion_status": manifest.get("completion_status"),
            "run_manifest": str(manifest_path.relative_to(output)),
        }
        this_hash = dict(baseline_hash)
        this_hash.update({"landmark_sha256": row["landmark_sha256"],
                          "nystrom_sha256": row["nystrom_transform_sha256"]})
        rows_for_hash.append(this_hash)
        row["config"] = json.dumps(fit, sort_keys=True)
        rows.append(row)
    for candidate in rows_for_hash[1:]:
        verify_paired_artifacts(rows_for_hash[0], candidate)
    return rows


def _summarize(rows, out, cache_stats):
    df = pd.DataFrame(rows)
    df.to_csv(out / "raw_results.csv", index=False)
    summary=[]
    for (task,part,method),g in df.groupby(["task","partition","strategy"],sort=False):
        r={"task":task,"partition":part,"strategy":method,"n_seed_labels":int(g.seed.nunique())}
        for metric in ("accuracy","balanced_accuracy","macro_f1","runtime_sec","total_comm_bytes"):
            v=pd.to_numeric(g[metric],errors="coerce").dropna().to_numpy()
            r[metric+"_mean"]=float(v.mean())
            r[metric+"_sample_sd"]=float(v.std(ddof=1)) if len(v)>1 else None
            if len(v)==3:
                half=4.302653*float(v.std(ddof=1))/np.sqrt(3)
                r[metric+"_ci95_t_low"]=float(v.mean()-half)
                r[metric+"_ci95_t_high"]=float(v.mean()+half)
        summary.append(r)
    pd.DataFrame(summary).to_csv(out/"summary.csv",index=False)
    paired=[]
    for (task,part,seed),g in df.groupby(["task","partition","seed"]):
        indexed=g.set_index("strategy")
        ref=indexed.loc["fedavg"]
        for method,_,_,_ in METHODS[1:]:
            c=indexed.loc[method]
            paired.append({"task":task,"partition":part,"seed":seed,"comparison":method+" - fedavg",
                "macro_f1_difference":float(c.macro_f1-ref.macro_f1),
                "balanced_accuracy_difference":float(c.balanced_accuracy-ref.balanced_accuracy)})
    pdf=pd.DataFrame(paired); pdf.to_csv(out/"paired_differences.csv",index=False)
    pe=[]
    for (task,part,comparison),g in pdf.groupby(["task","partition","comparison"],sort=False):
        r={"task":task,"partition":part,"comparison":comparison,"n_seed_pairs":int(g.seed.nunique()),
           "interval":"two-sided Student-t, df=2; descriptive only"}
        for m in ("macro_f1_difference","balanced_accuracy_difference"):
            v=g[m].to_numpy(float); mean=float(v.mean()); sd=float(v.std(ddof=1))
            half=4.302653*sd/np.sqrt(3)
            r[m+"_mean"]=mean;r[m+"_sample_sd"]=sd;r[m+"_ci95_low"]=mean-half;r[m+"_ci95_high"]=mean+half
        pe.append(r)
    pd.DataFrame(pe).to_csv(out/"paired_effect_summary.csv",index=False)
    classes=[]
    for (task,part,method),g in df.groupby(["task","partition","strategy"],sort=False):
        for metric in ("per_class_precision","per_class_recall","per_class_f1"):
            objs=[json.loads(x) for x in g[metric]]
            for name in objs[0]:
                vals=np.array([obj[name] for obj in objs],float)
                classes.append({"task":task,"partition":part,"strategy":method,
                    "class":name,"metric":metric.replace("per_class_",""),
                    "support":json.loads(g.iloc[0].get("class_support", g.iloc[0].get("test_support")))[name],
                    "mean":float(vals.mean()),"sample_sd":float(vals.std(ddof=1)) if len(vals)>1 else None})
    pd.DataFrame(classes).to_csv(out/"per_class_summary.csv",index=False)
    (out/"execution_status.json").write_text(json.dumps({
        "status":"success" if len(df)==96 and (df.completion_status=="success").all() else "partial",
        "completed_rows":int(len(df)),"expected_rows":96,"kernel_cache":cache_stats,
        "reused_prior_rows":int((df.source_origin!="new_run").sum()),
        "completed_at_epoch":time.time()},indent=2),encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--full",action="store_true")
    ap.add_argument("--output",default="results/extended_validation/aggregation_robustness")
    ap.add_argument("--tag",default="")
    args=ap.parse_args()
    base=(ROOT/args.output).resolve()
    out=base/("smoke_seed42" if args.smoke else "three_seed_full_support")
    if args.tag: out=out.with_name(out.name+"_"+args.tag)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f"refusing to overwrite {out}")
    out.mkdir(parents=True,exist_ok=True)
    arrays,source,names=_load_arrays()
    (out/"run_manifest.json").write_text(json.dumps({
        "status":"running","source_artifact":str(source.relative_to(ROOT)),
        "source_csv_available":False,"seeds":[42] if args.smoke else list(SEEDS),
        "tasks":["binary","multiclass"],"partitions":list(PARTITIONS),
        "methods":[m[0] for m in METHODS],
        "fixed_noise":"homogeneous depolarizing p=.02 per client; other channels/shots off",
        "full_protocol":{"train":600,"validation":1000,"test":5000,
            "clients":3,"rank":16,"kernel_subsample":64,"rounds":5,
            "optimizer":"SGD Crammer-Singer squared hinge","local_epochs":3,
            "learning_rate":.2,"regularization":.2,"preprocessing":"federated_statistics"},
        "smoke_protocol":{"validation_test_rows":180,"rank":8,"kernel_subsample":16,
            "rounds":1,"local_epochs":1} if args.smoke else None,
        "selection":"validation Macro-F1 only; test after selection",
        "execution_scope":"single-process simulator; no real edge/network/QPU",
    },indent=2),encoding="utf-8")
    original=federation_module.compute_kernel_matrix
    def simulator(X1,X2=None,kernel_fn=None,n_qubits=4,noise_cfg=None,show_progress=True,desc="Kernel"):
        if (kernel_fn is None and noise_cfg is not None and noise_cfg.p_depolarizing>0
            and noise_cfg.p_phase_damping==noise_cfg.p_amplitude_damping==noise_cfg.p_readout_error==0
            and noise_cfg.n_shots==0 and n_qubits==4):
            return compute_depolarizing_kernel_matrix(X1,X2,noise_cfg,chunk_size=128)
        return original(X1,X2,kernel_fn,n_qubits,noise_cfg,show_progress,desc)
    cached,cache_stats=_cached_kernel(simulator)
    federation_module.compute_kernel_matrix=cached
    all_rows=[]
    try:
        seeds=[42] if args.smoke else list(SEEDS)
        partitions=["iid","dirichlet_0.1"] if args.smoke else list(PARTITIONS)
        for task in ("binary","multiclass"):
            for part in partitions:
                for seed in seeds:
                    ctx=_make_seed_context(arrays,names,task,part,seed,args.smoke)
                    all_rows.extend(_run_condition(ctx,out,seed,part,args.smoke,cache_stats))
        if args.smoke:
            # Smoke output is deliberately not shaped like the 96-row full matrix.
            pd.DataFrame(all_rows).to_csv(out/"raw_results.csv",index=False)
            status={"status":"success","completed_rows":len(all_rows),
                    "kernel_cache":cache_stats,"smoke_only":True}
            (out/"execution_status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
        else:
            _summarize(all_rows,out,cache_stats)
    except Exception as exc:
        p=out/"execution_status.json"
        current=json.loads(p.read_text(encoding="utf-8"))
        current.update({"status":"failed","error":repr(exc),"completed_rows":len(all_rows),
                        "kernel_cache":cache_stats})
        p.write_text(json.dumps(current,indent=2),encoding="utf-8")
        raise
    finally:
        federation_module.compute_kernel_matrix=original
    (out/"run_manifest.json").write_text(json.dumps({
        "status":"success" if len(all_rows)==expected_run_count(args.smoke) else "partial",
        "completed_rows":len(all_rows),"source_artifact":str(source.relative_to(ROOT)),
        "seeds":[42] if args.smoke else list(SEEDS),"tasks":["binary","multiclass"],
        "partitions":partitions,"methods":[m[0] for m in METHODS],
        "homogeneous_depolarizing_p":.02,"cache":cache_stats,
        "source_csv_available":False,"checkpoint_selection":"validation Macro-F1",
    },indent=2),encoding="utf-8")
    print(pd.DataFrame(all_rows)[["task","partition","seed","strategy","macro_f1","completion_status"]].to_string(index=False))


if __name__=="__main__": main()
