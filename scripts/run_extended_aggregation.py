"""Paired extended aggregation study with simulated heterogeneous noise.

This script is a single-process software simulation. Every strategy within a
seed reuses the same sampled split, client row indices, per-client noise
profiles, synthetic Nyström landmarks, and optimizer settings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml

from src.config import load_config
from src.data_pipeline import (
    build_quantum_dataset, dirichlet_partition, stratified_sample_indices,
)
from src import federation as federation_module
from src.federation import NISQNoiseConfig, run_federated_experiment

def _data_paths() -> tuple[Path, Path, Path]:
    for root in (ROOT.parent / "CICIOT23", ROOT.parent.parent / "CICIOT23"):
        paths = (root / "train" / "train.csv",
                 root / "validation" / "validation.csv",
                 root / "test" / "test.csv")
        if all(path.is_file() for path in paths):
            return paths
    raise FileNotFoundError("CICIoT2023 train/validation/test CSVs not found")


def _hash_rows(X: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    for value in (X, y):
        array = np.ascontiguousarray(value)
        h.update(array.dtype.str.encode())
        h.update(str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def _make_deterministic_kernel_cache(compute_fn):
    """Return an exact-call cache; stochastic finite-shot calls bypass it."""
    cache = {}
    stats = {"hits": 0, "misses": 0, "bypasses_stochastic": 0}

    def cached(X1, X2=None, kernel_fn=None, n_qubits=4,
               noise_cfg=None, show_progress=True, desc="Kernel"):
        if kernel_fn is not None or (noise_cfg is not None and int(noise_cfg.n_shots) > 0):
            stats["bypasses_stochastic"] += 1
            return compute_fn(X1, X2, kernel_fn, n_qubits, noise_cfg,
                              show_progress, desc)
        digest = hashlib.sha256()
        for array in (np.asarray(X1), None if X2 is None else np.asarray(X2)):
            if array is None:
                digest.update(b"symmetric")
            else:
                arr = np.ascontiguousarray(array)
                digest.update(arr.dtype.str.encode())
                digest.update(str(arr.shape).encode())
                digest.update(arr.tobytes())
        digest.update(str(n_qubits).encode())
        if noise_cfg is not None:
            digest.update(json.dumps({
                key: value for key, value in asdict(noise_cfg).items()
                if key != "seed"
            }, sort_keys=True).encode())
        key = digest.hexdigest()
        if key in cache:
            stats["hits"] += 1
            return cache[key].copy(), 0.0
        stats["misses"] += 1
        matrix, elapsed = compute_fn(X1, X2, kernel_fn, n_qubits,
                                     noise_cfg, show_progress, desc)
        cache[key] = np.asarray(matrix, dtype=float).copy()
        return matrix, elapsed

    return cached, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/academic_rare_class.yaml")
    parser.add_argument("--protocol-config", default=(
        "configs/extended_validation/aggregation_protocol.yaml"
    ))
    parser.add_argument("--profile-config", default=(
        "configs/extended_validation/nisq_and_heterogeneous_noise.yaml"
    ))
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--results-dir", required=True)
    args = parser.parse_args()
    output = Path(args.results_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    execution_status = output / "execution_status.json"
    execution_status.write_text(json.dumps({
        "status": "running", "started_at_epoch": time.time(),
        "script": Path(__file__).name,
    }, indent=2), encoding="utf-8")
    protocol = yaml.safe_load(
        Path(args.protocol_config).read_text(encoding="utf-8")
    )
    seeds = args.seeds or [int(value) for value in protocol["seeds"]]
    protocol_fed = protocol["federation"]
    strategy_specs = [
        (str(item["name"]), float(item.get("class_weight_exp", 0.0)),
         float(item.get("noise_weight_exp", 0.0)))
        for item in protocol["strategies"]
    ]
    profile_cfg = yaml.safe_load(Path(args.profile_config).read_text(encoding="utf-8"))
    train_path, val_path, test_path = _data_paths()
    all_rows = []
    seed_manifests = []
    # These four aggregation methods use the same deterministic per-client
    # analytic noise profiles (n_shots=0), partitions, and landmarks. Cache only
    # exact repeated kernel calls across strategy runs; never cache finite-shot
    # draws, which are stochastic. This changes runtime, not model inputs.
    original_compute_kernel_matrix = federation_module.compute_kernel_matrix
    _cached_kernel, kernel_cache_stats = _make_deterministic_kernel_cache(
        original_compute_kernel_matrix
    )
    federation_module.compute_kernel_matrix = _cached_kernel

    for seed in seeds:
        cfg = load_config(args.config)
        cfg.data.train_csv, cfg.data.val_csv, cfg.data.test_csv = map(
            str, (train_path, val_path, test_path)
        )
        cfg.data.random_seed = int(seed)
        cfg.data.n_train_quantum = int(protocol["sampling"]["train"])
        cfg.data.n_val_quantum = int(protocol["sampling"]["validation"])
        cfg.data.n_test_quantum = int(protocol["sampling"]["test"])
        cfg.federated.n_clients = int(protocol_fed["n_clients"])
        cfg.federated.n_rounds = int(protocol_fed["rounds"])
        cfg.federated.n_nystrom_landmarks = int(protocol_fed["nystrom_rank"])
        cfg.federated.kernel_subsample = int(protocol_fed["kernel_subsample"])
        cfg.federated.learning_rate = float(protocol_fed["learning_rate"])
        cfg.federated.local_epochs = int(protocol_fed["local_epochs"])
        cfg.federated.regularization = float(protocol_fed["regularization"])
        cfg.federated.multiclass_strategy = str(protocol_fed["multiclass_strategy"])
        cfg.federated.dirichlet_alpha = float(protocol_fed["alpha"])
        cfg.federated.partition_type = str(protocol_fed["partition"])
        cfg.federated.landmark_source = str(protocol_fed["landmark_source"])
        cfg.quantum.noise_enabled = False
        cfg.privacy.mode = "locality"
        seed_dir = output / f"seed_{seed}"
        seed_dir.mkdir()
        (seed_dir / "config_snapshot.yaml").write_text(
            yaml.safe_dump(asdict(cfg), sort_keys=False), encoding="utf-8"
        )
        dataset = build_quantum_dataset(
            cfg.data, seed=seed, results_dir=str(seed_dir / "dataset"),
            preprocessor_save_path=str(seed_dir / "preprocessor.pkl"),
        )
        evaluation_n = int(protocol.get("evaluation_subsample_per_split", 180))
        evaluation_floor = int(protocol.get("evaluation_min_per_class", 20))
        val_idx = stratified_sample_indices(
            dataset["y_val"], evaluation_n, seed=seed + 701,
            min_per_class=evaluation_floor,
        )
        test_idx = stratified_sample_indices(
            dataset["y_test"], evaluation_n, seed=seed + 702,
            min_per_class=evaluation_floor,
        )
        X_val_eval = dataset["X_val_enc"][val_idx]
        y_val_eval = dataset["y_val"][val_idx]
        X_test_eval = dataset["X_test_enc"][test_idx]
        y_test_eval = dataset["y_test"][test_idx]
        (seed_dir / "evaluation_subsample.json").write_text(json.dumps({
            "validation_indices_in_sampled_split": val_idx.tolist(),
            "test_indices_in_sampled_split": test_idx.tolist(),
            "validation_digest": _hash_rows(X_val_eval, y_val_eval),
            "test_digest": _hash_rows(X_test_eval, y_test_eval),
            "validation_support": {
                name: int(np.sum(y_val_eval == i))
                for i, name in enumerate(dataset["class_names"])
            },
            "test_support": {
                name: int(np.sum(y_test_eval == i))
                for i, name in enumerate(dataset["class_names"])
            },
            "note": "same fixed stratified subsets for all strategies; utility metrics are pilot diagnostics, not full-test estimates",
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        clients, partition = dirichlet_partition(
            dataset["X_train_enc"], dataset["y_train"],
            n_clients=protocol_fed["n_clients"],
            alpha=protocol_fed["alpha"], seed=seed,
            class_names=dataset["class_names"],
        )
        (seed_dir / "partition.json").write_text(
            json.dumps(partition, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        profiles = [NISQNoiseConfig(
            **{key: value for key, value in profile_cfg["client_noise_profiles"][name].items()},
            seed=seed + client_id,
        ) for client_id, name in enumerate(("low", "medium", "high"))]

        seed_rows = []
        for strategy, class_exp, noise_exp in strategy_specs:
            run_dir = seed_dir / strategy
            started = time.perf_counter()
            try:
                result = run_federated_experiment(
                    client_datasets=clients,
                    X_train_enc=dataset["X_train_enc"], y_train=dataset["y_train"],
                    X_val_enc=X_val_eval, y_val=y_val_eval,
                    X_test_enc=X_test_eval, y_test=y_test_eval,
                    class_names=dataset["class_names"],
                    n_rounds=protocol_fed["rounds"], C=cfg.svm.C,
                    aggregation=strategy, class_weight_exp=class_exp,
                    noise_weight_exp=noise_exp, noise_configs=profiles,
                    privacy_mode=str(protocol_fed["privacy_mode"]),
                    kernel_subsample=protocol_fed["kernel_subsample"],
                    max_sv=protocol_fed["nystrom_rank"],
                    landmark_source=str(protocol_fed["landmark_source"]), seed=seed,
                    optimizer=str(protocol_fed["optimizer"]),
                    local_epochs=protocol_fed["local_epochs"],
                    learning_rate=protocol_fed["learning_rate"],
                    regularization=protocol_fed["regularization"],
                    multiclass_strategy=str(protocol_fed["multiclass_strategy"]),
                    angle_min=cfg.data.angle_range_min,
                    angle_max=cfg.data.angle_range_max,
                    select_best_validation_checkpoint=True,
                    federated_config=cfg.federated, results_dir=str(run_dir),
                )
            except Exception as exc:
                execution_status.write_text(json.dumps({
                    "status": "failed", "seed": int(seed),
                    "strategy": strategy, "error": repr(exc),
                    "kernel_cache": kernel_cache_stats,
                }, indent=2), encoding="utf-8")
                raise
            elapsed = time.perf_counter() - started
            manifest = json.loads((run_dir / "experiment_manifest.json").read_text(
                encoding="utf-8"
            ))
            row = {
                "seed": int(seed), "strategy": strategy,
                "accuracy": result["test_metrics"].get("accuracy"),
                "balanced_accuracy": result["test_metrics"].get("balanced_accuracy"),
                "macro_f1": result["final_global_macro_f1"],
                "best_validation_round": result["best_validation_round"],
                "best_validation_macro_f1": result["best_validation_macro_f1"],
                "total_comm_bytes": result["total_comm_bytes"],
                "runtime_sec": float(elapsed),
                "landmark_sha256": manifest["landmark_sha256"],
                "nystrom_transform_sha256": manifest.get(
                    "nystrom_transform_sha256"
                ),
                "dataset_fingerprint_sha256": manifest["dataset_fingerprint_sha256"],
                "client_rows_sha256": _hash_rows(
                    np.concatenate([client[0] for client in clients]),
                    np.concatenate([client[1] for client in clients]),
                ),
                "status": manifest["completion_status"],
                "kernel_cache_hits_so_far": kernel_cache_stats["hits"],
            }
            if result.get("best_validation_round") is None:
                raise RuntimeError(
                    f"{strategy} did not select a validation checkpoint for seed {seed}"
                )
            seed_rows.append(row)
            all_rows.append(row)

        if len({r["landmark_sha256"] for r in seed_rows}) != 1:
            raise RuntimeError(f"Landmark source changed across strategies for seed {seed}")
        if len({r["nystrom_transform_sha256"] for r in seed_rows}) != 1:
            raise RuntimeError(f"Nyström transform changed across strategies for seed {seed}")
        if len({r["client_rows_sha256"] for r in seed_rows}) != 1:
            raise RuntimeError(f"Client training rows changed across strategies for seed {seed}")
        if len({r["dataset_fingerprint_sha256"] for r in seed_rows}) != 1:
            raise RuntimeError(f"Dataset fingerprint changed across strategies for seed {seed}")
        seed_manifests.append({
            "seed": int(seed), "split_hash": _hash_rows(
                dataset["X_train_enc"], dataset["y_train"]
            ),
            "client_indices": partition["indices_by_client"],
            "landmark_sha256": seed_rows[0]["landmark_sha256"],
            "nystrom_transform_sha256": seed_rows[0]["nystrom_transform_sha256"],
            "strategies": [r["strategy"] for r in seed_rows],
            "kernel_cache": dict(kernel_cache_stats),
        })

    raw = pd.DataFrame(all_rows)
    raw.to_csv(output / "raw_results.csv", index=False)
    numeric = [
        "accuracy", "balanced_accuracy", "macro_f1", "total_comm_bytes",
        "runtime_sec",
    ]
    summary_rows = []
    for strategy, group in raw.groupby("strategy", sort=False):
        row = {"strategy": strategy, "n_seeds": int(group["seed"].nunique())}
        for metric in numeric:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{metric}_sample_sd"] = (
                float(values.std(ddof=1)) if len(values) > 1 else np.nan
            )
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(output / "summary.csv", index=False)
    wide = raw.pivot(index="seed", columns="strategy", values=[
        "balanced_accuracy", "macro_f1"
    ])
    paired_rows = []
    for strategy, _, _ in strategy_specs[1:]:
        for seed in wide.index:
            paired_rows.append({
                "seed": int(seed), "comparison": f"{strategy} - fed_sample",
                "balanced_accuracy_difference": float(
                    wide.loc[seed, ("balanced_accuracy", strategy)]
                    - wide.loc[seed, ("balanced_accuracy", "fed_sample")]
                ),
                "macro_f1_difference": float(
                    wide.loc[seed, ("macro_f1", strategy)]
                    - wide.loc[seed, ("macro_f1", "fed_sample")]
                ),
            })
    pd.DataFrame(paired_rows).to_csv(output / "paired_differences.csv", index=False)
    manifest = {
        "experiment": "four-way paired aggregation with heterogeneous simulated quantum noise",
        "base_config": str(Path(args.config).resolve()),
        "protocol_config": str(Path(args.protocol_config).resolve()),
        "profile_config": str(Path(args.profile_config).resolve()),
        "seeds": [int(value) for value in seeds],
        "sizes": "academic rare-class sampling protocol from config",
        "evaluation_subsample_per_split": int(protocol.get("evaluation_subsample_per_split", 180)),
        "evaluation_min_per_class": int(protocol.get("evaluation_min_per_class", 20)),
        "protocol": protocol,
        "client_count": protocol_fed["n_clients"],
        "dirichlet_alpha": protocol_fed["alpha"],
        "rank": protocol_fed["nystrom_rank"],
        "kernel_subsample": protocol_fed["kernel_subsample"],
        "learning_rate": protocol_fed["learning_rate"],
        "local_epochs": protocol_fed["local_epochs"],
        "rounds": protocol_fed["rounds"],
        "regularization": protocol_fed["regularization"],
        "optimizer": "SGD/Crammer-Singer squared hinge",
        "noise_profiles": profile_cfg["client_noise_profiles"],
        "strategies": [name for name, _, _ in strategy_specs],
        "selection": "validation Macro-F1 checkpoint; one test evaluation after selection",
        "evaluation": "single-process software simulation; no hardware/network claims",
        "seed_manifests": seed_manifests,
        "completion_status": "success",
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    execution_status.write_text(json.dumps({
        "status": "success", "completed_at_epoch": time.time(),
        "kernel_cache": kernel_cache_stats,
    }, indent=2), encoding="utf-8")
    print(pd.DataFrame(all_rows)[[
        "seed", "strategy", "balanced_accuracy", "macro_f1", "runtime_sec"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
