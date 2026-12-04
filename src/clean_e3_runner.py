"""Fail-closed clean E3 Dirichlet readiness and execution entry point.

Importing the module is inert. Dry-run validates clean inputs and constructs
only deterministic row-index partitions; it does not fit preprocessing,
initialize a quantum kernel, create Nyström landmarks, or train a model.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .clean_e1_runner import validate_clean_artifacts
from .clean_e2_runner import (
    PreflightError, resolve_checkpoint_dataset_fingerprint,
    resolve_final_test_state_provenance, sha256_file,
    validate_checkpoint_kernel_provenance, validate_e1_artifact_match,
    validate_e1_preprocessing_artifacts, validate_e1_preprocessing_config,
    validate_selected_checkpoint,
)
from .config import CATEGORIES, PROJECT_ROOT, load_config
from .data_pipeline import dirichlet_partition

CONFIG_RELATIVE = Path("configs/e3_clean_noniid_reference.yaml")
SEEDS = (42, 123, 2026)
ALPHAS = (0.1, 0.5, 1.0, 10.0)
AGGREGATIONS = ("fed_sample", "fed_class_noise")
EXPECTED_SIZES = {"train": 600, "validation": 1000, "test": 5000}
EXPECTED_FEATURES = 46
E1_ANGLE_MAX = 3.14159265358979
EXPERIMENT_ID = "E3_clean_rare_noniid"
# Read-only data/source validation can be reused for four alphas of the same
# seed in a single readiness process. Each independent run_cli invocation still
# performs a full validation.
_SEED_DATA_CACHE: dict[tuple[str, int, str], dict[str, Any]] = {}


def sha256_json(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False).encode("utf-8")).hexdigest()


def _output_relative(seed: int, alpha: float, attempt: int = 1) -> Path:
    if attempt == 2 and (int(seed), float(alpha)) == (2026, 0.1):
        return Path("results/clean_revalidation/e3_rare_seed2026_alpha0.1_attempt02")
    if attempt != 1:
        raise PreflightError("Only the explicitly allowlisted seed-2026 alpha-0.1 attempt02 output is allowed")
    return Path("results/clean_revalidation") / f"e3_rare_seed{seed}_alpha{alpha:g}"


def _path_inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(parent.resolve(strict=True))
        return True
    except (ValueError, FileNotFoundError):
        return False


def validate_partition_indices(indices_by_client: list[np.ndarray], n_rows: int,
                               n_clients: int = 3) -> None:
    if len(indices_by_client) != n_clients:
        raise PreflightError(f"Expected {n_clients} Dirichlet clients")
    flat = np.concatenate(indices_by_client) if indices_by_client else np.array([], dtype=int)
    if len(flat) != n_rows or not np.array_equal(np.sort(flat), np.arange(n_rows)):
        raise PreflightError("Dirichlet partition must cover each training row exactly once")
    if len(np.unique(flat)) != n_rows:
        raise PreflightError("Dirichlet partition contains duplicate training rows")
    if any(len(ix) == 0 for ix in indices_by_client):
        raise PreflightError("Empty client remains after the explicit partition policy")


def _partition_statistics(y: np.ndarray, indices_by_client: list[np.ndarray],
                          alpha: float, seed: int,
                          partition_info: dict[str, Any]) -> dict[str, Any]:
    validate_partition_indices(indices_by_client, len(y))
    n_classes = len(CATEGORIES)
    global_counts = np.bincount(y, minlength=n_classes).astype(float)
    global_p = global_counts / global_counts.sum()
    records: list[dict[str, Any]] = []
    distributions: list[np.ndarray] = []
    sizes = np.asarray([len(ix) for ix in indices_by_client], dtype=float)

    def entropy(p: np.ndarray) -> float:
        positive = p > 0
        return float(-np.sum(p[positive] * np.log(p[positive])))

    def jsd(p: np.ndarray, q: np.ndarray) -> float:
        m = (p + q) / 2.0
        def kl(a: np.ndarray, b: np.ndarray) -> float:
            mask = a > 0
            return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))
        return (kl(p, m) + kl(q, m)) / 2.0

    for client_id, ix in enumerate(indices_by_client):
        counts = np.bincount(y[ix], minlength=n_classes)
        p = counts.astype(float) / len(ix)
        distributions.append(p)
        h = entropy(p)
        records.append({
            "client_id": client_id,
            "n_samples": int(len(ix)),
            "class_supports": {name: int(counts[i]) for i, name in enumerate(CATEGORIES)},
            "class_proportions": {name: float(p[i]) for i, name in enumerate(CATEGORIES)},
            "class_diversity": int(np.count_nonzero(counts)),
            "missing_classes": [CATEGORIES[i] for i in np.flatnonzero(counts == 0)],
            "entropy_nats": h,
            "normalized_entropy": h / np.log(n_classes),
            "jsd_to_global_nats": jsd(p, global_p),
            "partition_sha256": hashlib.sha256(
                np.asarray(ix, dtype="<i8").tobytes()
            ).hexdigest(),
        })
    weighted_entropy = float(np.average(
        [record["normalized_entropy"] for record in records], weights=sizes
    ))
    weighted_jsd = float(np.average(
        [record["jsd_to_global_nats"] for record in records], weights=sizes
    ))
    flat = np.concatenate(indices_by_client)
    return {
        "alpha": float(alpha), "seed": int(seed), "n_clients": len(indices_by_client),
        "global_train_class_supports": {
            name: int(global_counts[i]) for i, name in enumerate(CATEGORIES)
        },
        "clients": records,
        "heterogeneity": {
            "client_size_coefficient_of_variation": float(sizes.std(ddof=0) / sizes.mean()),
            "sample_weighted_normalized_client_entropy": weighted_entropy,
            "sample_weighted_client_jsd_to_global_nats": weighted_jsd,
            "missing_client_class_pairs": int(sum(len(r["missing_classes"]) for r in records)),
            "empty_client_rebalances": partition_info.get("forced_rebalance", []),
        },
        "partition_fingerprint_sha256": sha256_json({
            "seed": seed, "alpha": alpha,
            "indices_by_client": [np.asarray(ix, dtype=int).tolist() for ix in indices_by_client],
        }),
        "all_train_rows_exactly_once": len(flat) == len(y) and len(np.unique(flat)) == len(y),
        "partition_policy": "src.data_pipeline.dirichlet_partition; class-wise Dirichlet draws; empty-only one-row rebalance logged",
    }


def _load_request(config_arg: str | Path, seed: int, alpha: float,
                  output_arg: str | Path, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    root = project_root.resolve(strict=True)
    config_path = Path(config_arg)
    if not config_path.is_absolute():
        config_path = root / config_path
    config_path = config_path.resolve(strict=True)
    if config_path != (root / CONFIG_RELATIVE).resolve(strict=False):
        raise PreflightError(f"Only the pinned E3 clean config is allowed: {root / CONFIG_RELATIVE}")
    if seed not in SEEDS:
        raise PreflightError(f"Seed must be one of {SEEDS}")
    if not any(float(alpha) == allowed for allowed in ALPHAS):
        raise PreflightError(f"Alpha must be one of {ALPHAS}")
    alpha = float(alpha)
    expected_output_relative = _output_relative(seed, alpha)
    attempt02_relative = (
        _output_relative(seed, alpha, attempt=2)
        if (seed, alpha) == (2026, 0.1) else None
    )
    output = Path(output_arg)
    if not output.is_absolute():
        output = root / output
    output = output.resolve(strict=False)
    expected_output = (root / expected_output_relative).resolve(strict=False)
    attempt02_output = (
        (root / attempt02_relative).resolve(strict=False)
        if attempt02_relative is not None else None
    )
    if output == attempt02_output:
        expected_output_relative = attempt02_relative
    elif output != expected_output:
        raise PreflightError(f"Output must be exactly {expected_output}")
    clean_output_root = (root / "results" / "clean_revalidation").resolve(strict=True)
    if not _path_inside(output, clean_output_root):
        raise PreflightError("E3 output escapes the clean-revalidation directory")
    if output.exists():
        raise PreflightError(f"Output already exists; refusing overwrite/resume: {output}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = load_config(str(config_path))
    cfg.data.random_seed = int(seed)
    cfg.svm.random_state = int(seed)
    cfg.federated.random_seed = int(seed)
    cfg.federated.dirichlet_alpha = alpha
    if list(raw.get("e3_reference", {}).get("seeds", [])) != list(SEEDS):
        raise PreflightError("E3 seed allowlist differs from the pinned protocol")
    if list(raw.get("e3_reference", {}).get("alphas", [])) != list(ALPHAS):
        raise PreflightError("E3 alpha allowlist differs from the pinned protocol")
    if list(raw.get("e3_reference", {}).get("aggregation_methods", [])) != list(AGGREGATIONS):
        raise PreflightError("E3 aggregation arms differ from the historical reference")
    if raw.get("e3_reference", {}).get("use_legacy_sampling_or_cache") is not False:
        raise PreflightError("Legacy sampling/cache must be explicitly disabled")
    if raw.get("e3_reference", {}).get("partition_method") != "classwise_dirichlet":
        raise PreflightError("E3 must use the class-wise Dirichlet partition implementation")
    if any(str(raw.get("data", {}).get(key, "")).strip()
           for key in ("train_csv", "val_csv", "test_csv")):
        raise PreflightError("Clean E3 must not enable legacy CSV sampling")
    expected_data = {
        "clean_protocol": "rare_class", "clean_data_dir": "results/clean_data_validation",
        "task": "multiclass", "n_train_quantum": 600, "n_val_quantum": 1000,
        "n_test_quantum": 5000, "n_train_classical": 600, "n_test_classical": 5000,
        "n_pca_components": 4, "angle_range_min": 0.0,
        "angle_range_max": E1_ANGLE_MAX, "pca_random_state": 42,
    }
    for key, value in expected_data.items():
        if getattr(cfg.data, key) != value:
            raise PreflightError(f"Unexpected data.{key}: {getattr(cfg.data, key)!r}, expected {value!r}")
    if (cfg.quantum.n_qubits != 4 or cfg.quantum.noise_enabled
            or cfg.privacy.mode != "locality"):
        raise PreflightError("Kernel/noise/privacy settings differ from clean E2 reference")
    if (cfg.quantum.n_layers != 2 or cfg.quantum.kernel_type != "iqp_zzfm"
            or float(cfg.svm.C) != 5.0 or cfg.svm.class_weight != "balanced"
            or int(cfg.svm.random_state) != seed):
        raise PreflightError("Kernel/SVM fields differ from the historical E3/E2 clean reference")
    expected_fed = {
        "n_clients": 3, "n_rounds": 5, "client_fraction": 1.0,
        "partition_type": "dirichlet", "aggregation": "fed_sample",
        "optimizer": "sgd", "local_epochs": 3, "learning_rate": 0.20,
        "regularization": 0.20, "multiclass_strategy": "crammer_singer",
        "n_nystrom_landmarks": 16, "landmark_source": "synthetic",
        "kernel_subsample": 64, "random_client_selection": False,
        "random_seed": seed,
    }
    for key, value in expected_fed.items():
        if getattr(cfg.federated, key) != value:
            raise PreflightError(f"Unexpected federated.{key}: {getattr(cfg.federated, key)!r}, expected {value!r}")
    if list(cfg.seeds) != list(SEEDS):
        raise PreflightError("Top-level E3 config seeds differ from the pinned seed set")

    cache_key = (str(root), int(seed), sha256_file(config_path))
    base = _SEED_DATA_CACHE.get(cache_key)
    if base is None:
        clean = validate_clean_artifacts(cfg, seed, root, expected_features=EXPECTED_FEATURES,
                                         expected_test_support=None)
        e1_path = root / "results" / "clean_revalidation" / f"e1_rare_seed{seed}" / "run_manifest.json"
        if not e1_path.is_file():
            raise PreflightError(f"Completed clean E1 reference manifest missing: {e1_path}")
        e1 = json.loads(e1_path.read_text(encoding="utf-8"))
        if int(e1.get("seed", -1)) != seed or e1.get("status") != "COMPLETED":
            raise PreflightError("E1 clean reference manifest seed/status mismatch")
        clean_manifest_hash = sha256_file(clean["manifest_path"])
        validate_e1_artifact_match(clean, e1, clean_manifest_hash, seed)
        validate_e1_preprocessing_config(cfg, e1)
        preprocessing = validate_e1_preprocessing_artifacts(clean, e1, root, seed)
        base = {
            "clean": clean, "e1_manifest": e1, "e1_manifest_path": e1_path,
            "e1_manifest_sha256": sha256_file(e1_path),
            "clean_manifest_sha256": clean_manifest_hash,
            "preprocessing_check": preprocessing,
        }
        _SEED_DATA_CACHE[cache_key] = base
    clean = base["clean"]
    e1 = base["e1_manifest"]
    e1_path = base["e1_manifest_path"]
    clean_manifest_hash = base["clean_manifest_sha256"]
    preprocessing = base["preprocessing_check"]
    y_train = clean["encoded_labels"]["train"]
    # Index-only sentinel keeps this preflight independent of kernel/landmark work.
    sentinel = np.arange(len(y_train), dtype=np.int64)[:, None]
    _, partition_info = dirichlet_partition(
        sentinel, y_train, n_clients=3, alpha=alpha, seed=seed, class_names=CATEGORIES
    )
    ids = [np.asarray(ix, dtype=int) for ix in partition_info["indices_by_client"]]
    partition = _partition_statistics(y_train, ids, alpha, seed, partition_info)
    return {
        "project_root": root, "config_path": config_path, "config_relative": CONFIG_RELATIVE,
        "config_sha256": sha256_file(config_path), "raw_config": raw, "config": cfg,
        "seed": seed, "alpha": alpha, "output_path": output,
        "output_relative": expected_output_relative, "clean": clean, "e1_manifest": e1,
        "e1_manifest_path": e1_path, "e1_manifest_sha256": base["e1_manifest_sha256"],
        "clean_manifest_sha256": clean_manifest_hash, "preprocessing_check": preprocessing,
        "partition_indices": ids, "partition_info": partition_info,
        "partition": partition, "legacy_cache_used": False,
    }


def validate_request(config_arg: str | Path, seed: int, alpha: float,
                     output_arg: str | Path, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    return _load_request(config_arg, int(seed), float(alpha), output_arg, project_root)


def dry_run_summary(bundle: dict[str, Any]) -> dict[str, Any]:
    cfg = bundle["config"]
    return {
        "status": "PREFLIGHT_VALIDATED_NOT_RUN", "experiment_id": EXPERIMENT_ID,
        "seed": bundle["seed"], "alpha": bundle["alpha"],
        "config": bundle["config_relative"].as_posix(), "config_sha256": bundle["config_sha256"],
        "clean_manifest_sha256": bundle["clean_manifest_sha256"],
        "e1_manifest_sha256": bundle["e1_manifest_sha256"],
        "data_artifact_sha256": bundle["clean"]["artifact_sha256"],
        "source_csv_sha256": bundle["clean"]["source_sha256"],
        "class_names_order": CATEGORIES, "class_supports": bundle["clean"]["class_supports"],
        "split_overlaps": bundle["clean"]["overlaps"],
        "preprocessing": bundle["preprocessing_check"],
        "partition": bundle["partition"],
        "federated_parameters": {
            "clients": cfg.federated.n_clients, "rounds_max": cfg.federated.n_rounds,
            "local_epochs": cfg.federated.local_epochs,
            "learning_rate": cfg.federated.learning_rate,
            "regularization": cfg.federated.regularization,
            "optimizer": cfg.federated.optimizer,
            "nystrom_rank": cfg.federated.n_nystrom_landmarks,
            "kernel_subsample": cfg.federated.kernel_subsample,
            "landmark_source": cfg.federated.landmark_source,
            "aggregation_methods": list(AGGREGATIONS),
            "checkpoint": "validation fixed-9 Macro-F1, then validation BA, then fewer rounds",
        },
        "same_partition_for_aggregation_arms": True,
        "same_seeded_synthetic_landmark_protocol_for_aggregation_arms": True,
        "kernel_or_landmarks_computed": False, "training_started": False,
        "legacy_cache_used": False, "output": str(bundle["output_path"]),
        "output_exists": bundle["output_path"].exists(),
        "checkpoint_persistence": {
            "enabled": True,
            "policy": "immutable round-specific checkpoint; unique same-directory temporary file; closed before atomic rename",
        },
        "recommended_execute_command": (
            f"{sys.executable} scripts/run_clean_e3.py --config {CONFIG_RELATIVE.as_posix()} "
            f"--seed {bundle['seed']} --alpha {bundle['alpha']:g} "
            f"--output {bundle['output_relative'].as_posix()} --execute"
        ),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(temp, path)


def execute_run(bundle: dict[str, Any]) -> None:
    """Execute one alpha condition only after explicit --execute."""
    root: Path = bundle["project_root"]
    output: Path = bundle["output_path"]
    if output.exists() or output != (root / bundle["output_relative"]).resolve(strict=False):
        raise PreflightError("E3 output changed after preflight; refusing execution")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=False, exist_ok=False)
    manifest = {
        "experiment_id": f"{EXPERIMENT_ID}_seed{bundle['seed']}_alpha{bundle['alpha']:g}",
        "status": "RUNNING", "seed": bundle["seed"], "alpha": bundle["alpha"],
        "config_path": bundle["config_relative"].as_posix(),
        "config_sha256": bundle["config_sha256"],
        "clean_manifest_sha256": bundle["clean_manifest_sha256"],
        "e1_manifest_sha256": bundle["e1_manifest_sha256"],
        "data_artifact_sha256": bundle["clean"]["artifact_sha256"],
        "source_csv_sha256": bundle["clean"]["source_sha256"],
        "preprocessing_sha256": bundle["preprocessing_check"]["preprocessor_sha256"],
        "partition": bundle["partition"], "aggregations": list(AGGREGATIONS),
        "legacy_cache_used": False, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_json(output / "run_manifest.json", manifest)
    try:
        (output / "config_snapshot.yaml").write_text(
            yaml.safe_dump(bundle["raw_config"], sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        e1_dir = root / "results" / "clean_revalidation" / f"e1_rare_seed{bundle['seed']}" / "data"
        encoded_path = e1_dir / "clean_encoded_splits.npz"
        encoded = np.load(encoded_path, allow_pickle=False)
        X_train = np.asarray(encoded["Ztr"])
        X_val = np.asarray(encoded["Zv"])
        X_test = np.asarray(encoded["Zte"])
        y_train = bundle["clean"]["encoded_labels"]["train"]
        y_val = bundle["clean"]["encoded_labels"]["validation"]
        y_test = bundle["clean"]["encoded_labels"]["test"]
        for name, arr, expected in (("train", X_train, y_train), ("validation", X_val, y_val), ("test", X_test, y_test)):
            if not np.array_equal(encoded[{"train": "ytr", "validation": "yv", "test": "yte"}[name]], expected):
                raise PreflightError(f"E1 encoded {name} labels differ from the verified clean artifact")
            if arr.shape != (len(expected), 4) or not np.isfinite(arr).all():
                raise PreflightError(f"E1 encoded {name} features have an invalid shape/value")

        client_datasets = [
            (X_train[ix], y_train[ix]) for ix in bundle["partition_indices"]
        ]
        if sum(len(y) for _, y in client_datasets) != len(y_train):
            raise PreflightError("Non-IID client partitions do not cover the full training set")

        from .federation import run_federated_experiment
        cfg = copy.deepcopy(bundle["config"])
        run_seed, alpha = int(bundle["seed"]), float(bundle["alpha"])
        method_results: dict[str, Any] = {}
        shared_records: dict[str, dict[str, Any]] = {}
        initial_hash = None
        context = {
            "clean_seed": run_seed, "alpha": alpha,
            "clean_manifest_sha256": bundle["clean_manifest_sha256"],
            "e1_manifest_sha256": bundle["e1_manifest_sha256"],
            "config_sha256": bundle["config_sha256"],
            "partition_fingerprint_sha256": bundle["partition"]["partition_fingerprint_sha256"],
        }
        for method in AGGREGATIONS:
            random.seed(run_seed)
            np.random.seed(run_seed)
            method_cfg = copy.deepcopy(cfg.federated)
            method_cfg.aggregation = method
            method_dir = output / method
            result = run_federated_experiment(
                client_datasets=client_datasets, X_train_enc=X_train, y_train=y_train,
                X_val_enc=X_val, y_val=y_val, X_test_enc=X_test, y_test=y_test,
                class_names=CATEGORIES, n_rounds=5, C=cfg.svm.C, n_qubits=4,
                aggregation=method, class_weight_exp=0.5, noise_weight_exp=0.5,
                privacy_mode="locality", kernel_subsample=64, max_sv=16,
                seed=run_seed, results_dir=str(method_dir), checkpoint_every=1,
                optimizer="sgd", local_epochs=3, learning_rate=0.20,
                regularization=0.20, multiclass_strategy="crammer_singer",
                federated_config=method_cfg, landmark_source="synthetic",
                angle_min=0.0, angle_max=E1_ANGLE_MAX,
                select_best_validation_checkpoint=True,
                validation_tiebreak_balanced_accuracy=True,
                best_checkpoint_path=str(method_dir / "selected_validation_checkpoint_round_{round:02d}.pkl"),
                checkpoint_context=context,
            )
            child_manifest_path = method_dir / "experiment_manifest.json"
            child = json.loads(child_manifest_path.read_text(encoding="utf-8"))
            dataset_fp = resolve_checkpoint_dataset_fingerprint(result, child)
            rounds = result.get("round_metrics", [])
            if not rounds or any(int(row.get("nystrom_rank", -1)) != 16 for row in rounds):
                raise PreflightError(f"Observed Nyström effective rank differs from 16 for {method}")
            first_hash = rounds[0].get("hash_before") if rounds else None
            if initial_hash is None:
                initial_hash = first_hash
            elif first_hash != initial_hash:
                raise PreflightError("Aggregation arms did not use identical initial state")
            selected_round = result.get("best_validation_round")
            selected_state = result.get("selected_validation_state_hash")
            if selected_round is None or not selected_state:
                raise PreflightError(f"No validation-selected state for {method}")
            state_provenance = resolve_final_test_state_provenance(result)
            expected_context = context
            checkpoint_path = method_dir / f"selected_validation_checkpoint_round_{int(selected_round):02d}.pkl"
            checkpoint_sha, payload = validate_selected_checkpoint(
                checkpoint_path, expected_round=selected_round,
                expected_state_hash=selected_state, expected_context=expected_context,
                expected_dataset_fingerprint=dataset_fp,
            )
            validate_checkpoint_kernel_provenance(payload, child)
            if payload.get("global_state_hash") != state_provenance["selected_model_state_hash"]:
                raise PreflightError(f"Saved checkpoint and final-test model differ for {method}")
            method_results[method] = {
                "selected_round": selected_round,
                "validation_macro_f1_fixed_9": result.get("best_validation_macro_f1"),
                "validation_balanced_accuracy": result.get("best_validation_balanced_accuracy"),
                "test_metrics": result.get("test_metrics"),
                "round_metrics": rounds,
                "aggregation_weights": [row.get("aggregation_weights") for row in rounds],
                "runtime_sec": result.get("total_time_sec"),
                "communication_bytes": result.get("total_comm_bytes"),
                "checkpoint_path": str(checkpoint_path.relative_to(output)),
                "checkpoint_sha256": checkpoint_sha,
                **state_provenance,
            }
            shared_records[method] = {
                "partition_fingerprint": context["partition_fingerprint_sha256"],
                "landmark_sha256": child.get("landmark_sha256"),
                "nystrom_transform_sha256": child.get("nystrom_transform_sha256"),
                "initial_state_hash": first_hash,
            }
        for field in ("partition_fingerprint", "landmark_sha256", "nystrom_transform_sha256", "initial_state_hash"):
            if len({str(shared_records[m].get(field)) for m in AGGREGATIONS}) != 1:
                raise PreflightError(f"Aggregation arms differ in shared provenance field {field}")
        _write_json(output / "results.json", {
            "seed": run_seed, "alpha": alpha, "methods": method_results,
            "shared_provenance": shared_records[AGGREGATIONS[0]],
        })
        manifest.update({
            "status": "COMPLETED", "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "selected_checkpoints": {m: method_results[m]["selected_round"] for m in AGGREGATIONS},
            "method_provenance": shared_records, "initial_model_state_hash": initial_hash,
            "test_used_for_checkpoint_selection": False,
            "results_sha256": sha256_file(output / "results.json"),
        })
        _write_json(output / "run_manifest.json", manifest)
    except Exception as exc:
        manifest.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}",
                         "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        _write_json(output / "run_manifest.json", manifest)
        raise


def run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean E3 Dirichlet Non-IID run")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        bundle = validate_request(args.config, args.seed, args.alpha, args.output)
        if args.dry_run:
            print(json.dumps(dry_run_summary(bundle), indent=2, ensure_ascii=False))
            return 0
        execute_run(bundle)
        print(f"E3 clean run completed: {bundle['output_path']}")
        return 0
    except Exception as exc:
        print(f"E3 clean {'preflight' if args.dry_run else 'execution'} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(run_cli())
