"""Fail-closed clean E2 runner for allowlisted clean seeds 123 and 2026.

Importing this module is inert. ``--dry-run`` validates config/data/provenance
without preprocessing fits, kernel calls, output creation, or model execution.
Model training is reachable only through an explicit ``--execute`` flag.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .clean_e1_runner import validate_clean_artifacts
from .config import CATEGORIES, PROJECT_ROOT, load_config
from .data_pipeline import iid_partition_indices

# Seed 42 is historical read-only provenance. Seeds 123 and 2026 are separate,
# allowlisted clean runs; no path is inferred from arbitrary CLI input.
LEGACY_CONFIG_RELATIVE = Path("configs/e2_clean_rare_seed42_reference.yaml")
CONFIGS_BY_SEED = {
    42: Path("configs/e2_clean_rare_seed42_reference_v2.yaml"),
    123: Path("configs/e2_clean_rare_seed123_reference_v2.yaml"),
    2026: Path("configs/e2_clean_rare_seed2026_reference.yaml"),
}
OUTPUTS_BY_SEED = {
    42: Path("results/clean_revalidation/e2_rare_seed42_attempt02"),
    123: Path("results/clean_revalidation/e2_rare_seed123_attempt02"),
    2026: Path("results/clean_revalidation/e2_rare_seed2026"),
}
# Backward-compatible names used by historical identity tests and reports.
CONFIG_RELATIVE = CONFIGS_BY_SEED[42]
OUTPUT_RELATIVE = OUTPUTS_BY_SEED[42]
EXPERIMENT_ID = "E2_rare_class_clean_multiseed"
E1_ANGLE_MAX = 3.14159265358979
E1_REFERENCE_RELATIVE = Path("results/clean_revalidation/e1_rare_seed42/run_manifest.json")
AGGREGATIONS = ("fed_sample", "fed_class_noise")
MODEL_NAMES = (
    "Central-Nystrom-SVC-rank16",
    "Fed-QKSVM-Nystrom-fed_sample",
    "Fed-QKSVM-Nystrom-fed_class_noise",
)
EXPECTED_SIZES = {"train": 600, "validation": 1000, "test": 5000}
EXPECTED_FEATURES = 46


class PreflightError(ValueError):
    """The selected E2 run is not safe or does not match its pinned protocol."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_array(values: np.ndarray) -> str:
    arr = np.ascontiguousarray(values)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.dtype.str.encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _path_inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(parent.resolve(strict=True))
        return True
    except (ValueError, FileNotFoundError):
        return False


def _load_and_validate_config(config_arg: str | Path, seed: int,
                              output_arg: str | Path,
                               project_root: Path = PROJECT_ROOT,
                               supervisor_revalidation: bool = False) -> dict[str, Any]:
    root = project_root.resolve(strict=True)
    config_path = Path(config_arg)
    if not config_path.is_absolute():
        config_path = root / config_path
    config_path = config_path.resolve(strict=True)
    if int(seed) not in CONFIGS_BY_SEED:
        raise PreflightError("Only E2 clean seeds 42, 123, and 2026 are allowlisted")
    config_relative = CONFIGS_BY_SEED[int(seed)]
    if supervisor_revalidation:
        if int(seed) != 42:
            raise PreflightError("Supervisor checkpoint revalidation is allowlisted only for E2 seed 42")
        output_relative = Path("results/supervisor_revision/e2_seed42_revalidation")
    else:
        output_relative = OUTPUTS_BY_SEED[int(seed)]
    expected_config = (root / config_relative).resolve(strict=False)
    if config_path != expected_config:
        raise PreflightError(f"Only the pinned E2 clean config is accepted: {expected_config}")
    if not expected_config.is_file():
        raise PreflightError(f"Pinned E2 config is missing: {expected_config}")

    output_path = Path(output_arg)
    if not output_path.is_absolute():
        output_path = root / output_path
    output_path = output_path.resolve(strict=False)
    expected_output = (root / output_relative).resolve(strict=False)
    if output_path != expected_output:
        raise PreflightError(f"Output must be exactly {expected_output}")
    if output_path.exists():
        raise PreflightError(f"Output already exists; refusing reuse or overwrite: {output_path}")
    allowed_root = (root / ("results/supervisor_revision" if supervisor_revalidation
                            else "results/clean_revalidation")).resolve(strict=False)
    try:
        output_path.relative_to(allowed_root)
    except ValueError as exc:
        raise PreflightError("Output resolves outside the clean revalidation allowlist") from exc

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = load_config(str(config_path))
    seed = int(seed)
    if list(cfg.seeds) != [seed] or int(cfg.data.random_seed) != seed:
        raise PreflightError(f"Config must be pinned to requested seed {seed}")
    if seed == 42 and not supervisor_revalidation:
        raise PreflightError("Seed 42 is a read-only completed reference and cannot be executed")
    expected_data = {
        "n_train_quantum": 600, "n_val_quantum": 1000,
        "n_test_quantum": 5000, "n_train_classical": 600,
        "n_test_classical": 5000, "n_pca_components": 4,
        "task": "multiclass", "clean_protocol": "rare_class",
        "clean_data_dir": "results/clean_data_validation",
        "random_seed": seed,
        "pca_random_state": 42, "preprocessing_mode": "centralized_legacy",
    }
    for key, expected in expected_data.items():
        actual = getattr(cfg.data, key)
        if actual != expected:
            raise PreflightError(f"Unexpected data.{key}: {actual!r}; expected {expected!r}")
    if any(str(raw.get("data", {}).get(k, "")).strip()
           for k in ("train_csv", "val_csv", "test_csv")):
        raise PreflightError("Clean E2 config must not enable legacy CSV loading")
    if list(raw.get("e2_reference", {}).get("aggregation_methods", [])) != list(AGGREGATIONS):
        raise PreflightError("E2 aggregation methods differ from the pinned reference protocol")
    if raw.get("e2_reference", {}).get("partition_method") != "iid_stratified":
        raise PreflightError("E2 partition must use the pinned iid_stratified protocol")
    if raw.get("e2_reference", {}).get("use_legacy_sampling_or_cache") is not False:
        raise PreflightError("Legacy sampling/cache use must be explicitly disabled")

    expected_federated = {
        "n_clients": 3, "n_rounds": 5, "client_fraction": 1.0,
        "partition_type": "iid", "aggregation": "fed_sample",
        "optimizer": "sgd", "local_epochs": 3, "learning_rate": 0.20,
        "regularization": 0.20, "multiclass_strategy": "crammer_singer",
        "n_nystrom_landmarks": 16, "landmark_source": "synthetic",
        "kernel_subsample": 64, "random_client_selection": False,
        "random_seed": seed,
    }
    for key, expected in expected_federated.items():
        actual = getattr(cfg.federated, key)
        if actual != expected:
            raise PreflightError(f"Unexpected federated.{key}: {actual!r}; expected {expected!r}")
    if (float(cfg.svm.C) != 5.0 or cfg.svm.class_weight != "balanced"
            or int(cfg.svm.random_state) != seed
            or int(cfg.quantum.n_qubits) != 4 or bool(cfg.quantum.noise_enabled)
            or cfg.privacy.mode != "locality"):
        raise PreflightError("SVM/kernel/noise/privacy settings differ from the reference protocol")
    if (float(cfg.data.angle_range_min) != 0.0
            or float(cfg.data.angle_range_max) != E1_ANGLE_MAX):
        raise PreflightError("Preprocessing angle range must exactly match clean E1: [0, 3.14159265358979]")

    return {
        "project_root": root, "config_path": config_path, "config_relative": config_relative,
        "config": cfg,
        "raw_config": raw, "config_sha256": sha256_file(config_path),
        "output_path": output_path, "output_relative": output_relative, "seed": seed,
        "supervisor_revalidation": bool(supervisor_revalidation),
    }


def _validate_partition(y_train: np.ndarray, seed: int = 42) -> dict[str, Any]:
    indices = iid_partition_indices(y_train, n_clients=3, seed=seed)
    flattened = np.concatenate(indices) if indices else np.asarray([], dtype=int)
    if (len(indices) != 3 or len(flattened) != len(y_train)
            or not np.array_equal(np.sort(flattened), np.arange(len(y_train)))):
        raise PreflightError("Client partition does not assign every train row exactly once")
    client_records = []
    for client_id, idx in enumerate(indices):
        if len(np.unique(idx)) != len(idx):
            raise PreflightError(f"Duplicate row index in client {client_id}")
        counts = {name: int(np.count_nonzero(y_train[idx] == label))
                  for label, name in enumerate(CATEGORIES)}
        client_records.append({
            "client_id": client_id,
            "n_samples": int(len(idx)),
            "partition_sha256": hashlib.sha256(
                np.sort(idx).astype("<i8", copy=False).tobytes()
            ).hexdigest(),
            "class_supports": counts,
        })
    return {"indices": indices, "clients": client_records,
            "partition_method": "iid_stratified", "seed": int(seed)}


def validate_e1_artifact_match(clean_artifacts: dict[str, Any],
                               e1_manifest: dict[str, Any],
                               clean_manifest_sha256: str,
                               seed: int | None = None) -> None:
    """Fail if this clean E2 input bundle differs from the E1 clean reference."""
    label = f"seed-{seed} " if seed is not None else ""
    if clean_manifest_sha256 != e1_manifest.get("clean_manifest_sha256"):
        raise PreflightError(f"Clean sampling manifest differs from E1 clean {label}manifest")
    if clean_artifacts.get("artifact_sha256") != e1_manifest.get("artifact_sha256"):
        raise PreflightError(f"Clean E2 NPZ artifact hashes do not match E1 clean {label}reference")
    if clean_artifacts.get("class_names") != e1_manifest.get("class_names_order"):
        raise PreflightError(f"Clean E2 class order does not match E1 clean {label}reference")
    if clean_artifacts.get("class_supports") != e1_manifest.get("class_supports"):
        raise PreflightError(f"Clean E2 class supports do not match E1 clean {label}reference")
    if any(clean_artifacts.get("overlaps", {}).values()):
        raise PreflightError("Clean E2 split overlap is non-zero")


def validate_shared_method_provenance(method_records: dict[str, dict[str, Any]]) -> None:
    """Require aggregation arms to share rows, landmarks, map, and init."""
    if set(method_records) != set(AGGREGATIONS):
        raise PreflightError("Unexpected or missing E2 aggregation arm")
    fields = ("partition_hashes", "landmark_sha256", "nystrom_transform_sha256",
              "initial_state_hash")
    for field in fields:
        values = {json.dumps(method_records[name].get(field), sort_keys=True)
                  for name in AGGREGATIONS}
        if len(values) != 1:
            raise PreflightError(f"Aggregation arms do not share {field}")


def validate_request(config_arg: str | Path, seed: int, output_arg: str | Path,
                     project_root: Path = PROJECT_ROOT,
                     supervisor_revalidation: bool = False) -> dict[str, Any]:
    bundle = _load_and_validate_config(config_arg, seed, output_arg, project_root,
                                       supervisor_revalidation)
    cfg = bundle["config"]
    # Reuse the already audited clean E1 artifact verifier. It checks manifest
    # identity, source fingerprints, ordered schema, class supports, duplicates,
    # and all cross-split pairs. It does not fit preprocessing or compute kernels.
    from .clean_e1_runner import validate_clean_artifacts
    clean = validate_clean_artifacts(cfg, seed, bundle["project_root"],
                                     expected_features=EXPECTED_FEATURES)
    e1_manifest_path = (bundle["project_root"] / "results" / "clean_revalidation"
                        / f"e1_rare_seed{seed}" / "run_manifest.json")
    if not e1_manifest_path.is_file():
        raise PreflightError(f"Clean E1 reference manifest is missing: {e1_manifest_path}")
    e1 = json.loads(e1_manifest_path.read_text(encoding="utf-8"))
    clean_manifest_sha = sha256_file(clean["manifest_path"])
    if int(e1.get("seed", -1)) != seed or e1.get("status") != "COMPLETED":
        raise PreflightError("E1 clean reference manifest seed/status mismatch")
    validate_e1_artifact_match(clean, e1, clean_manifest_sha, seed)
    validate_e1_preprocessing_config(cfg, e1)

    y_train = clean["encoded_labels"]["train"]
    partition = _validate_partition(y_train, seed=seed)
    preprocessing_check = validate_e1_preprocessing_artifacts(
        clean, e1, bundle["project_root"], seed
    )
    kernel_path = bundle["project_root"] / "src" / "quantum_kernel.py"
    bundle.update({
        "clean": clean,
        "e1_manifest": e1,
        "e1_manifest_sha256": sha256_file(e1_manifest_path),
        "reference_v1_config_sha256": sha256_file(bundle["project_root"] / LEGACY_CONFIG_RELATIVE),
        "clean_manifest_sha256": clean_manifest_sha,
        "preprocessing_check": preprocessing_check,
        "partition": partition,
        "kernel_implementation_sha256": sha256_file(kernel_path),
        "legacy_cache_used": False,
    })
    return bundle


def validate_e1_preprocessing_config(cfg: Any, e1_manifest: dict[str, Any]) -> None:
    """Reject drift before fitting; numerical proximity is not identity."""
    reference = e1_manifest.get("config_snapshot", {}).get("data", {})
    for key in ("n_pca_components", "pca_random_state", "angle_range_min", "angle_range_max"):
        if key not in reference or getattr(cfg.data, key) != reference[key]:
            raise PreflightError(f"Preprocessing data.{key} differs from clean E1 reference")


def validate_e1_preprocessing_artifacts(clean: dict[str, Any], e1_manifest: dict[str, Any],
                                        root: Path, seed: int) -> dict[str, Any]:
    """Verify seed-specific fitted E1 artifact and transform-only equivalence."""
    import pickle
    from .clean_data_protocol import load_clean_split

    e1_dir = root / "results" / "clean_revalidation" / f"e1_rare_seed{seed}"
    preprocessor_path = e1_dir / "data" / "preprocessor.pkl"
    encoded_path = e1_dir / "data" / "clean_encoded_splits.npz"
    expected_hash = e1_manifest.get("preprocessing_artifact_sha256")
    if not preprocessor_path.is_file() or not encoded_path.is_file() or not expected_hash:
        raise PreflightError("E1 fitted preprocessing artifacts are incomplete")
    actual_hash = sha256_file(preprocessor_path)
    if actual_hash != expected_hash:
        raise PreflightError("E1 preprocessor file hash differs from its manifest")
    if e1_manifest.get("preprocessing", {}).get("fit_split") != "train_only":
        raise PreflightError("E1 preprocessing provenance does not certify train-only fitting")
    with preprocessor_path.open("rb") as stream:
        preprocessor = pickle.load(stream)
    if int(getattr(preprocessor.pca, "n_samples_", -1)) != EXPECTED_SIZES["train"]:
        raise PreflightError("E1 PCA fitted sample count does not match the clean training split")
    encoded = np.load(encoded_path, allow_pickle=False)
    keys = {"train": "Ztr", "validation": "Zv", "test": "Zte"}
    source_keys = {"train": "Xtr", "validation": "Xv", "test": "Xte"}
    transforms = {}
    for split in ("train", "validation", "test"):
        X, _, _, _, _ = clean["loaded"][split]
        expected_X = encoded[source_keys[split]]
        expected_Z = encoded[keys[split]]
        if not np.array_equal(X, expected_X):
            raise PreflightError(f"E1 encoded archive raw {split} differs from clean artifact")
        actual_Z = preprocessor.transform(X)
        if not np.array_equal(actual_Z, expected_Z):
            raise PreflightError(f"E1 saved preprocessor transform differs on {split}")
        transforms[split] = {
            "shape": list(actual_Z.shape),
            "bitwise_equal_to_e1_encoded_artifact": True,
            "finite": bool(np.isfinite(actual_Z).all()),
        }
    if list(encoded["names"].tolist()) != CATEGORIES:
        raise PreflightError("E1 encoded artifact class order differs")
    return {"preprocessor_sha256": actual_hash, "expected_sha256": expected_hash,
            "sha256_matches_manifest": True, "transform_only": True,
            "train_only_fit_provenance": True,
            "splits": transforms}


def validate_preprocessing_hash(path: Path, expected: str | None) -> str:
    """Keep exact serialized-artifact SHA-256 identity as the execution gate."""
    actual = sha256_file(path)
    if actual != expected:
        raise PreflightError("Train-fitted preprocessing artifact differs from clean E1 reference")
    return actual


def validate_selected_checkpoint(path: Path, *, expected_round: int,
                                 expected_state_hash: str,
                                 expected_context: dict[str, Any],
                                 expected_dataset_fingerprint: str) -> tuple[str, dict[str, Any]]:
    """Validate persisted best-validation state before its test metrics are accepted."""
    import pickle
    if not path.is_file():
        raise PreflightError(f"Selected validation checkpoint is missing: {path}")
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    if int(payload.get("round", -1)) != int(expected_round):
        raise PreflightError("Selected checkpoint round differs from validation selection")
    if payload.get("global_state_hash") != expected_state_hash:
        raise PreflightError("Selected checkpoint state hash differs from the chosen model state")
    if payload.get("context") != expected_context:
        raise PreflightError("Selected checkpoint provenance context differs")
    if payload.get("dataset_fingerprint_sha256") != expected_dataset_fingerprint:
        raise PreflightError("Selected checkpoint data fingerprint differs from the executed data")
    return sha256_file(path), payload


def resolve_checkpoint_dataset_fingerprint(
    result: dict[str, Any], experiment_manifest: dict[str, Any]
) -> str:
    """Resolve the data identity from the federation run manifest.

    ``run_federated_experiment`` returns metrics/state-selection information,
    while its persisted ``experiment_manifest.json`` owns the dataset
    fingerprint. Do not substitute the clean NPZ, E1 manifest, or preprocessing
    hashes: they identify different objects. If a future result schema also
    carries this field, require it to agree with the persisted run manifest.
    """
    fingerprint = experiment_manifest.get("dataset_fingerprint_sha256")
    if (not isinstance(fingerprint, str) or len(fingerprint) != 64
            or any(char not in "0123456789abcdef" for char in fingerprint.lower())):
        raise PreflightError(
            "Federated experiment manifest is missing a valid dataset_fingerprint_sha256"
        )
    result_fingerprint = result.get("dataset_fingerprint_sha256")
    if result_fingerprint is not None and result_fingerprint != fingerprint:
        raise PreflightError(
            "Federated result and experiment manifest dataset fingerprints differ"
        )
    return fingerprint


def validate_checkpoint_kernel_provenance(
    checkpoint_payload: dict[str, Any], experiment_manifest: dict[str, Any]
) -> None:
    """Bind the saved checkpoint's kernel map to its federated run manifest."""
    for field in ("landmark_sha256", "nystrom_transform_sha256"):
        expected = experiment_manifest.get(field)
        actual = checkpoint_payload.get(field)
        if not isinstance(expected, str) or not expected or actual != expected:
            label = "Nyström transform" if field == "nystrom_transform_sha256" else "landmark"
            raise PreflightError(f"Selected checkpoint {label} hash differs from experiment manifest")


def resolve_final_test_state_provenance(result: dict[str, Any]) -> dict[str, Any]:
    """Return explicit state-hash provenance for the state used on final test."""
    selected = result.get("selected_validation_state_hash")
    tested = result.get("test_model_state_hash")
    if (not isinstance(selected, str) or not selected
            or not isinstance(tested, str) or not tested):
        raise PreflightError("Selected and final-test model state hashes are required")
    if selected != tested:
        raise PreflightError("Test used a state other than the saved selected checkpoint")
    return {
        "selected_model_state_hash": selected,
        "final_test_model_state_hash": tested,
        "selected_state_matches_final_test_state": True,
    }


def validate_selected_state_matches_test(result: dict[str, Any]) -> None:
    """Compatibility wrapper; validate both actual hashes, not a boolean claim."""
    resolve_final_test_state_provenance(result)


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _base_manifest(bundle: dict[str, Any], status: str) -> dict[str, Any]:
    cfg = bundle["config"]
    clean = bundle.get("clean", {})
    return {
        "experiment_id": f"{EXPERIMENT_ID}_seed{bundle['seed']}",
        "status": status,
        "protocol": "rare_class_clean",
        "seed": bundle["seed"],
        "config_path": bundle["config_relative"].as_posix(),
        "config_sha256": bundle["config_sha256"],
        "reference_v1_config_sha256": bundle.get("reference_v1_config_sha256"),
        "clean_manifest_sha256": bundle.get("clean_manifest_sha256"),
        "e1_clean_manifest_sha256": bundle.get("e1_manifest_sha256"),
        "data_artifacts": clean.get("artifact_sha256"),
        "source_csv_sha256": clean.get("source_sha256"),
        "sample_feature_label_sha256": clean.get("sample_sha256"),
        "dataset_sizes": EXPECTED_SIZES,
        "feature_count": EXPECTED_FEATURES,
        "class_names_order": CATEGORIES,
        "class_supports": clean.get("class_supports"),
        "split_overlaps": clean.get("overlaps"),
        "preprocessing": {
            "method": "RobustScaler -> PCA(4) -> MinMaxScaler([0, pi])",
            "fit_split": "train only",
            "validation_test": "transform only",
            "expected_e1_preprocessor_artifact_sha256": (
                bundle.get("e1_manifest", {}).get("preprocessing_artifact_sha256")
            ),
            "e1_preprocessor_sha256_verified": bundle.get("preprocessing_check", {}).get("sha256_matches_manifest"),
            "transform_only_equivalence": bundle.get("preprocessing_check", {}).get("splits"),
        },
        "partition": bundle.get("partition", {}).get("clients"),
        "partition_method": "iid_stratified",
        "client_participation": {
            "clients": [0, 1, 2], "clients_per_round": 3,
            "rounds": 5, "all_clients_every_round": True,
        },
        "aggregations": list(AGGREGATIONS),
        "optimizer": {
            "name": cfg.federated.optimizer,
            "learning_rate": cfg.federated.learning_rate,
            "local_epochs": cfg.federated.local_epochs,
            "regularization": cfg.federated.regularization,
            "multiclass_strategy": cfg.federated.multiclass_strategy,
            "C": cfg.svm.C,
            "class_weight": cfg.svm.class_weight,
        },
        "nystrom": {
            "rank": cfg.federated.n_nystrom_landmarks,
            "kernel_subsample": cfg.federated.kernel_subsample,
            "landmark_source": cfg.federated.landmark_source,
            "landmark_seed": bundle["seed"],
        },
        "quantum_kernel": {
            "implementation": "src.quantum_kernel.compute_kernel_matrix; fixed 4-qubit IQP fidelity feature map",
            "implementation_sha256": bundle.get("kernel_implementation_sha256"),
            "n_qubits_effective": 4,
            "configured_kernel_type": cfg.quantum.kernel_type,
            "configured_n_layers": cfg.quantum.n_layers,
            "kernel_type_and_n_layers_passed_as_runtime_parameters": False,
            "noise_enabled": False,
        },
        "aggregation_definitions": {
            "fed_sample": "normalized client sample-count weights only",
            "fed_class_noise": "sample count multiplied by class-coverage^0.5 and structural kernel-quality^0.5, then normalized",
        },
        "checkpoint_selection": {
            "primary": "validation fixed-9-class Macro-F1",
            "secondary": "validation Balanced Accuracy",
            "tertiary": "fewer rounds; exact ties retain earlier checkpoint",
            "test_used_for_selection": False,
        },
        "selected_validation_checkpoints": {},
        "central_control": {
            "model": "Nyström rank-16 precomputed-kernel SVC",
            "C": 5.0, "class_weight": "balanced",
            "shared_landmarks_with_federated_models": True,
            "optimization_equivalent_to_federated_sgd": False,
        },
        "legacy_cache_used": False,
        "output_directory": str(bundle["output_path"]),
        "python": platform.python_version(),
        "dependencies": {name: _version(name) for name in
                          ("numpy", "scikit-learn", "pandas", "PyYAML", "pennylane")},
        "started_utc": None,
        "finished_utc": None,
        "runtime_sec": None,
    }


def dry_run_summary(bundle: dict[str, Any]) -> dict[str, Any]:
    cfg = bundle["config"]
    return {
        "status": "PREFLIGHT_VALIDATED_NOT_RUN",
        "experiment_id": f"{EXPERIMENT_ID}_seed{bundle['seed']}",
        "config": bundle["config_relative"].as_posix(),
        "config_sha256": bundle["config_sha256"],
        "reference_v1_config_sha256": bundle.get("reference_v1_config_sha256"),
        "seed": bundle["seed"],
        "sizes": EXPECTED_SIZES,
        "artifact_paths": {key: str(bundle["clean"]["seed_dir"] / f"{name}.npz")
                           for key, name in (("train", "train"), ("validation", "validation"), ("test", "test"))},
        "artifact_sha256": bundle["clean"]["artifact_sha256"],
        "source_csv_sha256": bundle["clean"]["source_sha256"],
        "clean_manifest_sha256": bundle["clean_manifest_sha256"],
        "e1_artifacts_match": True,
        "e1_preprocessing_validation": bundle["preprocessing_check"],
        "class_names_order": CATEGORIES,
        "class_supports": bundle["clean"]["class_supports"],
        "split_overlaps": bundle["clean"]["overlaps"],
        "client_partition": bundle["partition"]["clients"],
        "federated_parameters": {
            "n_clients": cfg.federated.n_clients,
            "participation": "3/3 every round",
            "partition": "iid_stratified",
            "rank": cfg.federated.n_nystrom_landmarks,
            "kernel_subsample": cfg.federated.kernel_subsample,
            "optimizer": cfg.federated.optimizer,
            "learning_rate": cfg.federated.learning_rate,
            "local_epochs": cfg.federated.local_epochs,
            "rounds_max": cfg.federated.n_rounds,
            "regularization": cfg.federated.regularization,
            "multiclass_strategy": cfg.federated.multiclass_strategy,
        },
        "models": list(MODEL_NAMES),
        "aggregations": list(AGGREGATIONS),
        "landmark_source": "synthetic (will be generated only on execute)",
        "preprocessing_fit": "train only (will be fit only on execute)",
        "kernel_computation": "not performed during dry-run",
        "legacy_cache_used": False,
        "output": str(bundle["output_path"]),
        "output_exists": bundle["output_path"].exists(),
        "training_started": False,
        "recommended_execute_command": (
            f"{sys.executable} scripts/run_clean_e2_pilot.py --config "
            f"{bundle['config_relative'].as_posix()} --seed {bundle['seed']} "
            + ("--supervisor-revalidation " if bundle.get("supervisor_revalidation") else "")
            + f"--output {bundle['output_relative'].as_posix()} --execute"
        ),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8")
    os.replace(temp, path)


def _evaluate(y_true: np.ndarray, y_pred: np.ndarray, names: list[str],
              model_name: str) -> dict[str, Any]:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 confusion_matrix, f1_score,
                                 precision_recall_fscore_support)
    labels = np.arange(len(names))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0,
    )
    return {
        "model": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1_fixed_9": float(f1_score(y_true, y_pred, labels=labels,
                                            average="macro", zero_division=0)),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]),
                   "f1": float(f1[i]), "support": int(support[i])}
            for i, name in enumerate(names)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def execute_run(bundle: dict[str, Any]) -> None:
    """Run E2 once after explicit authorization; output is isolated and fail-closed."""
    output: Path = bundle["output_path"]
    root: Path = bundle["project_root"]
    if output.exists():
        raise PreflightError(f"Output already exists: {output}")
    if output != (root / bundle["output_relative"]).resolve(strict=False):
        raise PreflightError("Output changed after preflight")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=False, exist_ok=False)
    manifest = _base_manifest(bundle, "RUNNING")
    manifest["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _write_json(output / "run_manifest.json", manifest)
    started = time.perf_counter()
    try:
        (output / "config_snapshot.yaml").write_text(
            yaml.safe_dump(bundle["raw_config"], sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        from sklearn.svm import SVC
        from .data_pipeline import build_quantum_dataset
        from .federation import FedQKSVMServer, run_federated_experiment
        from .quantum_kernel import compute_kernel_matrix

        cfg = copy.deepcopy(bundle["config"])
        run_seed = int(bundle["seed"])
        cfg.data.random_seed = run_seed
        cfg.federated.random_seed = run_seed
        cfg.svm.random_state = run_seed
        data_dir = output / "data"
        dataset = build_quantum_dataset(
            cfg.data, seed=run_seed, results_dir=str(data_dir),
            preprocessor_save_path=str(data_dir / "preprocessor.pkl"),
        )
        names = list(dataset["class_names"])
        if names != CATEGORIES:
            raise PreflightError("Loaded dataset class order changed after preflight")
        for split, expected_size in (("train", 600), ("val", 1000), ("test", 5000)):
            if len(dataset[f"y_{split}"]) != expected_size:
                raise PreflightError(f"Unexpected encoded {split} size after clean load")

        preprocessor_hash = validate_preprocessing_hash(
            data_dir / "preprocessor.pkl",
            bundle["e1_manifest"].get("preprocessing_artifact_sha256"),
        )

        y_train = np.asarray(dataset["y_train"])
        partition = _validate_partition(y_train, seed=run_seed)
        idx_groups = partition["indices"]
        client_data = [(dataset["X_train_enc"][idx], y_train[idx]) for idx in idx_groups]
        if sum(len(y) for _, y in client_data) != len(y_train):
            raise PreflightError("Client partition lost training rows")

        server_probe = FedQKSVMServer(
            n_clients=3, n_qubits=4, C=cfg.svm.C, aggregation="fed_sample",
            max_sv=16, nystrom_ridge=cfg.federated.nystrom_ridge,
            nystrom_eigenvalue_relative_tolerance=cfg.federated.nystrom_eigenvalue_relative_tolerance,
            nystrom_eigenvalue_absolute_tolerance=cfg.federated.nystrom_eigenvalue_absolute_tolerance,
            seed=run_seed,
        )
        initial_state = server_probe.initialize(
            None, None, n_classes=len(names), landmark_source="synthetic",
            angle_min=cfg.data.angle_range_min, angle_max=cfg.data.angle_range_max,
        )
        landmarks = np.asarray(initial_state.support_vectors)
        nystrom_transform = np.asarray(initial_state.nystrom_transform)
        if landmarks.shape[0] != 16 or nystrom_transform.shape[1] != 16:
            raise PreflightError(
                "Synthetic landmark/Nyström construction did not realize rank 16"
            )
        landmark_hash = hashlib.sha256(np.ascontiguousarray(landmarks).tobytes()).hexdigest()
        transform_hash = hashlib.sha256(np.ascontiguousarray(nystrom_transform).tobytes()).hexdigest()

        def nystrom_features(X: np.ndarray) -> tuple[np.ndarray, float]:
            cross, elapsed = compute_kernel_matrix(
                X, landmarks, n_qubits=4, show_progress=False,
                desc="Clean E2 shared Nyström features",
            )
            return cross @ nystrom_transform, elapsed

        phi_train, train_kernel_sec = nystrom_features(dataset["X_train_enc"])
        phi_val, val_kernel_sec = nystrom_features(dataset["X_val_enc"])
        # The fixed central SVC has no hyperparameter/checkpoint selection; test
        # features are computed only after its fixed validation diagnostics.
        central_train_kernel = phi_train @ phi_train.T
        central_val_kernel = phi_val @ phi_train.T
        central = SVC(kernel="precomputed", C=cfg.svm.C,
                      class_weight=cfg.svm.class_weight, probability=False,
                      random_state=run_seed)
        fit_started = time.perf_counter()
        central.fit(central_train_kernel, y_train)
        central_fit_sec = time.perf_counter() - fit_started
        central_val = _evaluate(dataset["y_val"], central.predict(central_val_kernel),
                                names, "Central-Nystrom-SVC-rank16")

        results_by_method: dict[str, Any] = {}
        shared_method_records: dict[str, dict[str, Any]] = {}
        expected_initial_hash = None
        for aggregation in AGGREGATIONS:
            random.seed(run_seed)
            np.random.seed(run_seed)
            method_cfg = copy.deepcopy(cfg.federated)
            method_cfg.aggregation = aggregation
            method_dir = output / aggregation
            result = run_federated_experiment(
                client_datasets=client_data,
                X_train_enc=dataset["X_train_enc"], y_train=y_train,
                X_val_enc=dataset["X_val_enc"], y_val=dataset["y_val"],
                X_test_enc=dataset["X_test_enc"], y_test=dataset["y_test"],
                class_names=names, n_rounds=5, C=cfg.svm.C,
                aggregation=aggregation,
                privacy_mode=cfg.privacy.mode,
                kernel_subsample=64, max_sv=16, landmark_source="synthetic",
                seed=run_seed, results_dir=str(method_dir), federated_config=method_cfg,
                optimizer="sgd", local_epochs=3, learning_rate=0.20,
                regularization=0.20, multiclass_strategy="crammer_singer",
                angle_min=cfg.data.angle_range_min, angle_max=cfg.data.angle_range_max,
                select_best_validation_checkpoint=True,
                validation_tiebreak_balanced_accuracy=True,
                best_checkpoint_path=str(method_dir / "selected_validation_checkpoint.pkl"),
                checkpoint_every=1 if bundle.get("supervisor_revalidation") else 2,
                checkpoint_context={
                    "clean_seed": run_seed,
                    "clean_manifest_sha256": bundle["clean_manifest_sha256"],
                    "e1_manifest_sha256": bundle["e1_manifest_sha256"],
                    "config_sha256": bundle["config_sha256"],
                    "partition_hashes": [item["partition_sha256"] for item in partition["clients"]],
                },
            )
            child_manifest_path = method_dir / "experiment_manifest.json"
            child_manifest = json.loads(child_manifest_path.read_text(encoding="utf-8"))
            expected_dataset_fingerprint = resolve_checkpoint_dataset_fingerprint(
                result, child_manifest
            )
            if child_manifest.get("landmark_sha256") != landmark_hash:
                raise PreflightError(f"Landmark hash differs for {aggregation}")
            if child_manifest.get("nystrom_transform_sha256") != transform_hash:
                raise PreflightError(f"Nyström transform differs for {aggregation}")
            rounds = result.get("round_metrics", [])
            first_state_hash = rounds[0].get("hash_before") if rounds else None
            if expected_initial_hash is None:
                expected_initial_hash = first_state_hash
            elif first_state_hash != expected_initial_hash:
                raise PreflightError("Aggregation methods did not share identical initialization")
            shared_method_records[aggregation] = {
                "partition_hashes": [item["partition_sha256"] for item in partition["clients"]],
                "landmark_sha256": child_manifest.get("landmark_sha256"),
                "nystrom_transform_sha256": child_manifest.get("nystrom_transform_sha256"),
                "initial_state_hash": first_state_hash,
            }
            if result.get("best_validation_round") is None:
                raise PreflightError(f"Validation checkpoint was not selected for {aggregation}")
            selected_checkpoint = method_dir / "selected_validation_checkpoint.pkl"
            selected_state_hash = result.get("selected_validation_state_hash")
            try:
                state_provenance = resolve_final_test_state_provenance(result)
            except PreflightError as exc:
                raise PreflightError(f"{exc} for {aggregation}") from exc
            expected_context = {
                "clean_seed": run_seed,
                "clean_manifest_sha256": bundle["clean_manifest_sha256"],
                "e1_manifest_sha256": bundle["e1_manifest_sha256"],
                "config_sha256": bundle["config_sha256"],
                "partition_hashes": [item["partition_sha256"] for item in partition["clients"]],
            }
            checkpoint_sha, selected_payload = validate_selected_checkpoint(
                selected_checkpoint,
                expected_round=result["best_validation_round"],
                expected_state_hash=selected_state_hash,
                expected_context=expected_context,
                expected_dataset_fingerprint=expected_dataset_fingerprint,
            )
            validate_checkpoint_kernel_provenance(selected_payload, child_manifest)
            if selected_payload.get("global_state_hash") != state_provenance["selected_model_state_hash"]:
                raise PreflightError(
                    f"Selected checkpoint state hash differs from federator result for {aggregation}"
                )
            selected_config = selected_payload.get("config", {})
            if (selected_config.get("seed") != run_seed
                    or selected_config.get("aggregation") != aggregation):
                raise PreflightError(f"Selected checkpoint config does not match {aggregation}/seed{run_seed}")
            results_by_method[aggregation] = {
                "validation_selected_round": result["best_validation_round"],
                "best_validation_macro_f1_fixed_9": result.get("best_validation_macro_f1"),
                "best_validation_balanced_accuracy": result.get("best_validation_balanced_accuracy"),
                "test_metrics": result["test_metrics"],
                "round_metrics": rounds,
                "aggregation_weights": [r.get("aggregation_weights") for r in rounds],
                "client_kernel_quality": [r.get("client_kernel_quality") for r in rounds],
                "landmark_sha256": child_manifest["landmark_sha256"],
                "nystrom_transform_sha256": child_manifest["nystrom_transform_sha256"],
                "initial_state_hash": first_state_hash,
                "runtime_sec": result.get("total_time_sec"),
                "communication_bytes": result.get("total_comm_bytes"),
                "selected_checkpoint_path": str(selected_checkpoint.relative_to(output)),
                "selected_checkpoint_sha256": checkpoint_sha,
                **state_provenance,
            }

        validate_shared_method_provenance(shared_method_records)

        phi_test, test_kernel_sec = nystrom_features(dataset["X_test_enc"])
        central_test_kernel = phi_test @ phi_train.T
        central_test = _evaluate(dataset["y_test"], central.predict(central_test_kernel),
                                 names, "Central-Nystrom-SVC-rank16")
        central_test["validation_metrics"] = central_val
        central_test["fit_time_sec"] = central_fit_sec
        central_test["kernel_time_sec"] = {
            "train": train_kernel_sec, "validation": val_kernel_sec,
            "test": test_kernel_sec,
        }
        central_test["optimization_note"] = (
            "Central precomputed-kernel SVC and federated Nyström SGD use different optimization objectives."
        )
        results_by_method["central_nystrom_svc"] = central_test
        _write_json(output / "results.json", {
            "models": results_by_method,
            "shared_provenance": {
                "clean_artifacts": bundle["clean"]["artifact_sha256"],
                "preprocessing_sha256": preprocessor_hash,
                "landmark_sha256": landmark_hash,
                "nystrom_transform_sha256": transform_hash,
                "client_partition": partition["clients"],
                "initial_federated_state_hash": expected_initial_hash,
            },
        })

        manifest.update({
            "status": "COMPLETED",
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "runtime_sec": float(time.perf_counter() - started),
            "preprocessing_sha256": preprocessor_hash,
            "landmark_sha256": landmark_hash,
            "nystrom_transform_sha256": transform_hash,
            "client_partition": partition["clients"],
            "initial_federated_state_hash": expected_initial_hash,
            "selected_checkpoints": {
                method: results_by_method[method]["validation_selected_round"]
                for method in AGGREGATIONS
            },
            "selected_checkpoint_artifacts": {
                method: {
                    "path": results_by_method[method]["selected_checkpoint_path"],
                    "sha256": results_by_method[method]["selected_checkpoint_sha256"],
                    "selected_model_state_hash": results_by_method[method]["selected_model_state_hash"],
                    "final_test_model_state_hash": results_by_method[method]["final_test_model_state_hash"],
                    "selected_round": results_by_method[method]["validation_selected_round"],
                    "matches_test_state": results_by_method[method]["selected_state_matches_final_test_state"],
                } for method in AGGREGATIONS
            },
            "validation_metrics": {
                "central_nystrom_svc": central_val,
                **{
                    method: {
                        "selected_round": results_by_method[method]["validation_selected_round"],
                        "selected_macro_f1_fixed_9": results_by_method[method]["best_validation_macro_f1_fixed_9"],
                        "selected_balanced_accuracy": results_by_method[method]["best_validation_balanced_accuracy"],
                        "rounds": [
                            {"round": row.get("round"),
                             "macro_f1_fixed_9": row.get("global_val_macro_f1"),
                             "balanced_accuracy": row.get("global_val_balanced_accuracy")}
                            for row in results_by_method[method]["round_metrics"]
                        ],
                    }
                    for method in AGGREGATIONS
                },
            },
            "test_metrics": {
                method: results_by_method[method]["test_metrics"]
                for method in AGGREGATIONS
            } | {"central_nystrom_svc": central_test},
            "aggregation_weights": {
                method: results_by_method[method]["aggregation_weights"]
                for method in AGGREGATIONS
            },
        "output_files": ["config_snapshot.yaml", "run_manifest.json", "results.json",
                             "data/preprocessor.pkl"] + [
                                 f"{method}/{name}" for method in AGGREGATIONS
                                 for name in ("round_metrics.csv", "test_metrics.json", "raw_results.csv", "experiment_manifest.json", "selected_validation_checkpoint.pkl")
                             ],
        })
        _write_json(output / "run_manifest.json", manifest)
    except Exception as exc:
        manifest.update({
            "status": "FAILED",
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "runtime_sec": float(time.perf_counter() - started),
            "error_type": type(exc).__name__,
            "error": str(exc),
        })
        _write_json(output / "run_manifest.json", manifest)
        raise


def run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed clean E2 seed-123/2026 runner")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--supervisor-revalidation", action="store_true",
                        help="Explicit isolated seed-42 checkpoint provenance revalidation")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.supervisor_revalidation:
        bundle = validate_request(args.config, args.seed, args.output,
                                  supervisor_revalidation=True)
    else:
        bundle = validate_request(args.config, args.seed, args.output)
    if args.dry_run:
        print(json.dumps(dry_run_summary(bundle), indent=2, ensure_ascii=False))
        return 0
    execute_run(bundle)
    print(f"E2 clean run completed: {bundle['output_path']}")
    return 0

