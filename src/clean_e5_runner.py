"""Fail-closed E5 clean privacy-utility runner.

Importing this module is inert. The default CLI operation is a read-only
preflight; model/kernel work requires an explicit ``--execute``. This is a
single-process simulation and does not provide process isolation, secure
aggregation, or an end-to-end differential-privacy guarantee.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import logging
import os
import pickle
import platform
import random
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .clean_e1_runner import validate_clean_artifacts
from .clean_e2_runner import (
    PreflightError,
    validate_e1_artifact_match,
    validate_e1_preprocessing_artifacts,
    validate_e1_preprocessing_config,
)
from .clean_e3_runner import _partition_statistics, validate_partition_indices
from .config import CATEGORIES, PROJECT_ROOT, load_config
from .data_pipeline import dirichlet_partition

CONFIG_RELATIVE = Path("configs/e5_clean_rare_alpha1_reference.yaml")
SEEDS = (42, 123, 2026)
CONDITIONS = ("raw_off", "clip_only", "eps_0.5", "eps_1", "eps_2", "eps_5")
EPSILON_BY_CONDITION: dict[str, float | None] = {
    "raw_off": None, "clip_only": None, "eps_0.5": 0.5,
    "eps_1": 1.0, "eps_2": 2.0, "eps_5": 5.0,
}
EXPECTED_SIGMA = {
    0.5: 69.3889211455, 1.0: 36.4183752236,
    2.0: 19.0983909338, 5.0: 8.1611864312,
}
EXPECTED_PARTITIONS = {
    42: ("b397a5a0c2159a176cddcb326ba0f2d718702d4cdcc75087c905aa5cea2fc7e3", (103, 215, 282)),
    123: ("870f115855f775945af8dc5d6667e40d6401523ae7b6e01b8518a4cf15dda53d", (162, 359, 79)),
    2026: ("7747bf960c23e410daa94179d3d22a2194b3b7aeec53752c2d9024b7b1130e88", (292, 162, 146)),
}
OUTPUT_RELATIVE = {
    (seed, condition): Path("results/clean_revalidation") /
    f"e5_rare_seed{seed}_alpha1" / condition
    for seed in SEEDS for condition in CONDITIONS
}
MECHANISM_AUDIT_OUTPUT = Path(
    "results/supervisor_revision/e5_mechanism_audit/seed42_eps_0.5_attempt01"
)
MECHANISM_AUDIT_PRIVATE = Path(
    "results/supervisor_revision/e5_private_mechanism_audit/seed42_eps_0.5_attempt01"
)
DATASET_SIZES = {"train": 600, "validation": 1000, "test": 5000}
EXPECTED_FEATURES = 46
EXPECTED_MODEL_FEATURES = 4
CLIP_NORM = 1.0
TARGET_DELTA = 1e-5
N_ROUNDS = 5
CLIENTS = 3
EXPERIMENT_ID = "E5_clean_rare_alpha1_client_update_utility"
_BUNDLE_CACHE: dict[tuple[str, int, str], dict[str, Any]] = {}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def state_fingerprint(state: Any) -> str:
    """Use the same compact state fingerprint as GlobalState.to_hash (12 hex)."""
    value = state.to_hash()
    if not isinstance(value, str) or len(value) != 12:
        raise PreflightError("Model state did not provide the expected 12-character state hash")
    return value


def resolve_output_path(seed: int, condition: str, output_arg: str | Path,
                        project_root: Path = PROJECT_ROOT,
                        replicate: int | None = None,
                        mechanism_audit: bool = False) -> tuple[Path, Path]:
    if int(seed) not in SEEDS:
        raise PreflightError(f"Seed must be one of {SEEDS}")
    if condition not in CONDITIONS:
        raise PreflightError(f"Condition must be one of {CONDITIONS}")
    root = project_root.resolve(strict=True)
    if mechanism_audit:
        if (int(seed), condition) != (42, "eps_0.5") or replicate is not None:
            raise PreflightError("Mechanism audit is allowlisted only for seed 42 eps_0.5")
        expected_rel = MECHANISM_AUDIT_OUTPUT
    elif replicate is None:
        expected_rel = OUTPUT_RELATIVE[(int(seed), condition)]
    else:
        if condition not in {"eps_0.5", "eps_1", "eps_2", "eps_5"}:
            raise PreflightError("Repeated-noise runs are restricted to secure Gaussian conditions")
        if int(replicate) not in (2, 3):
            raise PreflightError("Only follow-up RNG replicates 2 and 3 are allowlisted")
        expected_rel = (Path("results/supervisor_revision/e5_noise_recheck") /
                        f"seed{int(seed)}" / condition / f"replicate_{int(replicate):02d}")
    output = Path(output_arg)
    if not output.is_absolute():
        output = root / output
    output = output.resolve(strict=False)
    expected = (root / expected_rel).resolve(strict=False)
    if output != expected:
        raise PreflightError(f"Output must exactly match the seed/condition allowlist: {expected}")
    allowed_root_rel = (
        Path("results/supervisor_revision/e5_mechanism_audit") if mechanism_audit else
        Path("results/clean_revalidation") if replicate is None else
        Path("results/supervisor_revision/e5_noise_recheck")
    )
    allowed_root = (root / allowed_root_rel).resolve(strict=False)
    try:
        output.relative_to(allowed_root)
    except ValueError as exc:
        raise PreflightError("Output resolves outside clean_revalidation") from exc
    if output.exists():
        raise PreflightError(f"Output already exists; refusing overwrite/resume: {output}")
    return output, expected_rel


def _validate_config(config_arg: str | Path, seed: int, condition: str,
                     output_arg: str | Path, project_root: Path,
                     replicate: int | None = None,
                     mechanism_audit: bool = False) -> dict[str, Any]:
    root = project_root.resolve(strict=True)
    if int(seed) not in SEEDS:
        raise PreflightError(f"Seed must be one of {SEEDS}")
    if condition not in CONDITIONS:
        raise PreflightError(f"Condition must be one of {CONDITIONS}")
    config_path = Path(config_arg)
    if not config_path.is_absolute():
        config_path = root / config_path
    config_path = config_path.resolve(strict=True)
    expected_config = (root / CONFIG_RELATIVE).resolve(strict=False)
    if config_path != expected_config:
        raise PreflightError(f"Only the frozen E5 config is accepted: {expected_config}")
    output_path, output_relative = resolve_output_path(
        seed, condition, output_arg, root, replicate, mechanism_audit
    )
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = load_config(str(config_path))
    if not isinstance(raw, dict) or raw.get("name") != "e5_clean_rare_alpha1_reference":
        raise PreflightError("E5 config name/schema is not the frozen reference")
    if list(raw.get("seeds", [])) != list(SEEDS) or list(cfg.seeds) != list(SEEDS):
        raise PreflightError("E5 config seed allowlist differs from frozen protocol")
    if list(raw.get("e5_reference", {}).get("conditions", [])) != list(CONDITIONS):
        raise PreflightError("E5 condition allowlist differs from frozen protocol")
    if raw.get("e5_reference", {}).get("use_legacy_sampling_or_cache") is not False:
        raise PreflightError("Legacy sampling/cache must be explicitly disabled")
    expected_data = {
        "n_train_quantum": 600, "n_val_quantum": 1000,
        "n_test_quantum": 5000, "n_train_classical": 600,
        "n_test_classical": 5000, "task": "multiclass",
        "clean_protocol": "rare_class", "clean_data_dir": "results/clean_data_validation",
        "n_pca_components": 4, "angle_range_min": 0.0,
        "angle_range_max": 3.14159265358979, "pca_random_state": 42,
    }
    for key, expected in expected_data.items():
        actual = getattr(cfg.data, key)
        if actual != expected:
            raise PreflightError(f"Unexpected data.{key}: {actual!r}; expected {expected!r}")
    if any(str(raw.get("data", {}).get(key, "")).strip() for key in ("train_csv", "val_csv", "test_csv")):
        raise PreflightError("Clean E5 config must not enable legacy CSV loading")
    expected_quantum = {"n_qubits": 4, "n_layers": 2, "kernel_type": "iqp_zzfm",
                        "noise_enabled": False, "n_shots": 64}
    for key, expected in expected_quantum.items():
        if getattr(cfg.quantum, key) != expected:
            raise PreflightError(f"Unexpected quantum.{key}: {getattr(cfg.quantum, key)!r}")
    expected_svm = {"C": 5.0, "class_weight": "balanced", "probability": False}
    for key, expected in expected_svm.items():
        if getattr(cfg.svm, key) != expected:
            raise PreflightError(f"Unexpected svm.{key}: {getattr(cfg.svm, key)!r}")
    expected_federated = {
        "n_clients": 3, "n_rounds": 5, "client_fraction": 1.0,
        "partition_type": "dirichlet", "dirichlet_alpha": 1.0,
        "aggregation": "uniform", "optimizer": "sgd", "local_epochs": 3,
        "learning_rate": 0.20, "regularization": 0.20,
        "multiclass_strategy": "crammer_singer", "kernel_sharing": "nystrom",
        "n_nystrom_landmarks": 16, "landmark_source": "synthetic",
        "kernel_subsample": 64, "nystrom_ridge": 1e-6,
        "nystrom_eigenvalue_relative_tolerance": 1e-8,
        "nystrom_eigenvalue_absolute_tolerance": 1e-10,
        "checkpoint_every": 0, "random_client_selection": False,
        "proximal_mu": 0.0,
    }
    for key, expected in expected_federated.items():
        actual = getattr(cfg.federated, key)
        if actual != expected:
            raise PreflightError(f"Unexpected federated.{key}: {actual!r}; expected {expected!r}")
    if list(raw.get("e5_reference", {}).get("seeds", [])) != list(SEEDS):
        raise PreflightError("E5 reference seed list differs from frozen protocol")
    ref = raw["e5_reference"]
    for key, expected in {"alpha": 1.0, "target_delta": TARGET_DELTA,
                          "clipping_norm": CLIP_NORM, "rounds": N_ROUNDS,
                          "gaussian_mechanism": "analytic_gaussian",
                          "composition": "basic", "partition_method": "classwise_dirichlet",
                          "aggregation": "uniform", "all_clients_every_round": True}.items():
        if ref.get(key) != expected:
            raise PreflightError(f"Frozen e5_reference.{key} mismatch")
    if cfg.privacy.mode != "locality" or float(cfg.privacy.dp_clip_norm) != CLIP_NORM:
        raise PreflightError("Config privacy defaults drifted from the explicit E5 dispatch contract")
    return {"root": root, "config_path": config_path, "config_sha256": sha256_file(config_path),
            "raw_config": raw, "config": cfg, "seed": int(seed), "condition": condition,
            "output_path": output_path, "output_relative": output_relative,
            "replicate": int(replicate) if replicate is not None else 1,
            "mechanism_audit": bool(mechanism_audit),
            "private_telemetry_path": (root / MECHANISM_AUDIT_PRIVATE / "telemetry.dpapi")
            if mechanism_audit else None}


def _validate_clean_bundle(base: dict[str, Any]) -> dict[str, Any]:
    root, seed, cfg = base["root"], base["seed"], base["config"]
    cache_key = (str(root), seed, base["config_sha256"])
    cached = _BUNDLE_CACHE.get(cache_key)
    if cached is not None:
        # Reuse only the expensive seed-level verification products. Request
        # routing fields (condition/output) must always come from this call.
        return {**cached, **base}
    clean = validate_clean_artifacts(cfg, seed, root, expected_features=EXPECTED_FEATURES,
                                     expected_test_support=None)
    clean_manifest_sha = sha256_file(clean["manifest_path"])
    e1_path = root / "results" / "clean_revalidation" / f"e1_rare_seed{seed}" / "run_manifest.json"
    if not e1_path.is_file():
        raise PreflightError(f"Completed clean E1 reference manifest missing: {e1_path}")
    e1 = json.loads(e1_path.read_text(encoding="utf-8"))
    if int(e1.get("seed", -1)) != seed or e1.get("status") != "COMPLETED":
        raise PreflightError("E1 clean manifest seed/status mismatch")
    if e1.get("protocol") != "rare_class":
        raise PreflightError("E5 requires the E1 rare-class clean reference")
    validate_e1_artifact_match(clean, e1, clean_manifest_sha, seed)
    validate_e1_preprocessing_config(cfg, e1)
    preprocessing = validate_e1_preprocessing_artifacts(clean, e1, root, seed)
    encoded_path = root / "results" / "clean_revalidation" / f"e1_rare_seed{seed}" / "data" / "clean_encoded_splits.npz"
    if not encoded_path.is_file():
        raise PreflightError("E1 encoded split artifact is missing")
    encoded = np.load(encoded_path, allow_pickle=False)
    expected_names = {"train": "Ztr", "validation": "Zv", "test": "Zte"}
    expected_labels = {"train": "ytr", "validation": "yv", "test": "yte"}
    X: dict[str, np.ndarray] = {}
    y: dict[str, np.ndarray] = {}
    for split in ("train", "validation", "test"):
        X[split] = np.asarray(encoded[expected_names[split]], dtype=float)
        y[split] = np.asarray(encoded[expected_labels[split]], dtype=int)
        if X[split].shape != (DATASET_SIZES[split], EXPECTED_MODEL_FEATURES):
            raise PreflightError(f"E1 encoded {split} shape does not match clean protocol")
        if y[split].shape != (DATASET_SIZES[split],) or not np.isfinite(X[split]).all():
            raise PreflightError(f"E1 encoded {split} contains invalid data")
        if not np.array_equal(y[split], clean["encoded_labels"][split]):
            raise PreflightError(f"E1 encoded {split} labels differ from verified clean labels")
    if encoded["names"].tolist() != CATEGORIES:
        raise PreflightError("E1 encoded class order differs from fixed nine-class order")

    e3_path = root / "results" / "clean_revalidation" / f"e3_rare_seed{seed}_alpha1" / "run_manifest.json"
    if not e3_path.is_file():
        raise PreflightError("Completed E3 alpha=1 manifest is required as read-only partition/map reference")
    e3 = json.loads(e3_path.read_text(encoding="utf-8"))
    if e3.get("status") != "COMPLETED" or int(e3.get("seed", -1)) != seed or float(e3.get("alpha", -1)) != 1.0:
        raise PreflightError("E3 alpha=1 reference manifest status/seed/alpha mismatch")
    e1_sha = sha256_file(e1_path)
    if e3.get("clean_manifest_sha256") != clean_manifest_sha or e3.get("e1_manifest_sha256") != e1_sha:
        raise PreflightError("E3 alpha=1 reference does not use this seed's clean/E1 manifests")
    if e3.get("data_artifact_sha256") != clean["artifact_sha256"]:
        raise PreflightError("E3 alpha=1 clean NPZ fingerprints differ")
    if e3.get("preprocessing_sha256") != preprocessing["preprocessor_sha256"]:
        raise PreflightError("E3 alpha=1 preprocessing hash differs from E1")

    sentinel = np.arange(len(y["train"]), dtype=np.int64)[:, None]
    with _suppress_project_logs():
        _, pinfo = dirichlet_partition(sentinel, y["train"], n_clients=CLIENTS,
                                       alpha=1.0, seed=seed, class_names=CATEGORIES)
    indices = [np.asarray(ix, dtype=int) for ix in pinfo["indices_by_client"]]
    validate_partition_indices(indices, len(y["train"]))
    partition = _partition_statistics(y["train"], indices, 1.0, seed, pinfo)
    expected_fp, expected_sizes = EXPECTED_PARTITIONS[seed]
    if partition["partition_fingerprint_sha256"] != expected_fp:
        raise PreflightError("Regenerated E5 partition fingerprint differs from frozen E3 alpha=1 reference")
    sizes = tuple(int(r["n_samples"]) for r in partition["clients"])
    if sizes != expected_sizes:
        raise PreflightError("Regenerated E5 client partition sizes differ from frozen reference")
    if partition["partition_fingerprint_sha256"] != e3.get("partition", {}).get("partition_fingerprint_sha256"):
        raise PreflightError("E3 manifest partition fingerprint differs from deterministic E5 partition")
    methods = e3.get("method_provenance", {})
    if set(methods) != {"fed_sample", "fed_class_noise"}:
        raise PreflightError("E3 aggregation provenance is incomplete")
    shared = {}
    for field in ("partition_fingerprint", "landmark_sha256", "nystrom_transform_sha256", "initial_state_hash"):
        vals = {str(methods[name].get(field)) for name in methods}
        if len(vals) != 1 or "None" in vals:
            raise PreflightError(f"E3 aggregation references do not share valid {field}")
        shared[field] = next(iter(vals))
    if shared["partition_fingerprint"] != expected_fp:
        raise PreflightError("E3 method-level partition provenance mismatch")
    e3_results_path = e3_path.parent / "results.json"
    if not e3_results_path.is_file():
        raise PreflightError("E3 alpha=1 read-only result provenance file is missing")
    if e3.get("results_sha256") != sha256_file(e3_results_path):
        raise PreflightError("E3 alpha=1 result provenance file hash mismatch")
    e3_results = json.loads(e3_results_path.read_text(encoding="utf-8"))
    if e3_results.get("shared_provenance") != shared:
        raise PreflightError("E3 result and root-manifest shared provenance differ")
    e3_ranks = set()
    for method_name in ("fed_sample", "fed_class_noise"):
        round_rows = e3_results.get("methods", {}).get(method_name, {}).get("round_metrics", [])
        if not round_rows:
            raise PreflightError(f"E3 {method_name} lacks recorded effective Nyström rank")
        e3_ranks.update(int(row.get("nystrom_rank", -1)) for row in round_rows)
    if e3_ranks != {16}:
        raise PreflightError("E3 alpha=1 effective Nyström rank is not consistently 16")
    shared["nystrom_rank"] = 16

    bundle = {
        **base, "clean": clean, "clean_manifest_sha256": clean_manifest_sha,
        "e1_manifest": e1, "e1_manifest_path": e1_path,
        "e1_manifest_sha256": e1_sha, "preprocessing": preprocessing,
        "encoded_path": encoded_path, "encoded_sha256": sha256_file(encoded_path),
        "X": X, "y": y, "e3_manifest": e3, "e3_manifest_sha256": sha256_file(e3_path),
        "partition_indices": indices, "partition": partition,
        "e3_shared_provenance": shared, "legacy_cache_used": False,
    }
    _BUNDLE_CACHE[cache_key] = bundle
    return bundle


def _accounting(condition: str) -> dict[str, Any]:
    epsilon = EPSILON_BY_CONDITION[condition]
    if epsilon is None:
        if condition == "raw_off":
            return {"dispatch": "locality", "clipping": False, "gaussian_noise": False,
                    "target_epsilon": None, "target_delta": None, "privacy_accounting": None,
                    "clip_norm": None, "sigma": None, "rng_mode": None}
        return {"dispatch": "clip", "clipping": True, "gaussian_noise": False,
                "target_epsilon": None, "target_delta": None, "privacy_accounting": None,
                "clip_norm": CLIP_NORM, "sigma": None, "rng_mode": None}
    from .federation import calibrate_analytic_gaussian_sigma
    per_epsilon, per_delta = float(epsilon) / N_ROUNDS, TARGET_DELTA / N_ROUNDS
    sigma = float(calibrate_analytic_gaussian_sigma(per_epsilon, per_delta, 2.0 * CLIP_NORM))
    expected = EXPECTED_SIGMA[float(epsilon)]
    if not np.isclose(sigma, expected, rtol=0.0, atol=2e-9):
        raise PreflightError(f"Analytic Gaussian sigma drift for target epsilon {epsilon}: {sigma}")
    return {"dispatch": "dp", "clipping": True, "gaussian_noise": True,
            "target_epsilon": float(epsilon), "target_delta": TARGET_DELTA,
            "rounds": N_ROUNDS, "per_round_epsilon": per_epsilon,
            "per_round_delta": per_delta, "composition": "basic",
            "mechanism": "analytic_gaussian", "privacy_unit": "fixed_client_model_update_transcript",
            "adjacency": "replacement_of_one_fixed_client_training_dataset",
            "clip_norm": CLIP_NORM, "sensitivity_upper_bound": 2.0 * CLIP_NORM,
            "sigma": sigma, "rng_mode": "secure_os_backed_SystemRandom",
            "sampling_amplification": False,
            "formal_end_to_end_dp_guarantee": False}


def client_privacy_settings(condition: str) -> dict[str, Any]:
    """Map the frozen public condition ID to the existing client mechanism."""
    accounting = _accounting(condition)
    mode = accounting["dispatch"]
    return {
        "privacy_mode": {"locality": "locality", "clip": "clip", "dp": "dp"}[mode],
        "dp_epsilon": accounting["target_epsilon"] if mode == "dp" else float("inf"),
        "dp_delta": TARGET_DELTA,
        "dp_clip_norm": CLIP_NORM,
        "dp_rounds": N_ROUNDS,
        "dp_randomness_mode": "secure" if mode == "dp" else None,
    }


def validate_request(config_arg: str | Path, seed: int, condition: str,
                     output_arg: str | Path, project_root: Path = PROJECT_ROOT,
                     replicate: int | None = None,
                     mechanism_audit: bool = False) -> dict[str, Any]:
    base = _validate_config(config_arg, seed, condition, output_arg, project_root,
                            replicate, mechanism_audit)
    if mechanism_audit:
        from SUPERVISOR_REVISION.private_audit_store import prepare_private_directory
        private_dir = base["root"] / MECHANISM_AUDIT_PRIVATE
        if not private_dir.is_dir() or any(private_dir.iterdir()):
            raise PreflightError("Restricted mechanism audit directory must exist and be empty")
        try:
            prepare_private_directory(private_dir, create=False)
        except Exception as exc:
            raise PreflightError("Restricted DPAPI/ACL audit storage validation failed") from exc
    bundle = _validate_clean_bundle(base)
    bundle = {**bundle, "accounting": _accounting(condition)}
    return bundle


def dry_run_summary(bundle: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "PREFLIGHT_VALIDATED_NOT_RUN",
        "experiment_id": EXPERIMENT_ID,
        "seed": bundle["seed"], "condition": bundle["condition"],
        "noise_replicate": bundle.get("replicate", 1),
        "config_path": CONFIG_RELATIVE.as_posix(), "config_sha256": bundle["config_sha256"],
        "output": bundle["output_relative"].as_posix(),
        "output_exists": False,
        "clean_manifest_sha256": bundle["clean_manifest_sha256"],
        "clean_npz_sha256": bundle["clean"]["artifact_sha256"],
        "source_csv_sha256": bundle["clean"]["source_sha256"],
        "feature_schema_sha256": sha256_json(
            bundle["clean"]["manifest"].get("source_files", {}).get("feature_names", [])
        ),
        "split_overlaps": bundle["clean"]["overlaps"],
        "e1_manifest_sha256": bundle["e1_manifest_sha256"],
        "e1_preprocessor_sha256": bundle["preprocessing"]["preprocessor_sha256"],
        "e1_encoded_sha256": bundle["encoded_sha256"],
        "e3_alpha1_manifest_sha256": bundle["e3_manifest_sha256"],
        "partition_fingerprint_sha256": bundle["partition"]["partition_fingerprint_sha256"],
        "n_clients": CLIENTS, "alpha": 1.0,
        "aggregation": "uniform_equal_client_weights_1_over_3",
        "class_order": CATEGORIES,
        "model_input_shape": ["split-specific row count", EXPECTED_MODEL_FEATURES],
        "privacy_dispatch": bundle["accounting"],
        "checkpoint_policy": "validation fixed-9 Macro-F1, then BA, then earlier round; immutable, hash-verified; test after selection",
        "sensitive_client_diagnostics_persisted": False,
        "restricted_mechanism_audit_enabled": bool(bundle.get("mechanism_audit", False)),
        "legacy_cache_used": False,
        "training_started": False, "kernel_computed": False,
        "landmarks_generated": False, "output_created": False,
        "execute_command": (
            f"{sys.executable} scripts/run_clean_e5.py --config {CONFIG_RELATIVE.as_posix()} "
            f"--seed {bundle['seed']} --condition {bundle['condition']} "
            + (f"--replicate {bundle['replicate']} " if bundle.get("replicate", 1) > 1 else "")
            + f"--output {bundle['output_relative'].as_posix()} --execute"
        ),
    }


def dry_run_matrix(project_root: Path = PROJECT_ROOT) -> list[dict[str, Any]]:
    rows = []
    for seed in SEEDS:
        for condition in CONDITIONS:
            output = OUTPUT_RELATIVE[(seed, condition)]
            try:
                bundle = validate_request(CONFIG_RELATIVE, seed, condition, output, project_root)
                row = {"seed": seed, "condition": condition, "status": "PASS",
                       "config_sha256": bundle["config_sha256"],
                       "partition_fingerprint_sha256": bundle["partition"]["partition_fingerprint_sha256"],
                       "privacy_dispatch": {
                           "dispatch": bundle["accounting"]["dispatch"],
                           "target_epsilon": bundle["accounting"]["target_epsilon"],
                           "target_delta": bundle["accounting"]["target_delta"],
                           "sigma": bundle["accounting"]["sigma"],
                           "clipping": bundle["accounting"]["clipping"],
                           "gaussian_noise": bundle["accounting"]["gaussian_noise"],
                       },
                       "output": output.as_posix(), "training_started": False,
                       "output_created": False}
            except Exception as exc:
                row = {"seed": seed, "condition": condition, "status": "FAIL",
                       "error_type": type(exc).__name__, "training_started": False,
                       "output_created": False}
            rows.append(row)
    return rows


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite immutable artifact: {path}")
        os.rename(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


@contextmanager
def _suppress_project_logs():
    """Prevent client/partition/kernel diagnostics from reaching logs."""
    from . import data_pipeline, federation, quantum_kernel
    loggers = {id(module.log): module.log for module in (data_pipeline, federation, quantum_kernel)}
    previous = {key: logger.level for key, logger in loggers.items()}
    for logger in loggers.values():
        logger.setLevel(logging.CRITICAL + 1)
    try:
        yield
    finally:
        for key, logger in loggers.items():
            logger.setLevel(previous[key])


_suppress_federation_logs = _suppress_project_logs


def _metrics_from_confusion(matrix: np.ndarray) -> dict[str, Any]:
    cm = np.asarray(matrix, dtype=np.int64)
    if cm.shape != (len(CATEGORIES), len(CATEGORIES)) or np.any(cm < 0):
        raise PreflightError("Aggregate confusion matrix has invalid shape or counts")
    total = int(cm.sum())
    if total <= 0:
        raise PreflightError("Aggregate evaluation has no samples")
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    # Fixed-9 convention counts unsupported and unpredicted taxonomy classes as zero.
    fixed_f1 = float(np.mean(f1))
    weighted_f1 = float(np.dot(f1, support) / total)
    active = support > 0
    per_class = {}
    for i, name in enumerate(CATEGORIES):
        per_class[name] = {
            "precision": float(precision[i]) if predicted[i] else None,
            "recall": float(recall[i]) if support[i] else None,
            "f1": float(f1[i]) if support[i] or predicted[i] else None,
            "support": int(support[i]),
        }
    return {
        "accuracy": float(tp.sum() / total),
        "balanced_accuracy": float(recall[active].mean()),
        "macro_f1_fixed_9": fixed_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "n_test": total,
    }


def _state_hash_bytes(path: Path) -> str:
    return sha256_file(path)


def execute_run(bundle: dict[str, Any]) -> dict[str, Any]:
    """Run one E5 arm. Only the CLI --execute path calls this function."""
    output: Path = bundle["output_path"]
    root: Path = bundle["root"]
    if output.exists() or output != (root / bundle["output_relative"]).resolve(strict=False):
        raise PreflightError("E5 output changed after preflight; refusing execution")
    private_store = None
    if bundle.get("mechanism_audit"):
        from SUPERVISOR_REVISION.private_audit_store import prepare_private_directory
        private_dir = (root / MECHANISM_AUDIT_PRIVATE).resolve(strict=False)
        prepare_private_directory(private_dir, create=not private_dir.exists())
        private_store = bundle["private_telemetry_path"]
        if private_store.exists() or any(private_dir.iterdir()):
            raise PreflightError("Restricted E5 audit store is not empty; refusing overwrite/resume")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=False, exist_ok=False)
    condition, seed = bundle["condition"], bundle["seed"]
    config = bundle["config"]
    accounting = bundle["accounting"]
    started = time.perf_counter()
    manifest: dict[str, Any] = {
        "experiment_id": f"{EXPERIMENT_ID}_seed{seed}_{condition}_rep{bundle.get('replicate', 1):02d}",
        "status": "RUNNING", "seed": seed, "condition": condition,
        "noise_replicate": bundle.get("replicate", 1),
        "protocol": "rare_class_clean", "config_sha256": bundle["config_sha256"],
        "clean_manifest_sha256": bundle["clean_manifest_sha256"],
        "clean_npz_sha256": bundle["clean"]["artifact_sha256"],
        "source_csv_sha256": bundle["clean"]["source_sha256"],
        "e1_manifest_sha256": bundle["e1_manifest_sha256"],
        "e1_preprocessor_sha256": bundle["preprocessing"]["preprocessor_sha256"],
        "e1_encoded_sha256": bundle["encoded_sha256"],
        "e3_alpha1_manifest_sha256": bundle["e3_manifest_sha256"],
        "partition_fingerprint_sha256": bundle["partition"]["partition_fingerprint_sha256"],
        "legacy_cache_used": False, "test_used_for_checkpoint_selection": False,
        "privacy_dispatch": accounting,
        "privacy_scope_warning": "Update perturbation accounting only; no end-to-end DP or secure aggregation claim.",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "restricted_mechanism_audit": bool(bundle.get("mechanism_audit", False)),
    }
    _write_json_atomic(output / "run_manifest.json", manifest)
    try:
        (output / "config_snapshot.yaml").write_text(
            yaml.safe_dump(bundle["raw_config"], sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        from . import federation
        from .federation import (
            ClientContribution, FedQKSVMClient, FedQKSVMServer,
            _evaluation_report_wire_roundtrip, _partition_evaluation_data,
            _sum_confusion_matrices, persist_validation_checkpoint,
            validation_checkpoint_is_better,
        )

        X_train, y_train = bundle["X"]["train"], bundle["y"]["train"]
        X_val, y_val = bundle["X"]["validation"], bundle["y"]["validation"]
        X_test, y_test = bundle["X"]["test"], bundle["y"]["test"]
        partitions = bundle["partition_indices"]
        client_datasets = [(X_train[ix], y_train[ix]) for ix in partitions]
        if len(client_datasets) != CLIENTS or sum(len(labels) for _, labels in client_datasets) != len(y_train):
            raise PreflightError("Client partition does not cover all train rows")

        # This signature matches federation.py's current dataset-fingerprint order.
        data_digest = hashlib.sha256()
        for values in (X_train, y_train, X_val, y_val, X_test, y_test, None):
            if values is None:
                data_digest.update(b"none")
            else:
                arr = np.ascontiguousarray(values)
                data_digest.update(str(arr.shape).encode("ascii"))
                data_digest.update(arr.dtype.str.encode("ascii"))
                data_digest.update(arr.tobytes())
        for X_client, y_client in client_datasets:
            for values in (X_client, y_client):
                arr = np.ascontiguousarray(values)
                data_digest.update(str(arr.shape).encode("ascii"))
                data_digest.update(arr.dtype.str.encode("ascii"))
                data_digest.update(arr.tobytes())
        dataset_fp = data_digest.hexdigest()

        privacy = client_privacy_settings(condition)
        val_clients = _partition_evaluation_data(X_val, y_val, CLIENTS, seed + 71)
        test_clients = _partition_evaluation_data(X_test, y_test, CLIENTS, seed + 97)
        server = FedQKSVMServer(
            n_clients=CLIENTS, n_qubits=4, C=config.svm.C,
            aggregation="uniform", class_weight_exp=0.0, noise_weight_exp=0.0,
            max_sv=16, nystrom_ridge=config.federated.nystrom_ridge,
            nystrom_eigenvalue_relative_tolerance=config.federated.nystrom_eigenvalue_relative_tolerance,
            nystrom_eigenvalue_absolute_tolerance=config.federated.nystrom_eigenvalue_absolute_tolerance,
            seed=seed,
        )
        random.seed(seed)
        np.random.seed(seed)
        with _suppress_project_logs():
            initial_state = server.initialize(
                None, None, n_init=16, n_classes=len(CATEGORIES), landmark_source="synthetic",
                angle_min=config.data.angle_range_min, angle_max=config.data.angle_range_max,
            )
        if int(initial_state.global_coefficients.shape[0]) != int(bundle["e3_shared_provenance"]["nystrom_rank"]):
            raise PreflightError("Computed Nyström rank differs from E3 alpha=1 reference")
        landmark_hash = hashlib.sha256(np.ascontiguousarray(initial_state.support_vectors).tobytes()).hexdigest()
        transform_hash = hashlib.sha256(np.ascontiguousarray(initial_state.nystrom_transform).tobytes()).hexdigest()
        if landmark_hash != bundle["e3_shared_provenance"]["landmark_sha256"]:
            raise PreflightError("Computed synthetic landmark fingerprint differs from E3 reference")
        if transform_hash != bundle["e3_shared_provenance"]["nystrom_transform_sha256"]:
            raise PreflightError("Computed Nyström transform fingerprint differs from E3 reference")
        initial_state_hash = state_fingerprint(initial_state)
        if initial_state_hash != bundle["e3_shared_provenance"]["initial_state_hash"]:
            raise PreflightError("Initial classifier/model state differs from E3 alpha=1 reference")

        clients = []
        with _suppress_project_logs():
            for client_id, ((Xc, yc), (Xv, yv), (Xt, yt)) in enumerate(zip(client_datasets, val_clients, test_clients)):
                clients.append(FedQKSVMClient(
                    client_id=client_id, X_local_enc=Xc, y_local=yc, n_qubits=4,
                    C=config.svm.C, kernel_subsample=64, noise_cfg=None,
                    **privacy, class_names=CATEGORIES,
                    seed=seed + client_id, optimizer="sgd", local_epochs=3,
                    learning_rate=0.20, regularization=0.20,
                    multiclass_strategy="crammer_singer", min_class_count_to_share=5,
                    X_validation_local=Xv, y_validation_local=yv,
                    X_test_local=Xt, y_test_local=yt,
                    mechanism_audit_enabled=bool(bundle.get("mechanism_audit", False)),
                ))

        selected_state = None
        selected_round = None
        best_f1, best_ba = -1.0, -1.0
        round_rows: list[dict[str, Any]] = []
        private_update_telemetry: list[dict[str, Any]] = []
        with _suppress_federation_logs():
            for round_num in range(1, N_ROUNDS + 1):
                round_started = time.perf_counter()
                contributions = []
                for client in clients:
                    contribution = client.local_round(server.global_state, round_num)
                    if bundle.get("mechanism_audit"):
                        audit = getattr(client, "_last_dp_diagnostics", {}).get("mechanism_audit")
                        if not isinstance(audit, dict):
                            raise PreflightError("Opt-in mechanism telemetry missing from a client update")
                        private_update_telemetry.append(dict(audit))
                    wire = contribution.serialize_for_server(min_class_count_to_share=5)
                    server_contribution = ClientContribution.from_wire_payload(
                        pickle.loads(wire), upload_bytes=len(wire)
                    )
                    contributions.append(server_contribution)
                new_state, round_metrics = server.aggregate(contributions, round_num)
                weights = np.asarray(round_metrics["aggregation_weights"], dtype=float)
                if len(weights) != CLIENTS or not np.allclose(weights, np.full(CLIENTS, 1.0 / CLIENTS), rtol=0.0, atol=1e-15):
                    raise PreflightError("Uniform aggregation did not assign 1/3 to every client")

                val_reports_local = [client.evaluate_local_split(new_state, "validation") for client in clients]
                val_reports = [_evaluation_report_wire_roundtrip(report) for report in val_reports_local]
                val_cm = _sum_confusion_matrices(val_reports, len(CATEGORIES))
                if val_cm is None or int(val_cm.sum()) != DATASET_SIZES["validation"]:
                    raise PreflightError("Validation aggregate does not cover the fixed validation set")
                val_bytes = sum(int(row.get("report_upload_bytes", 0)) for row in val_reports)
                server.record_local_evaluation(round_metrics, "validation", val_cm, val_bytes)
                # The shared federation helper's historical Macro-F1 excludes
                # classes absent from both truth and prediction. E5's frozen
                # selection metric is explicitly fixed-9, so compute it here.
                val_metrics = _metrics_from_confusion(val_cm)
                current_f1 = float(val_metrics["macro_f1_fixed_9"])
                current_ba = float(val_metrics["balanced_accuracy"])
                if validation_checkpoint_is_better(
                    current_f1, current_ba, best_f1, best_ba,
                    tie_break_balanced_accuracy=True,
                ):
                    best_f1, best_ba, selected_round = current_f1, current_ba, round_num
                    selected_state = copy.deepcopy(new_state)
                    # Do not serialize server's per-client diagnostic round history.
                    selected_state.round_metrics = []
                round_rows.append({
                    "round": round_num,
                    "validation_macro_f1_fixed_9": current_f1,
                    "validation_balanced_accuracy": current_ba,
                    "aggregation_weights": [float(x) for x in weights],
                    "effective_nystrom_rank": int(new_state.global_coefficients.shape[0]),
                    "round_upload_bytes": int(round_metrics["round_upload_bytes"]),
                    "round_download_bytes": int(round_metrics["round_download_bytes"]),
                    "total_communication_bytes": int(round_metrics["total_comm_bytes"]),
                    "round_runtime_sec": float(time.perf_counter() - round_started),
                })
        if selected_state is None or selected_round is None:
            raise PreflightError("Validation did not select a checkpoint")
        selected_hash = state_fingerprint(selected_state)
        context = {
            "experiment_id": manifest["experiment_id"], "seed": seed,
            "condition": condition, "config_sha256": bundle["config_sha256"],
            "clean_manifest_sha256": bundle["clean_manifest_sha256"],
            "e1_manifest_sha256": bundle["e1_manifest_sha256"],
            "e1_preprocessor_sha256": bundle["preprocessing"]["preprocessor_sha256"],
            "dataset_fingerprint_sha256": dataset_fp,
            "partition_fingerprint_sha256": bundle["partition"]["partition_fingerprint_sha256"],
            "landmark_sha256": landmark_hash,
            "nystrom_transform_sha256": transform_hash,
            "initial_model_state_hash": initial_state_hash,
        }
        checkpoint_path = output / f"selected_validation_checkpoint_round_{selected_round:02d}.pkl"
        checkpoint_payload = {
            "round": int(selected_round), "global_state": selected_state,
            "global_state_hash": selected_hash,
            "validation_macro_f1_fixed_9": float(best_f1),
            "validation_balanced_accuracy": float(best_ba),
            "context": context,
        }
        persist_validation_checkpoint(str(checkpoint_path), checkpoint_payload)
        checkpoint_sha = sha256_file(checkpoint_path)
        if len(checkpoint_sha) != 64:
            raise PreflightError("Checkpoint file SHA-256 is invalid")
        with checkpoint_path.open("rb") as stream:
            loaded_checkpoint = pickle.load(stream)
        if loaded_checkpoint.get("context") != context or int(loaded_checkpoint.get("round", -1)) != selected_round:
            raise PreflightError("Persisted E5 checkpoint provenance/round mismatch")
        final_state = loaded_checkpoint["global_state"]
        if state_fingerprint(final_state) != selected_hash:
            raise PreflightError("Persisted selected model state hash mismatch")

        # Test is first accessed after the validation selection and checkpoint are locked.
        with _suppress_project_logs():
            test_reports_local = [client.evaluate_local_split(final_state, "test") for client in clients]
        test_reports = [_evaluation_report_wire_roundtrip(report) for report in test_reports_local]
        test_cm = _sum_confusion_matrices(test_reports, len(CATEGORIES))
        if test_cm is None or int(test_cm.sum()) != DATASET_SIZES["test"]:
            raise PreflightError("Test aggregate does not cover the fixed test set")
        test_report_bytes = sum(int(row.get("report_upload_bytes", 0)) for row in test_reports)
        test_accounting: dict[str, Any] = {}
        server.record_local_evaluation(test_accounting, "test", test_cm, test_report_bytes)
        test_metrics = _metrics_from_confusion(test_cm)
        total_runtime = float(time.perf_counter() - started)
        training_runtime = float(sum(row["round_runtime_sec"] for row in round_rows))
        communication_bytes = int(server.cumulative_upload_bytes + server.cumulative_download_bytes)
        final_test_hash = state_fingerprint(final_state)
        if selected_hash != final_test_hash:
            raise PreflightError("Final test used a different state from the validation-selected checkpoint")

        results = {
            "experiment_id": manifest["experiment_id"], "seed": seed,
            "condition": condition, "class_order": CATEGORIES,
            "test_metrics": test_metrics,
            "validation_selected": {
                "round": int(selected_round), "macro_f1_fixed_9": float(best_f1),
                "balanced_accuracy": float(best_ba),
                "selected_model_state_hash_12": selected_hash,
            },
            "round_metrics": round_rows,
            "privacy_dispatch": accounting,
            "communication": {
                "upload_bytes": int(server.cumulative_upload_bytes),
                "download_bytes": int(server.cumulative_download_bytes),
                "total_bytes": communication_bytes,
                "measurement": "serialized in-process message accounting; not a physical network measurement",
            },
            "runtime": {"training_rounds_sec_sum": training_runtime,
                        "end_to_end_sec": total_runtime},
            "checkpoint": {
                "path": checkpoint_path.name, "file_sha256": checkpoint_sha,
                "selected_model_state_hash_12": selected_hash,
                "final_test_model_state_hash_12": final_test_hash,
                "selected_state_matches_final_test_state": True,
                "public_distribution_warning": "Checkpoint/model and validation-selected metadata are not covered by end-to-end DP accounting.",
            },
            "provenance": {
                **context, "config_sha256": bundle["config_sha256"],
                "e3_alpha1_reference_sha256": bundle["e3_manifest_sha256"],
                "effective_nystrom_rank": int(final_state.global_coefficients.shape[0]),
                "aggregation": "uniform", "clients_per_round": CLIENTS,
            },
            "client_private_diagnostics_persisted": False,
            "test_used_for_checkpoint_selection": False,
            "legacy_cache_used": False,
        }
        private_telemetry_sha256 = None
        if bundle.get("mechanism_audit"):
            if len(private_update_telemetry) != N_ROUNDS * CLIENTS:
                raise PreflightError("Mechanism audit did not observe every client-round update")
            def private_stats(field: str) -> dict[str, float]:
                values = np.asarray([float(row[field]) for row in private_update_telemetry], dtype=float)
                if not np.isfinite(values).all():
                    raise PreflightError("Non-finite private mechanism telemetry")
                return {"mean": float(values.mean()), "sample_sd": float(values.std(ddof=1)),
                        "min": float(values.min()), "max": float(values.max())}
            telemetry = {
                "record_scope": "aggregate across all 15 client-round updates; no client or round identities",
                "update_count": len(private_update_telemetry),
                "clipping_activated_count": int(sum(bool(row["clipping_applied"]) for row in private_update_telemetry)),
                "clipping_activated_fraction": float(np.mean([bool(row["clipping_applied"]) for row in private_update_telemetry])),
                "preclip_joint_l2_norm": private_stats("preclip_norm"),
                "postclip_joint_l2_norm": private_stats("postclip_norm"),
                "clip_scale": private_stats("clip_scale"),
                "realized_gaussian_noise_l2_norm": private_stats("realized_noise_norm"),
                "target_sigma": float(accounting["sigma"]),
                "phase_order": private_update_telemetry[0]["phase_order"],
                "phase_order_consistent_all_updates": all(
                    row["phase_order"] == private_update_telemetry[0]["phase_order"]
                    for row in private_update_telemetry
                ),
                "noise_added_before_aggregation": True,
                "aggregation": "uniform, after client-side clip then secure Gaussian addition and serialization",
                "rng_state_or_seed_persisted": False,
                "update_or_noise_vectors_persisted": False,
            }
            private_telemetry_sha256 = __import__(
                "SUPERVISOR_REVISION.private_audit_store", fromlist=["write_encrypted_json"]
            ).write_encrypted_json(private_store, telemetry)
            manifest["private_telemetry"] = {
                "path": str(private_store.relative_to(root)).replace("\\", "/"),
                "ciphertext_sha256": private_telemetry_sha256,
                "encryption": "Windows DPAPI CurrentUser",
                "directory_acl": "protected; current user and SYSTEM only",
                "plaintext_persisted": False,
            }
        assert_public_payload_safe(results)
        _write_json_atomic(output / "results.json", results)
        manifest.update({
            "status": "COMPLETED", "finished_utc": datetime.now(timezone.utc).isoformat(),
            "selected_round": int(selected_round),
            "selected_model_state_hash_12": selected_hash,
            "final_test_model_state_hash_12": final_test_hash,
            "checkpoint_file_sha256": checkpoint_sha,
            "result_file_sha256": sha256_file(output / "results.json"),
            "test_used_for_checkpoint_selection": False,
            "client_private_diagnostics_persisted": False,
            "runtime_sec": total_runtime,
        })
        _write_json_atomic(output / "run_manifest.json", manifest)
        return results
    except Exception as exc:
        # Do not serialize exception messages: they may contain private values.
        manifest.update({"status": "FAILED", "failure_type": type(exc).__name__,
                         "finished_utc": datetime.now(timezone.utc).isoformat()})
        _write_json_atomic(output / "run_manifest.json", manifest)
        raise


FORBIDDEN_PUBLIC_KEYS = {
    "client_id", "client_ids", "client_counts", "client_class_counts",
    "client_supports", "client_training_records", "client_update_norms",
    "client_kernel_quality", "preclip_norm", "clip_scale", "noise_seed",
    "noise_state", "noise_vector", "noise_sample", "raw_update", "update_tensor",
    "rng_state", "rng_seed", "private_metadata",
}


def assert_public_payload_safe(payload: Any) -> None:
    if isinstance(payload, dict):
        for key, value in payload.items():
            if str(key).lower() in FORBIDDEN_PUBLIC_KEYS:
                raise PreflightError(f"Sensitive client/private field is forbidden in public output: {key}")
            assert_public_payload_safe(value)
    elif isinstance(payload, (list, tuple)):
        for value in payload:
            assert_public_payload_safe(value)


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="E5 clean privacy-utility single-condition runner")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--replicate", type=int, choices=(2, 3), default=None,
                        help="Explicit isolated follow-up secure-noise realization")
    parser.add_argument("--mechanism-audit", action="store_true",
                        help="Opt-in restricted encrypted mechanism telemetry; only seed42 eps_0.5 audit path")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    return parser


def run_cli(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        bundle = validate_request(args.config, args.seed, args.condition, args.output,
                                  replicate=args.replicate,
                                  mechanism_audit=args.mechanism_audit)
        if args.dry_run:
            print(json.dumps(dry_run_summary(bundle), indent=2, ensure_ascii=False))
            return 0
        result = execute_run(bundle)
        print(json.dumps({"status": "COMPLETED", "seed": result["seed"],
                          "condition": result["condition"],
                          "selected_round": result["validation_selected"]["round"],
                          "output": str(bundle["output_path"])}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "failure_type": type(exc).__name__,
                          "training_started": False if args.dry_run else None}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(run_cli())
