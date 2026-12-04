"""Fail-closed E6 clean analytical readout-noise runner.

Importing this module is inert. The default CLI path is a metadata/data
preflight; kernel outcomes, synthetic landmarks and SVC fits are reachable only
through the explicit --execute flag.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import tempfile
import time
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
from .config import CATEGORIES, PROJECT_ROOT, load_config
from .e6_nystrom import effective_rank, readout_likelihood

CONFIG_RELATIVE = Path("configs/e6_clean_rare_readout_reference.yaml")
SEEDS = (42, 123, 2026)
CONDITIONS = {
    "p_0": 0.0,
    "p_0.001": 0.001,
    "p_0.01": 0.01,
    "p_0.05": 0.05,
    "p_0.1": 0.1,
}
OUTPUT_RELATIVE = {
    (seed, condition): Path("results/clean_revalidation") /
    f"e6_rare_seed{seed}_readout_{condition}"
    for seed in SEEDS for condition in CONDITIONS
}
EXPECTED_SIZES = {"train": 600, "validation": 1000, "test": 5000}
EXPECTED_FEATURES = 46
MODEL_FEATURES = 4
LANDMARK_COUNT = 16
C_CANDIDATES = (0.1, 1.0, 5.0, 10.0)
EIGEN_RELATIVE_TOLERANCE = 1e-8
EIGEN_ABSOLUTE_TOLERANCE = 1e-10
DIAGNOSTIC_SUBSET_SIZE = 64
EXPERIMENT_ID = "E6_clean_rare_analytic_readout"
_SEED_DATA_CACHE: dict[tuple[str, int, str], dict[str, Any]] = {}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def array_state_fingerprint(estimator: Any) -> str:
    """Hash fitted SVC state arrays, separate from serialized-file SHA-256."""
    fields = ("classes_", "support_", "support_vectors_", "dual_coef_",
              "intercept_", "n_support_")
    payload: dict[str, Any] = {}
    for name in fields:
        value = getattr(estimator, name, None)
        if value is None:
            raise PreflightError(f"Fitted estimator state is missing {name}")
        payload[name] = sha256_array(np.asarray(value))
    return sha256_json(payload)


def synthetic_landmarks(seed: int) -> np.ndarray:
    """Generate the server-compatible synthetic coordinates; execute-only caller."""
    return np.random.default_rng(int(seed)).uniform(
        0.0, 3.14159265358979, size=(LANDMARK_COUNT, MODEL_FEATURES)
    )


def nystrom_transform_from_kmm(kmm: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply the frozen symmetrize/eigenvalue-truncation policy to Kmm."""
    matrix = np.asarray(kmm, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise PreflightError("Kmm must be a square matrix")
    if not np.isfinite(matrix).all():
        raise PreflightError("Kmm contains NaN or Inf")
    symmetry_error = float(np.max(np.abs(matrix - matrix.T)))
    matrix = (matrix + matrix.T) * 0.5
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    threshold = max(EIGEN_ABSOLUTE_TOLERANCE,
                    EIGEN_RELATIVE_TOLERANCE * max(float(eigenvalues[-1]), 0.0))
    retained = eigenvalues > threshold
    if not retained.any():
        raise PreflightError("E6 Kmm has no positive eigenvalues above frozen threshold")
    values = eigenvalues[retained]
    transform = (eigenvectors[:, retained] / np.sqrt(values)) @ eigenvectors[:, retained].T
    return transform, {
        "symmetry_error_before_symmetrization": symmetry_error,
        "eigenvalue_min": float(eigenvalues[0]),
        "eigenvalue_max": float(eigenvalues[-1]),
        "negative_eigenvalue_count": int(np.sum(eigenvalues < -threshold)),
        "threshold": threshold,
        "retained_rank": int(retained.sum()),
        "discarded_rank": int((~retained).sum()),
        "retained_condition_number": float(values.max() / values.min()),
        "eigenvalues": eigenvalues,
    }


def readout_kernel_from_distributions(forward: np.ndarray, reverse: np.ndarray,
                                      p: float) -> tuple[np.ndarray, float]:
    """Readout-weight ideal outcome distributions and symmetrize directions."""
    from .e6_nystrom import readout_likelihood
    fwd, rev = np.asarray(forward, dtype=float), np.asarray(reverse, dtype=float)
    if fwd.shape != rev.shape or fwd.ndim != 3 or fwd.shape[-1] != 16:
        raise PreflightError("Readout outcomes must be matching (rows, landmarks, 16) arrays")
    if not np.isfinite(fwd).all() or not np.isfinite(rev).all():
        raise PreflightError("Readout outcome distributions contain NaN or Inf")
    if (not np.allclose(fwd.sum(axis=-1), 1.0, atol=1e-8, rtol=0)
            or not np.allclose(rev.sum(axis=-1), 1.0, atol=1e-8, rtol=0)):
        raise PreflightError("Each four-bit measurement outcome distribution must sum to one")
    likelihood = readout_likelihood(float(p), n_qubits=4)
    k_f = np.einsum("ijb,b->ij", fwd, likelihood)
    k_r = np.einsum("ijb,b->ij", rev, likelihood)
    asymmetry = float(np.max(np.abs(k_f - k_r)))
    kernel = (k_f + k_r) * 0.5
    if float(p) == 0.0:
        ideal_zero = (fwd[..., 0] + rev[..., 0]) * 0.5
        if not np.array_equal(kernel, ideal_zero):
            raise PreflightError("p=0 readout kernel is not the ideal all-zero outcome")
    return kernel, asymmetry


def approximation_error(exact: np.ndarray, approximate: np.ndarray) -> float:
    target, estimate = np.asarray(exact, dtype=float), np.asarray(approximate, dtype=float)
    if target.shape != estimate.shape or not np.isfinite(target).all() or not np.isfinite(estimate).all():
        raise PreflightError("Approximation matrices must have equal shape and finite values")
    return float(np.linalg.norm(target - estimate, "fro") /
                 max(np.linalg.norm(target, "fro"), 1e-12))


def cache_identity(*, artifact_sha256: dict[str, str], seed: int,
                   preprocessing_sha256: str, landmark_sha256: str,
                   readout_probability: float, kernel_source_sha256: str) -> str:
    """Build p-specific identity; historical and cross-seed cache reuse is impossible."""
    return sha256_json({
        "artifacts": artifact_sha256, "seed": int(seed),
        "preprocessing_sha256": preprocessing_sha256,
        "feature_representation": "E1-clean-PCA4-angle",
        "quantum_circuit": "4q-iqp_zzfm-2layer",
        "landmark_sha256": landmark_sha256,
        "readout_probability": float(readout_probability),
        "kernel_source_sha256": kernel_source_sha256,
        "eigenvalue_policy": [EIGEN_ABSOLUTE_TOLERANCE, EIGEN_RELATIVE_TOLERANCE],
    })


def select_validation_c(X_train: np.ndarray, y_train: np.ndarray,
                        X_validation: np.ndarray, y_validation: np.ndarray,
                        *, seed: int, estimator_class: Any = None
                        ) -> tuple[float, list[dict[str, float]]]:
    """Fit only train candidates; validation fixed-nine Macro-F1 selects C."""
    if estimator_class is None:
        from sklearn.svm import SVC
        estimator_class = SVC
    records: list[dict[str, float]] = []
    for C in C_CANDIDATES:
        estimator = estimator_class(kernel="precomputed", C=C, class_weight="balanced",
                                    decision_function_shape="ovr", random_state=int(seed))
        estimator.fit(X_train, y_train)
        prediction = estimator.predict(X_validation)
        metrics = _fixed_metrics(np.asarray(y_validation), np.asarray(prediction))
        records.append({"C": C, "validation_macro_f1_fixed_9": metrics["macro_f1_fixed_9"],
                        "validation_balanced_accuracy": metrics["balanced_accuracy"]})
    chosen = max(records, key=lambda row: (row["validation_macro_f1_fixed_9"], -row["C"]))
    return float(chosen["C"]), records


def _within(path: Path, parent: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(parent.resolve(strict=True))
        return True
    except (ValueError, FileNotFoundError):
        return False


def resolve_output_path(seed: int, condition: str, output: str | Path,
                        project_root: Path = PROJECT_ROOT) -> tuple[Path, Path]:
    if int(seed) not in SEEDS:
        raise PreflightError(f"Seed must be one of {SEEDS}")
    if condition not in CONDITIONS:
        raise PreflightError(f"Condition must be one of {tuple(CONDITIONS)}")
    root = project_root.resolve(strict=True)
    candidate = Path(output)
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve(strict=False)
    expected_rel = OUTPUT_RELATIVE[(int(seed), condition)]
    expected = (root / expected_rel).resolve(strict=False)
    allowed = (root / "results" / "clean_revalidation").resolve(strict=True)
    if candidate != expected or not _within(candidate, allowed):
        raise PreflightError(f"Output must exactly match the seed-condition allowlist: {expected}")
    if candidate.exists():
        raise PreflightError(f"Output exists; overwrite/resume is forbidden: {candidate}")
    return candidate, expected_rel


def _validate_config(raw: Any, cfg: Any, seed: int, condition: str) -> float:
    if not isinstance(raw, dict) or raw.get("name") != "e6_clean_rare_readout_reference":
        raise PreflightError("Unexpected E6 config name/schema")
    if tuple(int(x) for x in raw.get("seeds", [])) != SEEDS:
        raise PreflightError("E6 config seed allowlist mismatch")
    ref = raw.get("e6_reference")
    if not isinstance(ref, dict):
        raise PreflightError("Missing e6_reference config section")
    if tuple(int(x) for x in ref.get("seeds", [])) != SEEDS:
        raise PreflightError("E6 reference seed allowlist mismatch")
    if ref.get("conditions") != CONDITIONS:
        raise PreflightError("E6 condition-to-p map differs from the frozen protocol")
    if condition not in ref["conditions"]:
        raise PreflightError("Requested condition is not configured")
    p = float(ref["conditions"][condition])
    if p != CONDITIONS[condition]:
        raise PreflightError("Condition name and readout probability disagree")
    expected_data = {
        "clean_protocol": "rare_class", "clean_data_dir": "results/clean_data_validation",
        "task": "multiclass", "n_train_quantum": 600, "n_val_quantum": 1000,
        "n_test_quantum": 5000, "n_train_classical": 600, "n_test_classical": 5000,
        "n_pca_components": 4, "angle_range_min": 0.0,
        "angle_range_max": 3.14159265358979, "pca_random_state": 42,
    }
    for key, expected in expected_data.items():
        if getattr(cfg.data, key) != expected:
            raise PreflightError(f"Unexpected data.{key}: {getattr(cfg.data, key)!r}")
    if any(str(raw.get("data", {}).get(k, "")).strip()
           for k in ("train_csv", "val_csv", "test_csv")):
        raise PreflightError("Historical CSV loading is prohibited")
    if (int(cfg.quantum.n_qubits) != 4 or int(cfg.quantum.n_layers) != 2
            or cfg.quantum.kernel_type != "iqp_zzfm" or cfg.quantum.noise_enabled
            or int(cfg.quantum.n_shots) != 0):
        raise PreflightError("Quantum/readout configuration differs from frozen E6")
    if tuple(float(x) for x in ref.get("svc_c_candidates", [])) != C_CANDIDATES:
        raise PreflightError("SVC C candidate grid differs from frozen E6")
    if (ref.get("svc_class_weight") != "balanced"
            or ref.get("svc_decision_function_shape") != "ovr"
            or ref.get("svc_random_state_policy") != "experiment_seed"):
        raise PreflightError("SVC fixed parameters differ from frozen E6")
    if ref.get("c_selection") != {
        "primary": "validation_fixed_9_macro_f1", "tie_break": "smaller_C"
    }:
        raise PreflightError("E6 validation C-selection rule differs from frozen protocol")
    if (ref.get("measurement_bits") != 4
            or ref.get("readout_model") != "independent_symmetric_bit_flip_analytic"
            or ref.get("finite_shots") is not False
            or ref.get("gate_depolarizing_noise") is not False
            or ref.get("phase_damping") is not False
            or ref.get("amplitude_damping") is not False):
        raise PreflightError("Readout mechanism or forbidden noise setting mismatch")
    if (ref.get("landmark_count") != LANDMARK_COUNT
            or ref.get("landmark_source") != "synthetic"
            or ref.get("landmark_generator") != "numpy_default_rng_uniform_encoded_angle_domain"
            or ref.get("landmark_seed_policy") != "experiment_seed"
            or ref.get("landmark_domain") != [0.0, 3.14159265358979]):
        raise PreflightError("Synthetic landmark policy mismatch")
    diag = ref.get("diagnostic", {})
    if (diag.get("approximation_subset_size") != DIAGNOSTIC_SUBSET_SIZE
            or diag.get("approximation_subset_source") != "train_only"
            or diag.get("approximation_subset_seed_policy") != "experiment_seed"
            or diag.get("eigenvalue_relative_tolerance") != EIGEN_RELATIVE_TOLERANCE
            or diag.get("eigenvalue_absolute_tolerance") != EIGEN_ABSOLUTE_TOLERANCE):
        raise PreflightError("E6 diagnostic sampling/stabilization policy mismatch")
    if ref.get("use_legacy_sampling_or_cache") is not False:
        raise PreflightError("Historical sampling/kernel cache must be disabled")
    if tuple(ref.get("class_order", [])) != tuple(CATEGORIES):
        raise PreflightError("E6 fixed class order differs from project taxonomy")
    if int(seed) not in tuple(int(x) for x in cfg.seeds):
        raise PreflightError("Requested seed is absent from loaded config")
    return p


def validate_request(config_arg: str | Path, seed: int, condition: str,
                     output_arg: str | Path,
                     project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    root = project_root.resolve(strict=True)
    if int(seed) not in SEEDS:
        raise PreflightError(f"Seed must be one of {SEEDS}")
    if condition not in CONDITIONS:
        raise PreflightError(f"Condition must be one of {tuple(CONDITIONS)}")
    config_path = Path(config_arg)
    if not config_path.is_absolute():
        config_path = root / config_path
    config_path = config_path.resolve(strict=True)
    expected_config = (root / CONFIG_RELATIVE).resolve(strict=True)
    if config_path != expected_config:
        raise PreflightError(f"Only the frozen E6 config is accepted: {expected_config}")
    output_path, output_relative = resolve_output_path(seed, condition, output_arg, root)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = load_config(str(config_path))
    p = _validate_config(raw, cfg, int(seed), condition)
    config_sha = sha256_file(config_path)
    cache_key = (str(root), int(seed), config_sha)
    base = _SEED_DATA_CACHE.get(cache_key)
    if base is None:
        clean = validate_clean_artifacts(
            cfg, int(seed), root, expected_features=EXPECTED_FEATURES,
            expected_test_support=None,
        )
        e1_path = root / "results" / "clean_revalidation" / f"e1_rare_seed{seed}" / "run_manifest.json"
        if not e1_path.is_file():
            raise PreflightError(f"Completed E1 clean reference is missing: {e1_path}")
        e1_manifest = json.loads(e1_path.read_text(encoding="utf-8"))
        if int(e1_manifest.get("seed", -1)) != seed or e1_manifest.get("status") != "COMPLETED":
            raise PreflightError("E1 clean reference seed/status mismatch")
        clean_manifest_sha = sha256_file(clean["manifest_path"])
        validate_e1_artifact_match(clean, e1_manifest, clean_manifest_sha, seed)
        validate_e1_preprocessing_config(cfg, e1_manifest)
        preprocessing = validate_e1_preprocessing_artifacts(clean, e1_manifest, root, seed)
        if preprocessing.get("sha256_matches_manifest") is not True:
            raise PreflightError("E1 preprocessing identity did not validate")
        if preprocessing.get("train_only_fit_provenance") is not True:
            raise PreflightError("E1 preprocessing lacks train-only fit provenance")
        if tuple(clean["class_names"]) != tuple(CATEGORIES):
            raise PreflightError("Clean E6 class order mismatch")
        if any(clean["overlaps"].values()):
            raise PreflightError("Clean E6 split overlap is non-zero")
        base = {
            "clean": clean, "e1_manifest": e1_manifest,
            "e1_manifest_path": e1_path,
            "e1_manifest_sha256": sha256_file(e1_path),
            "clean_manifest_sha256": clean_manifest_sha,
            "preprocessing_check": preprocessing,
        }
        _SEED_DATA_CACHE[cache_key] = base
    return {
        **base, "project_root": root, "config_path": config_path,
        "config_relative": CONFIG_RELATIVE, "raw_config": raw, "config": cfg,
        "config_sha256": config_sha, "seed": int(seed),
        "condition": condition, "p": p, "output_path": output_path,
        "output_relative": output_relative,
    }


def dry_run_summary(bundle: dict[str, Any]) -> dict[str, Any]:
    clean = bundle["clean"]
    ref = bundle["raw_config"]["e6_reference"]
    return {
        "status": "PREFLIGHT_VALIDATED_NOT_RUN", "experiment_id": EXPERIMENT_ID,
        "seed": bundle["seed"], "condition": bundle["condition"],
        "readout_probability": bundle["p"],
        "config": bundle["config_relative"].as_posix(),
        "config_sha256": bundle["config_sha256"],
        "clean_manifest_sha256": bundle["clean_manifest_sha256"],
        "e1_manifest_sha256": bundle["e1_manifest_sha256"],
        "artifact_sha256": clean["artifact_sha256"],
        "source_csv_sha256": clean["source_sha256"],
        "sample_sha256": clean["sample_sha256"],
        "class_names_order": clean["class_names"],
        "class_supports": clean["class_supports"],
        "split_overlaps": clean["overlaps"],
        "preprocessing": bundle["preprocessing_check"],
        "landmark_policy": {
            "source": "synthetic", "generator": ref["landmark_generator"],
            "count": LANDMARK_COUNT, "seed": bundle["seed"],
            "encoded_domain": ref["landmark_domain"],
            "coordinates_generated": False,
            "same_seed_shared_across_readout_levels": True,
        },
        "nystrom_policy": {
            "transform_is_readout_specific": True,
            "cache_key_contains_readout_probability": True,
            "matrix_computed": False,
        },
        "selection": {
            "C_candidates": C_CANDIDATES,
            "metric": "fixed_9_macro_f1",
            "tie_break": "smaller_C",
            "validation_only": True,
        },
        "diagnostic_policy": {
            "train_only_approximation_rows": DIAGNOSTIC_SUBSET_SIZE,
            "subset_selected": False,
            "eigenvalue_relative_tolerance": EIGEN_RELATIVE_TOLERANCE,
            "eigenvalue_absolute_tolerance": EIGEN_ABSOLUTE_TOLERANCE,
        },
        "legacy_cache_used": False, "kernel_computed": False,
        "landmarks_generated": False, "nystrom_transform_computed": False,
        "svc_fit_started": False, "output": str(bundle["output_path"]),
        "output_exists": bundle["output_path"].exists(),
        "output_created": False,
        "recommended_execute_command": (
            f"{sys.executable} scripts/run_clean_e6.py --config "
            f"{bundle['config_relative'].as_posix()} --seed {bundle['seed']} "
            f"--condition {bundle['condition']} --output "
            f"{bundle['output_relative'].as_posix()} --execute"
        ),
    }


def _atomic_pickle_new(path: Path, payload: Any) -> str:
    """Persist one immutable artifact atomically; never replace an existing file."""
    if path.exists():
        raise PreflightError(f"Immutable artifact already exists: {path}")
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=f".{path.name}.",
                                         suffix=".tmp", dir=path.parent,
                                         delete=False) as stream:
            temp_path = Path(stream.name)
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise PreflightError(f"Immutable artifact appeared during save: {path}")
        os.rename(temp_path, path)
        temp_path = None
        return sha256_file(path)
    except PermissionError:
        raise
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass


def _fixed_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 confusion_matrix, f1_score,
                                 precision_recall_fscore_support)
    labels = np.arange(len(CATEGORIES))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1_fixed_9": float(f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )),
        "weighted_f1": float(f1_score(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]),
                   "f1": float(f1[i]), "support": int(support[i])}
            for i, name in enumerate(CATEGORIES)
        },
        "confusion_matrix": cm.tolist(),
    }


def execute_run(bundle: dict[str, Any]) -> dict[str, Any]:
    """Execute one p condition. This function is never called by dry-run."""
    root, output = bundle["project_root"], bundle["output_path"]
    expected = (root / bundle["output_relative"]).resolve(strict=False)
    if output != expected or output.exists():
        raise PreflightError("E6 output changed or exists after preflight; refusing execution")
    allowed = (root / "results" / "clean_revalidation").resolve(strict=True)
    if not _within(output, allowed):
        raise PreflightError("E6 output escapes clean_revalidation")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=False, exist_ok=False)
    manifest_path = output / "run_manifest.json"
    manifest = {
        "experiment_id": EXPERIMENT_ID, "status": "RUNNING",
        "seed": bundle["seed"], "condition": bundle["condition"],
        "readout_probability": bundle["p"],
        "config_sha256": bundle["config_sha256"],
        "clean_manifest_sha256": bundle["clean_manifest_sha256"],
        "e1_manifest_sha256": bundle["e1_manifest_sha256"],
        "artifact_sha256": bundle["clean"]["artifact_sha256"],
        "source_csv_sha256": bundle["clean"]["source_sha256"],
        "preprocessing_sha256": bundle["preprocessing_check"]["preprocessor_sha256"],
        "legacy_cache_used": False,
        "test_used_for_model_selection": False,
    }
    _write_json_atomic(manifest_path, manifest)
    started = time.perf_counter()
    try:
        import sklearn
        from sklearn.svm import SVC
        from .e6_nystrom import overlap_outcome_distributions

        e1_dir = root / "results" / "clean_revalidation" / f"e1_rare_seed{bundle['seed']}"
        encoded_path = e1_dir / "data" / "clean_encoded_splits.npz"
        encoded = np.load(encoded_path, allow_pickle=False)
        Xtr, Xv, Xte = (np.asarray(encoded[k], dtype=float)
                        for k in ("Ztr", "Zv", "Zte"))
        ytr, yv, yte = (bundle["clean"]["encoded_labels"][k]
                        for k in ("train", "validation", "test"))
        if [X.shape for X in (Xtr, Xv, Xte)] != [(600, 4), (1000, 4), (5000, 4)]:
            raise PreflightError("Encoded E1 feature shapes differ from the frozen E6 protocol")

        seed = bundle["seed"]
        # Same generator used by Server.initialize_shared_feature_map's synthetic path.
        landmarks = synthetic_landmarks(seed)
        landmark_hash = sha256_array(landmarks)
        if bundle["condition"] != "p_0":
            p0_manifest_path = OUTPUT_RELATIVE[(seed, "p_0")]
            p0_manifest_path = root / p0_manifest_path / "run_manifest.json"
            if not p0_manifest_path.is_file():
                raise PreflightError("Seed p_0 must establish landmark identity before nonzero p execution")
            p0_manifest = json.loads(p0_manifest_path.read_text(encoding="utf-8"))
            if (p0_manifest.get("status") != "COMPLETED"
                    or p0_manifest.get("landmark_coordinates_sha256") != landmark_hash
                    or p0_manifest.get("clean_manifest_sha256") != bundle["clean_manifest_sha256"]
                    or p0_manifest.get("preprocessing_sha256") != bundle["preprocessing_check"]["preprocessor_sha256"]):
                raise PreflightError("Seed p_0 landmark/data/preprocessing provenance differs")

        Dtr_f, Dtr_r = overlap_outcome_distributions(Xtr, landmarks)
        Dv_f, Dv_r = overlap_outcome_distributions(Xv, landmarks)
        Dte_f, Dte_r = overlap_outcome_distributions(Xte, landmarks)
        Dmm_f, Dmm_r = overlap_outcome_distributions(landmarks, landmarks)
        likelihood = readout_likelihood(bundle["p"], n_qubits=4)
        Kmm, direction_asymmetry = readout_kernel_from_distributions(
            Dmm_f, Dmm_r, bundle["p"]
        )
        transform, transform_info = nystrom_transform_from_kmm(Kmm)
        Kmm = (Kmm + Kmm.T) * 0.5
        eigvals = transform_info["eigenvalues"]
        threshold = transform_info["threshold"]
        pre_symmetry = transform_info["symmetry_error_before_symmetrization"]
        retained_rank = transform_info["retained_rank"]
        discarded_rank = transform_info["discarded_rank"]
        retained_condition = transform_info["retained_condition_number"]

        def features(forward: np.ndarray, reverse: np.ndarray) -> np.ndarray:
            cross = np.einsum("ijb,b->ij", (forward + reverse) * 0.5, likelihood)
            return cross @ transform

        Ftr, Fv, Fte = features(Dtr_f, Dtr_r), features(Dv_f, Dv_r), features(Dte_f, Dte_r)
        Gtr, Gv, Gte = Ftr @ Ftr.T, Fv @ Ftr.T, Fte @ Ftr.T
        arrays = (Kmm, transform, Ftr, Fv, Fte, Gtr, Gv, Gte)
        if not all(np.isfinite(a).all() for a in arrays):
            raise FloatingPointError("Non-finite E6 kernel/Nyström values")
        train_symmetry = float(np.max(np.abs(Gtr - Gtr.T)))
        if train_symmetry > 1e-8:
            raise PreflightError("Nyström train Gram symmetry error exceeds frozen tolerance")

        subset_ids = np.random.default_rng(seed).choice(len(Xtr), DIAGNOSTIC_SUBSET_SIZE,
                                                        replace=False)
        Ds_f, Ds_r = overlap_outcome_distributions(Xtr[subset_ids], Xtr[subset_ids])
        exact_subset = np.einsum("ijb,b->ij", Ds_f, likelihood)
        exact_subset = (exact_subset + np.einsum("ijb,b->ij", Ds_r, likelihood)) * 0.5
        exact_subset = (exact_subset + exact_subset.T) * 0.5
        approx_subset = Gtr[np.ix_(subset_ids, subset_ids)]
        approximation_error_value = approximation_error(exact_subset, approx_subset)
        train_eigs = np.linalg.eigvalsh((Gtr + Gtr.T) * 0.5)
        approximation_error_result = approximation_error_value
        selected_C, candidate_records = select_validation_c(
            Gtr, ytr, Gv, yv, seed=seed, estimator_class=SVC
        )
        best_record = next(row for row in candidate_records if row["C"] == selected_C)

        final_model = SVC(kernel="precomputed", C=selected_C, class_weight="balanced",
                          decision_function_shape="ovr", random_state=seed)
        final_model.fit(Gtr, ytr)
        selected_state_hash = array_state_fingerprint(final_model)
        state_path = output / "selected_estimator.pkl"
        model_file_hash = _atomic_pickle_new(state_path, final_model)
        test_pred = final_model.predict(Gte)
        test_metrics = _fixed_metrics(yte, test_pred)
        final_test_state_hash = array_state_fingerprint(final_model)
        if selected_state_hash != final_test_state_hash:
            raise PreflightError("Selected estimator and final test estimator state differ")

        kernel_source_sha = sha256_file(root / "src" / "e6_nystrom.py")
        kernel_identity = {
            "seed": seed, "readout_probability": bundle["p"],
            "readout_model": "independent_symmetric_bit_flip_analytic",
            "measurement_bits": 4, "landmark_sha256": landmark_hash,
            "kernel_source_sha256": kernel_source_sha,
        }
        cache_key_sha = cache_identity(
            artifact_sha256=bundle["clean"]["artifact_sha256"], seed=seed,
            preprocessing_sha256=bundle["preprocessing_check"]["preprocessor_sha256"],
            landmark_sha256=landmark_hash, readout_probability=bundle["p"],
            kernel_source_sha256=kernel_source_sha,
        )
        transform_hash = sha256_array(transform)
        results = {
            "experiment_id": EXPERIMENT_ID, "seed": seed,
            "condition": bundle["condition"], "readout_probability": bundle["p"],
            "selected_C": selected_C, "c_selection_rule": "validation fixed-9 Macro-F1; ties smaller C",
            "validation_candidates": candidate_records,
            "selected_validation_macro_f1_fixed_9": best_record["validation_macro_f1_fixed_9"],
            "selected_validation_balanced_accuracy": best_record["validation_balanced_accuracy"],
            "test_metrics": test_metrics,
            "selected_estimator_state_sha256": selected_state_hash,
            "final_test_estimator_state_sha256": final_test_state_hash,
            "estimator_file_sha256": model_file_hash,
            "kernel_diagnostics": {
                "forward_reverse_max_abs_difference": direction_asymmetry,
                "kmm_symmetry_error_before_explicit_symmetrization": pre_symmetry,
                "kmm_diagonal_min": float(np.diag(Kmm).min()),
                "kmm_diagonal_max": float(np.diag(Kmm).max()),
                "kmm_eigenvalue_min": float(eigvals[0]),
                "kmm_eigenvalue_max": float(eigvals[-1]),
                "kmm_negative_eigenvalue_count": transform_info["negative_eigenvalue_count"],
                "eigenvalue_threshold": threshold,
                "retained_rank": retained_rank,
                "discarded_rank": discarded_rank,
                "retained_eigenvalue_condition_number": retained_condition,
                "train_gram_symmetry_error": train_symmetry,
                "train_gram_min_eigenvalue": float(train_eigs[0]),
                "train_gram_negative_eigenvalue_count": int(np.sum(train_eigs < -1e-8)),
                "train_gram_effective_rank": effective_rank(Gtr),
                "train_only_64_relative_frobenius_approximation_error": approximation_error_result,
                "all_finite": True,
                "feature_dimension": int(Ftr.shape[1]),
                "feature_gram_psd_note": "F F^T PSD does not establish PSD of the full readout kernel",
            },
            "provenance": {
                "config_sha256": bundle["config_sha256"],
                "clean_manifest_sha256": bundle["clean_manifest_sha256"],
                "e1_manifest_sha256": bundle["e1_manifest_sha256"],
                "artifact_sha256": bundle["clean"]["artifact_sha256"],
                "source_csv_sha256": bundle["clean"]["source_sha256"],
                "preprocessing_sha256": bundle["preprocessing_check"]["preprocessor_sha256"],
                "landmark_coordinates_sha256": landmark_hash,
                "kernel_identity_sha256": sha256_json(kernel_identity),
                "p_specific_cache_identity_sha256": cache_key_sha,
                "kmm_sha256": sha256_array(Kmm),
                "nystrom_transform_sha256": transform_hash,
                "diagnostic_train_indices_sha256": sha256_array(subset_ids.astype("<i8")),
            },
            "training_runtime_sec": time.perf_counter() - started,
            "sklearn_version": sklearn.__version__,
        }
        _write_json_atomic(output / "results.json", results)
        manifest.update({
            "status": "COMPLETED", "finished_unix": time.time(),
            "landmark_coordinates_sha256": landmark_hash,
            "kernel_identity_sha256": results["provenance"]["kernel_identity_sha256"],
            "kmm_sha256": results["provenance"]["kmm_sha256"],
            "nystrom_transform_sha256": transform_hash,
            "selected_C": selected_C,
            "selected_estimator_state_sha256": selected_state_hash,
            "final_test_estimator_state_sha256": final_test_state_hash,
            "estimator_file_sha256": model_file_hash,
            "results_sha256": sha256_file(output / "results.json"),
            "runtime_sec": time.perf_counter() - started,
        })
        _write_json_atomic(manifest_path, manifest, replace_existing=True)
        return results
    except Exception as exc:
        manifest.update({"status": "FAILED", "error_type": type(exc).__name__,
                         "error": str(exc), "runtime_sec": time.perf_counter() - started})
        _write_json_atomic(manifest_path, manifest, replace_existing=True)
        raise


def _write_json_atomic(path: Path, payload: dict[str, Any], *,
                       replace_existing: bool = False) -> None:
    if path.exists() and not replace_existing:
        raise PreflightError(f"Refusing to overwrite immutable JSON artifact: {path}")
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         prefix=f".{path.name}.", suffix=".tmp",
                                         dir=path.parent, delete=False) as stream:
            temp_path = Path(stream.name)
            json.dump(payload, stream, indent=2, ensure_ascii=False, default=str)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists() and not replace_existing:
            raise PreflightError(f"JSON destination appeared during save: {path}")
        if replace_existing:
            os.replace(temp_path, path)
        else:
            os.rename(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Safe clean E6 readout-noise runner")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--condition", required=True, choices=tuple(CONDITIONS))
    parser.add_argument("--output", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Read-only preflight (default)")
    mode.add_argument("--execute", action="store_true", help="Explicitly run one E6 condition")
    return parser


def run_cli(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        bundle = validate_request(args.config, args.seed, args.condition, args.output)
        if not args.execute:
            print(json.dumps(dry_run_summary(bundle), indent=2, ensure_ascii=False))
            return 0
        results = execute_run(bundle)
        print(json.dumps({"status": "COMPLETED", "output": str(bundle["output_path"]),
                          "macro_f1_fixed_9": results["test_metrics"]["macro_f1_fixed_9"],
                          "balanced_accuracy": results["test_metrics"]["balanced_accuracy"]},
                         indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(f"E6 PREFLIGHT/EXECUTION ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(run_cli())
