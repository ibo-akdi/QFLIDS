"""Isolated E1 runner for the opt-in, content-disjoint clean data artifacts.

The module is deliberately inert on import. Training is reachable only through
the CLI's explicit ``--execute`` flag; ``--dry-run`` performs data/config checks
without fitting preprocessing or computing a kernel.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .clean_data_protocol import load_clean_split, validate_disjoint_splits
from .config import CATEGORIES, LABEL_TAXONOMY, PROJECT_ROOT, load_config
from .data_pipeline import GlobalPreprocessor, encode_labels

EXPECTED_SIZES = {"train": 600, "validation": 1000, "test": 5000}
EXPECTED_FEATURES = 46
SUPPORTED_PILOT_SEEDS = (42, 123, 2026)
EXPECTED_TEST_SUPPORT = {
    "Benign": 100, "DDoS": 2825, "DoS": 501, "Mirai": 300,
    "Recon": 453, "Spoofing": 200, "Web": 433,
    "BruteForce": 100, "Malware": 88,
}
PROTOCOL_CONFIGS = {
    "rare_class": Path("configs/academic_rare_class_clean.yaml"),
    "natural_prior": Path("configs/academic_natural_clean.yaml"),
}
ALLOWED_OUTPUT_ROOT = Path("results/clean_revalidation")
MODEL_NAMES = [
    "LogisticRegression", "ClassicalRBF_SVM", "RandomForest", "LightGBM",
    "XGBoost", "PCA4_LogisticRegression", "PCA4_ClassicalRBF_SVM",
    "PCA4_RandomForest", "PCA4_LightGBM", "PCA4_XGBoost",
    "QKSVM_Centralized_Clean",
]


class PreflightError(ValueError):
    """Raised when a requested run is not safely configured."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_fingerprint(X: np.ndarray, raw_labels: np.ndarray) -> str:
    """Match the clean-data builder's feature+raw-label sample fingerprint."""
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(X, dtype=np.float64).astype("<f8", copy=False).tobytes())
    digest.update("\n".join(np.asarray(raw_labels, dtype=str).tolist()).encode("utf-8"))
    return digest.hexdigest()


def _resolved_inside(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=True))
        return True
    except (ValueError, FileNotFoundError):
        return False


def validate_output_path(output: str | Path, project_root: Path = PROJECT_ROOT) -> Path:
    root = project_root.resolve()
    candidate = Path(output)
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve(strict=False)
    allowed = (root / ALLOWED_OUTPUT_ROOT).resolve(strict=False)
    try:
        rel = candidate.relative_to(allowed)
    except ValueError as exc:
        raise PreflightError(
            f"Output must be a new directory below {allowed}; got {candidate}"
        ) from exc
    if not rel.parts:
        raise PreflightError("Output must be a run-specific child of the clean revalidation root")
    if candidate.exists():
        raise PreflightError(f"Output already exists; refusing reuse or overwrite: {candidate}")
    if candidate == root:
        raise PreflightError(f"Output resolves outside the permitted clean output root: {candidate}")
    return candidate


def _config_paths(config_path: str | Path, project_root: Path) -> tuple[Path, Path]:
    root = project_root.resolve()
    path = Path(config_path)
    if not path.is_absolute():
        path = root / path
    path = path.resolve(strict=True)
    configs_root = (root / "configs").resolve(strict=True)
    if not _resolved_inside(path, configs_root):
        raise PreflightError("Config must be an existing project config under configs/")
    allowed = {(root / relative).resolve(strict=True): protocol
               for protocol, relative in PROTOCOL_CONFIGS.items()}
    if path not in allowed:
        choices = ", ".join(item.as_posix() for item in PROTOCOL_CONFIGS.values())
        raise PreflightError(f"This pilot requires one of the explicit clean configs: {choices}")
    return root, path


def _class_supports(y: np.ndarray) -> dict[str, int]:
    return {name: int(np.count_nonzero(y == idx)) for idx, name in enumerate(CATEGORIES)}


def _explicit_per_class_report(y_true: np.ndarray, y_pred: np.ndarray,
                               class_names: list[str]) -> dict[str, dict[str, Any]]:
    """Per-class metrics with recall/F1 marked not estimable at zero support."""
    from sklearn.metrics import precision_score, recall_score, f1_score

    report: dict[str, dict[str, Any]] = {}
    for class_id, name in enumerate(class_names):
        true_mask = y_true == class_id
        pred_mask = y_pred == class_id
        support = int(true_mask.sum())
        report[name] = {
            "precision": (float(precision_score(true_mask, pred_mask, zero_division=0))
                          if support or pred_mask.any() else None),
            "recall": (float(recall_score(true_mask, pred_mask, zero_division=0))
                       if support else None),
            "f1-score": (float(f1_score(true_mask, pred_mask, zero_division=0))
                         if support or pred_mask.any() else None),
            "support": support,
        }
    return report


def validate_clean_artifacts(
    config: Any,
    seed: int,
    project_root: Path = PROJECT_ROOT,
    *,
    expected_sizes: dict[str, int] | None = None,
    expected_features: int = EXPECTED_FEATURES,
    expected_test_support: dict[str, int] | None = EXPECTED_TEST_SUPPORT,
) -> dict[str, Any]:
    """Load and verify only the explicitly selected clean NPZ bundle."""
    protocol = str(getattr(config.data, "clean_protocol", ""))
    if protocol not in PROTOCOL_CONFIGS:
        raise PreflightError(f"Unsupported clean E1 protocol: {protocol!r}")
    if int(seed) not in SUPPORTED_PILOT_SEEDS:
        raise PreflightError(
            f"This clean E1 runner supports only seeds {SUPPORTED_PILOT_SEEDS}; "
            "other seeds require a separately authorized run"
        )
    sizes = expected_sizes or EXPECTED_SIZES
    if int(seed) not in [int(item) for item in config.seeds]:
        raise PreflightError(f"Seed {seed} is not listed in the selected clean config")
    if (int(config.data.n_train_quantum), int(config.data.n_val_quantum),
            int(config.data.n_test_quantum)) != (
            sizes["train"], sizes["validation"], sizes["test"]):
        raise PreflightError("Configured sample sizes do not match this E1 clean pilot")
    clean_root = Path(config.data.clean_data_dir)
    if not clean_root.is_absolute():
        clean_root = project_root / clean_root
    seed_dir = clean_root / protocol / f"seed_{int(seed)}"
    manifest_path = seed_dir / "manifest.json"
    if not manifest_path.is_file():
        raise PreflightError(f"Required clean manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("protocol") != protocol or int(manifest.get("seed", -1)) != int(seed):
        raise PreflightError("Clean manifest protocol or seed does not match the request")
    if manifest.get("algorithm_version") != "ciciot-canonical-feature-group-v1":
        raise PreflightError("Unsupported or missing clean feature-identity algorithm")
    if manifest.get("status") != "completed":
        raise PreflightError("Clean sample manifest is not marked completed")
    generation_config = Path(str(manifest.get("config", "")))
    if not generation_config.is_absolute():
        generation_config = project_root / generation_config
    if not generation_config.is_file():
        raise PreflightError(f"Clean sampling config referenced by manifest is missing: {generation_config}")
    if sha256_file(generation_config) != manifest.get("config_sha256"):
        raise PreflightError("Clean sampling config fingerprint does not match its manifest")

    source_hashes: dict[str, str] = {}
    for split in ("train", "validation", "test"):
        record = manifest.get("source_files", {}).get(split)
        if not isinstance(record, dict):
            raise PreflightError(f"Source fingerprint missing for {split}")
        source = Path(record.get("path", ""))
        if not source.is_file():
            raise PreflightError(f"Source CSV is missing for {split}: {source}")
        if source.stat().st_size != int(record.get("size_bytes", -1)):
            raise PreflightError(f"Source CSV size mismatch for {split}: {source}")
        actual = sha256_file(source)
        if actual != record.get("sha256"):
            raise PreflightError(f"Source CSV SHA-256 mismatch for {split}: {source}")
        source_hashes[split] = actual

    # The current clean-data materializer stores the ordered schema beside the
    # source-file records; accept a top-level copy only if an artifact version
    # later adds one, and fail if the two copies disagree.
    schema_in_sources = manifest.get("source_files", {}).get("feature_names")
    feature_names = manifest.get("feature_names", schema_in_sources)
    if schema_in_sources is not None and feature_names != schema_in_sources:
        raise PreflightError("Top-level and source-manifest feature schemas differ")
    if not isinstance(feature_names, list) or len(feature_names) != expected_features:
        raise PreflightError(f"Expected ordered {expected_features}-feature schema in manifest")
    loaded: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict]] = {}
    artifact_hashes: dict[str, str] = {}
    sample_hashes: dict[str, str] = {}
    for split in ("train", "validation", "test"):
        artifact = seed_dir / f"{split}.npz"
        if not artifact.is_file():
            raise PreflightError(f"Required clean artifact is missing: {artifact}")
        X, raw, ids, names, embedded = load_clean_split(artifact)
        if len(X) != sizes[split] or X.shape != (sizes[split], expected_features):
            raise PreflightError(f"Unexpected {split} shape: {X.shape}")
        if names != feature_names:
            raise PreflightError(f"Ordered feature schema mismatch in {split}")
        if embedded.get("artifact_split") not in (None, split):
            raise PreflightError(f"Embedded artifact split marker mismatch for {split}")
        if embedded.get("protocol") != protocol or int(embedded.get("seed", -1)) != int(seed):
            raise PreflightError(f"Embedded artifact protocol/seed mismatch for {split}")
        embedded_selected = embedded.get("selected_samples", {}).get(split, {})
        if (embedded_selected.get("feature_label_sample_sha256")
                != manifest.get("selected_samples", {}).get(split, {}).get("feature_label_sample_sha256")):
            raise PreflightError(f"Embedded/top-level manifest sample identity mismatch for {split}")
        embedded_source = embedded.get("source_files", {}).get(split, {})
        if embedded_source.get("sha256") != source_hashes[split]:
            raise PreflightError(f"Embedded manifest source fingerprint mismatch for {split}")
        actual_sample_hash = sample_fingerprint(X, raw)
        selected = manifest.get("selected_samples", {}).get(split, {})
        if actual_sample_hash != selected.get("feature_label_sample_sha256"):
            raise PreflightError(f"Sample fingerprint mismatch for {split}")
        if source_hashes[split] != selected.get("source_csv_sha256"):
            raise PreflightError(f"Artifact source CSV fingerprint mismatch for {split}")
        if int(selected.get("size", -1)) != sizes[split]:
            raise PreflightError(f"Manifest sample size mismatch for {split}")
        raw_support = {str(k): int(v) for k, v in __import__("collections").Counter(raw.tolist()).items()}
        if raw_support != {str(k): int(v) for k, v in selected.get("sampled_support_by_raw_label", {}).items()}:
            raise PreflightError(f"Raw-label support mismatch for {split}")
        loaded[split] = (X, raw, ids, names, embedded)
        artifact_hashes[split] = sha256_file(artifact)
        sample_hashes[split] = actual_sample_hash

    overlaps = validate_disjoint_splits({
        split: (loaded[split][0], loaded[split][1])
        for split in ("train", "validation", "test")
    })
    if any(overlaps.values()):
        raise PreflightError(f"Non-zero split overlap: {overlaps}")
    encoded: dict[str, np.ndarray] = {}
    class_names: list[str] | None = None
    supports: dict[str, dict[str, int]] = {}
    for split in ("train", "validation", "test"):
        y, _, names = encode_labels(loaded[split][1], task=config.data.task)
        if names != CATEGORIES:
            raise PreflightError("E1 label ordering differs from the fixed nine-class taxonomy")
        if class_names is not None and names != class_names:
            raise PreflightError("Class ordering changed across splits")
        class_names = names
        encoded[split] = y
        supports[split] = _class_supports(y)
    if expected_test_support is not None and supports["test"] != expected_test_support:
        raise PreflightError(f"Unexpected test class supports: {supports['test']}")
    if (protocol == "rare_class" and int(seed) == 42 and expected_test_support is not None
            and supports["test"].get("Malware") != 88):
        raise PreflightError("Clean seed-42 test Malware support must equal 88")
    return {
        "seed_dir": seed_dir,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "loaded": loaded,
        "encoded_labels": encoded,
        "class_names": class_names or [],
        "class_supports": supports,
        "overlaps": overlaps,
        "source_sha256": source_hashes,
        "artifact_sha256": artifact_hashes,
        "sample_sha256": sample_hashes,
    }


def validate_request(
    config_path: str | Path,
    seed: int,
    output: str | Path,
    project_root: Path = PROJECT_ROOT,
    *,
    expected_sizes: dict[str, int] | None = None,
    expected_features: int = EXPECTED_FEATURES,
    expected_test_support: dict[str, int] | None = EXPECTED_TEST_SUPPORT,
) -> dict[str, Any]:
    root, config_file = _config_paths(config_path, project_root)
    output_path = validate_output_path(output, root)
    config = load_config(str(config_file))
    protocol = str(config.data.clean_protocol)
    expected_protocol = next((name for name, rel in PROTOCOL_CONFIGS.items()
                              if (root / rel).resolve() == config_file), None)
    if protocol != expected_protocol:
        raise PreflightError("Selected clean config does not match its declared protocol")
    if int(config.data.n_train_classical) != 600 or int(config.data.n_test_classical) != 5000:
        raise PreflightError("Classical baselines must use the same clean 600/5000 train/test sample")
    if int(config.data.n_pca_components) != 4 or str(config.data.task) != "multiclass":
        raise PreflightError("E1 clean pilot requires multiclass PCA4 preprocessing")
    if int(config.quantum.n_qubits) != 4 or bool(config.quantum.noise_enabled):
        raise PreflightError("E1 clean pilot requires the fixed four-qubit kernel with noise disabled")
    missing_models = [name for name in ("lightgbm", "xgboost")
                      if importlib.util.find_spec(name) is None]
    if missing_models:
        raise PreflightError(
            "The requested 11-model E1 comparison requires optional packages: "
            + ", ".join(missing_models)
        )
    selected_expected_support = expected_test_support if protocol == "rare_class" else None
    bundle = validate_clean_artifacts(
        config, int(seed), root, expected_sizes=expected_sizes,
        expected_features=expected_features,
        expected_test_support=(selected_expected_support if int(seed) == 42 else None),
    )
    config.data.random_seed = int(seed)
    config.svm.random_state = int(seed)
    bundle.update({
        "project_root": root,
        "config_path": config_file,
        "config": config,
        "config_sha256": sha256_file(config_file),
        "output_path": output_path,
        "seed": int(seed),
        "protocol": protocol,
    })
    return bundle


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def make_run_manifest(bundle: dict[str, Any], status: str) -> dict[str, Any]:
    cfg = bundle["config"]
    cfg_raw = yaml.safe_load(bundle["config_path"].read_text(encoding="utf-8"))
    return {
        "experiment_id": f"E1_{bundle['protocol']}_clean_seed_{int(bundle['seed'])}",
        "status": status,
        "protocol": bundle["protocol"],
        "seed": int(bundle["seed"]),
        "config_path": str(bundle["config_path"].relative_to(bundle["project_root"])),
        "config_sha256": bundle["config_sha256"],
        "generation_config_sha256": bundle["manifest"].get("config_sha256"),
        "clean_manifest_sha256": sha256_file(bundle["manifest_path"]),
        "artifact_sha256": bundle["artifact_sha256"],
        "sample_feature_label_sha256": bundle["sample_sha256"],
        "source_csv_sha256": bundle["source_sha256"],
        "split_overlaps": bundle["overlaps"],
        "dataset_sizes": dict(EXPECTED_SIZES),
        "class_names_order": bundle["class_names"],
        "class_supports": bundle["class_supports"],
        "models": MODEL_NAMES,
        "model_parameters": {
            "raw_and_pca4_classical": "src.baselines.run_classical_baselines fixed E1 settings; LR max_iter=1000/balanced; RBF-SVC C=5/balanced; RF/LightGBM/XGBoost n_estimators=100 as implemented",
            "qksvm": {"n_qubits": 4, "kernel_implementation": "compute_kernel_matrix default fixed fidelity feature-state map",
                      "config_declares_n_layers": int(cfg.quantum.n_layers),
                      "config_kernel_type_not_passed_by_historical_E1_runner": cfg.quantum.kernel_type,
                      "noise_enabled": False},
            "qksvm_and_pca4_rbf_validation_grid": {
                "C": [0.1, 1.0, 5.0, 10.0, 50.0],
                "class_weight": ["balanced", None],
                "selection_metric": "validation_fixed_9_class_macro_f1",
            },
            "fixed_final_comparison": {"C": 5.0, "class_weight": "balanced"},
        },
        "preprocessing": {
            "method": "RobustScaler -> PCA(4) -> MinMaxScaler([0, pi])",
            "fit_split": "train_only",
            "held_out_action": "transform_only",
        },
        "validation_selection": "QKSVM and PCA4 RBF-SVM limited grid; fixed nine-class Macro-F1 (zero_division=0), then Balanced Accuracy, then smaller C; test excluded",
        "classical_baselines": "fixed historical settings, no test-driven tuning; same train/test rows",
        "metric_definition": {
            "primary_macro_f1": "fixed nine-class taxonomy; sklearn f1_score(labels=all class ids, average='macro', zero_division=0)",
            "observed_class_macro_f1": "sklearn default observed y_true/y_pred label set, reported as a secondary diagnostic",
            "balanced_accuracy": "mean recall over classes with positive true support in this evaluation split",
            "per_class": "zero-support recall/F1 are null (not estimable); precision is null if also never predicted, otherwise zero",
        },
        "python": platform.python_version(),
        "dependencies": {name: _version(name) for name in
                         ("numpy", "scikit-learn", "pandas", "PyYAML", "lightgbm", "xgboost", "pennylane")},
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "legacy_cache_used": False,
        "output_directory": str(bundle["output_path"]),
        "config_snapshot": cfg_raw,
        "started_utc": None,
        "finished_utc": None,
    }


def dry_run_summary(bundle: dict[str, Any]) -> dict[str, Any]:
    protocol = bundle["protocol"]
    config_rel = bundle["config_path"].relative_to(bundle["project_root"]).as_posix()
    output_rel = bundle["output_path"].relative_to(bundle["project_root"]).as_posix()
    return {
        "status": "PREFLIGHT_VALIDATED_NOT_RUN",
        "config": str(bundle["config_path"].relative_to(bundle["project_root"])),
        "config_sha256": bundle["config_sha256"],
        "protocol": protocol,
        "seed": int(bundle["seed"]),
        "artifacts": {k: str(bundle["seed_dir"] / f"{k}.npz") for k in EXPECTED_SIZES},
        "artifact_sha256": bundle["artifact_sha256"],
        "sample_sha256": bundle["sample_sha256"],
        "source_csv_sha256": bundle["source_sha256"],
        "sizes": EXPECTED_SIZES,
        "supports": bundle["class_supports"],
        "overlaps": bundle["overlaps"],
        "models": MODEL_NAMES,
        "output": str(bundle["output_path"]),
        "output_exists": bundle["output_path"].exists(),
        "legacy_cache_used": False,
        "training_started": False,
        "metric_policy": {
            "primary_validation_selection": "fixed_9_class_macro_f1; zero_division=0",
            "secondary_validation_metric": "observed_class_macro_f1",
            "balanced_accuracy": "classes with positive true support in the split",
            "zero_support_test_classes": "recall/F1 not estimable; support is reported as zero",
        },
        "recommended_execute_command": (
            f"{sys.executable} scripts/run_clean_e1_pilot.py --config "
            f"{config_rel} --seed {int(bundle['seed'])} --output {output_rel} --execute"
        ),
    }


def execute_run(bundle: dict[str, Any]) -> None:
    """Execute E1 only after explicit CLI authorization; output is run-isolated."""
    output: Path = bundle["output_path"]
    root: Path = bundle["project_root"]
    parent = output.parent
    parent.mkdir(parents=True, exist_ok=True)
    if not _resolved_inside(parent, (root / ALLOWED_OUTPUT_ROOT).resolve(strict=True)):
        raise PreflightError("Output parent changed or resolves outside the approved root")
    manifest = make_run_manifest(bundle, "RUNNING")
    manifest["started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    output.mkdir(parents=False, exist_ok=False)
    manifest_path = output / "run_manifest.json"
    _write_json_atomic(manifest_path, manifest)
    started = time.perf_counter()
    try:
        (output / "data").mkdir()
        (output / "E1").mkdir()
        (output / "classical_raw").mkdir()
        (output / "classical_pca4").mkdir()
        (output / "kernels").mkdir()
        from sklearn.metrics import (
            accuracy_score, balanced_accuracy_score,
            confusion_matrix, f1_score,
        )
        from sklearn.metrics.pairwise import rbf_kernel
        from sklearn.svm import SVC
        from .baselines import build_comparison_table, run_classical_baselines
        from .metrics import evaluate_predictions, save_metrics_to_csv
        from .quantum_kernel import compute_kernel_matrix, validate_kernel_matrix

        cfg = bundle["config"]
        loaded = bundle["loaded"]
        Xtr, _, _, _, _ = loaded["train"]
        Xv, _, _, _, _ = loaded["validation"]
        Xte, _, _, _, _ = loaded["test"]
        ytr = bundle["encoded_labels"]["train"]
        yv = bundle["encoded_labels"]["validation"]
        yte = bundle["encoded_labels"]["test"]
        names = bundle["class_names"]

        preprocessor = GlobalPreprocessor(
            n_components=int(cfg.data.n_pca_components),
            angle_min=float(cfg.data.angle_range_min),
            angle_max=float(cfg.data.angle_range_max),
            random_state=int(cfg.data.pca_random_state),
        )
        preprocessor.fit(Xtr)
        preprocessor.save(str(output / "data" / "preprocessor.pkl"))
        Ztr, Zv, Zte = (preprocessor.transform(X) for X in (Xtr, Xv, Xte))

        metrics = []

        # Compute train and validation kernels first; test is transformed only
        # after the QKSVM/RBF validation choice is frozen.
        Ktr, time_train = compute_kernel_matrix(Ztr, show_progress=False, desc="Clean E1 train kernel")
        Kv, time_val = compute_kernel_matrix(Zv, Ztr, show_progress=False, desc="Clean E1 validation kernel")
        kernel_validation = validate_kernel_matrix(Ktr, label="E1 clean train kernel")
        np.save(output / "kernels" / "K_train.npy", Ktr)
        np.save(output / "kernels" / "K_validation_train.npy", Kv)
        gamma = 1.0 / (Ztr.shape[1] * float(Ztr.var()))
        Rtr, Rv = rbf_kernel(Ztr, Ztr, gamma=gamma), rbf_kernel(Zv, Ztr, gamma=gamma)
        Cs, weights = [0.1, 1.0, 5.0, 10.0, 50.0], ["balanced", None]
        sweep: list[dict[str, Any]] = []
        matrices = [("QKSVM_IQP", Ktr, Kv), ("PCA4_RBF_SVM", Rtr, Rv)]
        for label, K_fit, K_val in matrices:
            for C in Cs:
                for weight in weights:
                    model = SVC(kernel="precomputed", C=C, class_weight=weight,
                                probability=True, random_state=int(cfg.data.random_seed))
                    model.fit(K_fit, ytr)
                    pred = model.predict(K_val)
                    sweep.append({
                        "model": label, "C": C, "class_weight": weight or "none",
                        "validation_accuracy": accuracy_score(yv, pred),
                        "validation_balanced_accuracy": balanced_accuracy_score(yv, pred),
                        "validation_macro_f1": f1_score(
                            yv, pred, labels=np.arange(len(names)), average="macro", zero_division=0
                        ),
                        "validation_macro_f1_fixed_9_class": f1_score(
                            yv, pred, labels=np.arange(len(names)), average="macro", zero_division=0
                        ),
                        "validation_macro_f1_observed_class": f1_score(
                            yv, pred, average="macro", zero_division=0
                        ),
                    })
        import pandas as pd
        sweep_frame = pd.DataFrame(sweep)
        sweep_frame.to_csv(output / "E1" / "validation_sweep.csv", index=False)
        selected: dict[str, dict[str, Any]] = {}
        for label in ("QKSVM_IQP", "PCA4_RBF_SVM"):
            sub = sweep_frame[sweep_frame.model == label].sort_values(
                ["validation_macro_f1", "validation_balanced_accuracy", "C"],
                ascending=[False, False, True],
            )
            best = sub.iloc[0]
            selected[label] = {
                "C": float(best.C),
                "class_weight": None if best.class_weight == "none" else "balanced",
                "validation_macro_f1": float(best.validation_macro_f1),
                "validation_macro_f1_fixed_9_class": float(best.validation_macro_f1_fixed_9_class),
                "validation_macro_f1_observed_class": float(best.validation_macro_f1_observed_class),
                "validation_balanced_accuracy": float(best.validation_balanced_accuracy),
                "selection_metric": "validation_fixed_9_class_macro_f1",
            }

        Kte, time_test = compute_kernel_matrix(Zte, Ztr, show_progress=False, desc="Clean E1 final test kernel")
        np.save(output / "kernels" / "K_test_train.npy", Kte)
        Rte = rbf_kernel(Zte, Ztr, gamma=gamma)

        # All validation-selected settings are frozen before any model reads
        # test labels. Classical baselines have fixed historical parameters.
        metrics.extend(run_classical_baselines(
            Xtr, ytr, Xte, yte, names, task="multiclass", seed=int(cfg.data.random_seed),
            experiment_name=f"E1_{bundle['protocol']}_clean_seed{int(cfg.data.random_seed)}_raw",
            results_dir=str(output / "classical_raw"),
            macro_f1_labels=np.arange(len(names)),
        ))
        pca_metrics = run_classical_baselines(
            Ztr, ytr, Zte, yte, names, task="multiclass", seed=int(cfg.data.random_seed),
            experiment_name=f"E1_{bundle['protocol']}_clean_seed{int(cfg.data.random_seed)}_PCA4",
            results_dir=str(output / "classical_pca4"),
            macro_f1_labels=np.arange(len(names)),
        )
        for metric in pca_metrics:
            metric.model_name = "PCA4_" + metric.model_name
        metrics.extend(pca_metrics)
        extra: list[dict[str, Any]] = []
        for label, K_fit, K_test in (
            ("QKSVM_Centralized_Clean", Ktr, Kte),
            ("PCA4_ClassicalRBF_SVM", Rtr, Rte),
        ):
            selector = "QKSVM_IQP" if label.startswith("QKSVM") else "PCA4_RBF_SVM"
            settings = [("fixed_E1_C5_balanced", 5.0, "balanced"),
                        ("validation_selected", selected[selector]["C"], selected[selector]["class_weight"])]
            for setting, C, weight in settings:
                model = SVC(kernel="precomputed", C=C, class_weight=weight,
                            probability=True, random_state=int(cfg.data.random_seed))
                fit_start = time.perf_counter()
                model.fit(K_fit, ytr)
                fit_sec = time.perf_counter() - fit_start
                infer_start = time.perf_counter()
                pred, proba = model.predict(K_test), model.predict_proba(K_test)
                infer_sec = time.perf_counter() - infer_start
                aligned = np.zeros((len(yte), len(names)))
                for col, class_id in enumerate(model.classes_):
                    aligned[:, int(class_id)] = proba[:, col]
                metric = evaluate_predictions(
                    yte, pred, aligned, names, task="multiclass",
                    model_name=label if setting.startswith("fixed") else label + "_validation_selected",
                    experiment_name=f"E1_{bundle['protocol']}_clean_seed{int(cfg.data.random_seed)}", seed=int(cfg.data.random_seed),
                    n_train=len(ytr), train_time_sec=fit_sec, inference_time_sec=infer_sec,
                    kernel_time_sec=(time_train + time_test if selector == "QKSVM_IQP" else 0),
                    print_report=False,
                    macro_f1_labels=np.arange(len(names)),
                )
                metric.total_time_sec = fit_sec + infer_sec + (time_train + time_test if selector == "QKSVM_IQP" else 0)
                if setting.startswith("fixed") and selector == "QKSVM_IQP":
                    metrics.append(metric)
                extra.append({
                    "model": selector, "setting": setting, "C": C,
                    "class_weight": weight or "none", "metrics": metric.to_flat_dict(),
                    "per_class": _explicit_per_class_report(yte, pred, names),
                    "confusion_matrix": confusion_matrix(yte, pred, labels=np.arange(len(names))).tolist(),
                })
        if len(metrics) != 11:
            raise RuntimeError(f"E1 expected 11 primary models; collected {len(metrics)}")
        failed_models = [item.model_name for item in metrics if item.status != "success"]
        if failed_models:
            raise RuntimeError(f"E1 did not complete all 11 models: {failed_models}")
        save_metrics_to_csv(metrics, str(output / "E1" / "e1_raw_results.csv"))
        comparison = build_comparison_table(metrics, output_path=str(output / "E1" / "table_model_comparison.csv"))
        per_class = []
        for item in metrics:
            for name in names:
                per_class.append({
                    "model": item.model_name, "class": name,
                    "precision": item.per_class_precision.get(name),
                    "recall": item.per_class_recall.get(name),
                    "f1": item.per_class_f1.get(name),
                    "support": item.per_class_support.get(name, 0),
                })
        pd.DataFrame(per_class).to_csv(output / "E1" / "e1_per_class_metrics.csv", index=False)
        (output / "E1" / "validation_selected_results.json").write_text(
            json.dumps(extra, indent=2, ensure_ascii=False), encoding="utf-8")
        np.savez_compressed(output / "data" / "clean_encoded_splits.npz",
                            Xtr=Xtr, Xv=Xv, Xte=Xte, Ztr=Ztr, Zv=Zv, Zte=Zte,
                            ytr=ytr, yv=yv, yte=yte, names=np.asarray(names))
        Ksym = (Ktr + Ktr.T) / 2.0
        eig = np.linalg.eigvalsh(Ksym)
        positive = np.clip(eig, 0.0, None)
        spectral_probs = positive / positive.sum()
        entropy = -float(np.sum(spectral_probs[spectral_probs > 0] * np.log(spectral_probs[spectral_probs > 0])))
        H = np.eye(len(ytr)) - np.ones((len(ytr), len(ytr))) / len(ytr)
        target = np.eye(len(names))[ytr.astype(int)]
        target_kernel = target @ target.T
        centered_kernel, centered_target = H @ Ksym @ H, H @ target_kernel @ H
        diagnostics = {
            **kernel_validation,
            "matrix_shape": list(Ktr.shape),
            "symmetry_error": float(np.max(np.abs(Ktr - Ktr.T))),
            "diagonal_mean": float(np.diag(Ktr).mean()),
            "diagonal_min": float(np.diag(Ktr).min()),
            "diagonal_max": float(np.diag(Ktr).max()),
            "eigen_min": float(eig.min()), "eigen_max": float(eig.max()),
            "effective_rank_entropy": float(np.exp(entropy)),
            "effective_rank_participation_ratio": float(positive.sum() ** 2 / (positive @ positive)),
            "top10_eigenvalue_share": float(positive[-10:].sum() / positive.sum()),
            "centered_onehot_kta": float(np.sum(centered_kernel * centered_target) /
                (np.linalg.norm(centered_kernel, "fro") * np.linalg.norm(centered_target, "fro"))),
            "train_kernel_time_sec": time_train,
            "validation_kernel_time_sec": time_val,
            "test_kernel_time_sec": time_test,
            "rbf_gamma_train_only": gamma,
        }
        (output / "kernels" / "kernel_diagnostics.json").write_text(
            json.dumps(diagnostics, indent=2), encoding="utf-8")
        manifest.update({
            "status": "COMPLETED", "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "runtime_sec": time.perf_counter() - started,
            "preprocessing_artifact_sha256": sha256_file(output / "data" / "preprocessor.pkl"),
            "kernel_train_sec": time_train, "kernel_validation_sec": time_val,
            "kernel_final_test_sec": time_test,
            "validation_selected": selected,
            "test_evaluation": "one final evaluation after validation selection was frozen",
            "primary_model_count": len(metrics),
            "test_class_supports": bundle["class_supports"]["test"],
            "output_files": [str(p.relative_to(output)) for p in sorted(output.rglob("*")) if p.is_file()],
            "comparison_table_rows": len(comparison),
        })
        _write_json_atomic(manifest_path, manifest)
    except Exception as exc:
        manifest.update({
            "status": "FAILED", "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "runtime_sec": time.perf_counter() - started,
            "error_type": type(exc).__name__, "error": str(exc),
        })
        _write_json_atomic(manifest_path, manifest)
        raise


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(temporary, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Safe clean-data E1 pilot runner")
    parser.add_argument("--config", required=True, help="Explicit allowlisted clean E1 YAML")
    parser.add_argument("--seed", required=True, type=int, help="Seed explicitly selected from the clean config")
    parser.add_argument("--output", required=True, help="New directory under results/clean_revalidation/")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Validate only; does not fit or create output")
    mode.add_argument("--execute", action="store_true", help="Explicitly authorize the E1 model run")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        bundle = validate_request(args.config, args.seed, args.output)
        if args.dry_run:
            print(json.dumps(dry_run_summary(bundle), indent=2, ensure_ascii=False))
            return 0
        execute_run(bundle)
        return 0
    except Exception as exc:
        print(f"PREFLIGHT/EXECUTION ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover - exercised by CLI tests
    raise SystemExit(main())
