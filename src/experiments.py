"""
=============================================================================
src/experiments.py — Experiment Suite Runner
=============================================================================
Project: Privacy-Preserving IIoT IDS via Federated Quantum Kernel SVM

Orchestrates all experiments:
  E1: Classical/Quantum Centralized Baseline
  E2: Local vs Federated
  E3: Non-IID (various alpha)
  E4: Aggregation strategy comparison
  E5: Privacy (DP epsilon sweep)
  E6: NISQ noise sweep
  E7: Client heterogeneity
  E8: Scalability
  E9: Ablation study

Each experiment saves:
  - CSV with metrics
  - Config snapshot
  - Phase summary
=============================================================================
"""
from __future__ import annotations

import json
import os
import pickle
import copy
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import ExperimentConfig, FederatedConfig, DataConfig, RESULTS_DIR, LOGS_DIR
from .provenance import fingerprint_files, implementation_fingerprint
from .data_pipeline import (
    build_quantum_dataset, dirichlet_partition, iid_partition,
    iid_partition_indices, stratified_sample_indices,
    load_ciciot2023_split, save_partition_distribution,
)
from .federation import (
    run_federated_experiment, FedQKSVMClient, FedQKSVMServer,
    _partition_evaluation_data,
    NISQNoiseConfig as FedNoiseConfig,
)
from .quantum_kernel import (
    compute_kernel_matrix, validate_kernel_circuit, NISQNoiseConfig,
    compute_kernel_metrics, N_QUBITS,
)
from .baselines import (
    run_classical_baselines, run_centralized_qksvm,
    run_local_only_qksvm, run_classical_federated_baseline,
    build_comparison_table,
)
from .metrics import (
    ExperimentMetrics, evaluate_predictions, compute_statistical_summary,
    save_metrics_to_csv, save_summary_to_csv, get_memory_mb,
)
from .logger import get_logger

warnings.filterwarnings("ignore")
log = get_logger()


# -----------------------------------------------------------------------------
# Utility: Save experiment manifest
# -----------------------------------------------------------------------------

def save_experiment_manifest(
    experiment_id: str,
    config: Dict,
    output_files: List[str],
    start_time: float,
    status: str = "success",
    error: str = "",
    results_dir: str = str(RESULTS_DIR),
) -> None:
    """Save experiment manifest JSON."""
    import sys, platform

    project_root = Path(__file__).resolve().parent.parent
    implementation_hash = implementation_fingerprint(project_root)
    data_config = config.get("data", {}) if isinstance(config, dict) else {}
    candidate_paths = [
        data_config.get("train_csv"), data_config.get("val_csv"),
        data_config.get("test_csv"),
    ]
    defaults = {
        "train_csv": project_root.parent / "CICIOT23" / "train" / "train.csv",
        "val_csv": project_root.parent / "CICIOT23" / "validation" / "validation.csv",
        "test_csv": project_root.parent / "CICIOT23" / "test" / "test.csv",
    }
    input_paths = [Path(path).expanduser().resolve() if path else defaults[key].resolve()
                   for key, path in zip(("train_csv", "val_csv", "test_csv"), candidate_paths)]
    environment = {
        "python_version": sys.version,
        "platform": platform.platform(),
    }
    environment_paths = [
        Path(results_dir) / "environment_info.json",
        Path(results_dir).parent / "environment_info.json",
    ]
    for environment_path in environment_paths:
        if not environment_path.is_file():
            continue
        try:
            with environment_path.open("r", encoding="utf-8") as stream:
                environment.update(json.load(stream))
            break
        except (OSError, json.JSONDecodeError):
            continue
    seeds = (
        config.get("seeds") or [data_config.get("random_seed")]
        if isinstance(config, dict) else []
    )

    manifest = {
        "experiment_id": experiment_id,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": None,
        "implementation_sha256": implementation_hash,
        "dataset_fingerprint_sha256": fingerprint_files(input_paths),
        "dataset_files": [str(path) for path in input_paths],
        "seeds": seeds,
        "status": status,
        "error": error,
        "runtime_sec": time.time() - start_time,
        "config": config,
        "output_files": output_files,
        "environment": environment,
    }

    manifest_path = os.path.join(results_dir, f"manifest_{experiment_id}.json")
    os.makedirs(results_dir, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    log.info(f"  Manifest saved: {manifest_path}")


# -----------------------------------------------------------------------------
# Utility: Phase summary
# -----------------------------------------------------------------------------

def save_phase_summary(
    phase_num: int,
    phase_name: str,
    files_created: List[str],
    files_modified: List[str],
    tests_passed: List[str],
    experiments_run: List[str],
    key_results: Dict,
    remaining_issues: List[str],
    next_phase: str,
    results_dir: str,
) -> None:
    """Save phase summary markdown."""
    os.makedirs("progress", exist_ok=True)
    path = f"progress/phase_{phase_num}_summary.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# PHASE {phase_num}: {phase_name}\n")
        f.write(f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## PHASE COMPLETED\n\n")
        f.write("### Files Created:\n")
        for fn in files_created:
            f.write(f"- {fn}\n")
        f.write("\n### Files Modified:\n")
        for fn in files_modified:
            f.write(f"- {fn}\n")
        f.write("\n### Tests Passed:\n")
        for t in tests_passed:
            f.write(f"- OK {t}\n")
        f.write("\n### Experiments Executed:\n")
        for e in experiments_run:
            f.write(f"- {e}\n")
        f.write("\n### Key Results:\n")
        for k, v in key_results.items():
            f.write(f"- **{k}**: {v}\n")
        f.write("\n### Remaining Technical Issues:\n")
        for issue in remaining_issues:
            f.write(f"- {issue}\n")
        f.write(f"\n### Next Phase:\n{next_phase}\n")
    log.info(f"  Phase summary: {path}")


# -----------------------------------------------------------------------------
# E1: Centralized Baseline Experiment
# -----------------------------------------------------------------------------

def run_e1_centralized_baseline(
    cfg: ExperimentConfig,
    dataset: Dict,
    seeds: Optional[List[int]] = None,
    results_dir: str = "",
) -> pd.DataFrame:
    """
    E1: Classical + Centralized QKSVM Baselines.

    Compares LR, RF, SVM, LightGBM vs centralized QKSVM
    on same preprocessing/splits.
    """
    results_dir = results_dir or os.path.join(str(RESULTS_DIR), "baselines")
    os.makedirs(results_dir, exist_ok=True)
    seeds = seeds or cfg.seeds
    all_metrics = []

    log.experiment(f"\n{'='*65}")
    log.experiment("  E1: CENTRALIZED BASELINES")
    log.experiment(f"{'='*65}")

    for seed in seeds:
        log.experiment(f"\n  Seed: {seed}")

        # Classical baselines (use raw features before PCA — more features)
        classical_results = run_classical_baselines(
            X_train=dataset["X_train"],
            y_train=dataset["y_train"],
            X_test=dataset["X_test"],
            y_test=dataset["y_test"],
            class_names=dataset["class_names"],
            task=cfg.data.task,
            seed=seed,
            experiment_name="E1_classical",
            results_dir=os.path.join(results_dir, "classical"),
        )
        all_metrics.extend(classical_results)

        # Controlled feature-space comparison: run the same classical models
        # on the exact four PCA angle coordinates used by the quantum kernel.
        pca_classical_results = run_classical_baselines(
            X_train=dataset["X_train_enc"], y_train=dataset["y_train"],
            X_test=dataset["X_test_enc"], y_test=dataset["y_test"],
            class_names=dataset["class_names"], task=cfg.data.task,
            seed=seed, experiment_name="E1_classical_PCA4",
            results_dir=os.path.join(results_dir, "classical_pca4"),
        )
        for metric in pca_classical_results:
            metric.model_name = f"PCA4_{metric.model_name}"
        all_metrics.extend(pca_classical_results)

        # Centralized QKSVM (clean)
        qksvm_clean = run_centralized_qksvm(
            X_train_enc=dataset["X_train_enc"],
            y_train=dataset["y_train"],
            X_test_enc=dataset["X_test_enc"],
            y_test=dataset["y_test"],
            class_names=dataset["class_names"],
            C=cfg.svm.C,
            noise_cfg=None,
            task=cfg.data.task,
            seed=seed,
            experiment_name="E1_qksvm",
            label="QKSVM_Centralized_Clean",
        )
        all_metrics.append(qksvm_clean)

    save_metrics_to_csv(all_metrics, os.path.join(results_dir, "e1_raw_results.csv"))

    # Summary
    df_compare = build_comparison_table(
        all_metrics,
        output_path=os.path.join(results_dir, "table_model_comparison.csv"),
    )
    return df_compare


# -----------------------------------------------------------------------------
# E3: Non-IID Experiment
# -----------------------------------------------------------------------------

def run_e3_non_iid(
    cfg: ExperimentConfig,
    dataset: Dict,
    alpha_values: Optional[List[float]] = None,
    results_dir: str = "",
) -> pd.DataFrame:
    """
    E3: Non-IID heterogeneity experiment.

    Tests federation performance under various Dirichlet alpha values.
    """
    results_dir = results_dir or os.path.join(str(RESULTS_DIR), "non_iid")
    os.makedirs(results_dir, exist_ok=True)
    alpha_values = alpha_values or [100.0, 10.0, 1.0, 0.5, 0.3, 0.1]

    log.experiment(f"\n{'='*65}")
    log.experiment("  E3: NON-IID EXPERIMENT")
    log.experiment(f"{'='*65}")

    all_rows = []

    for alpha in alpha_values:
        is_iid = float(alpha) == 100.0
        log.experiment(f"\n  Alpha = {alpha} ({'IID' if is_iid else 'Dirichlet'})")
        t0 = time.time()

        # Partition data
        if is_iid:
            client_data, partition_info = iid_partition(
                dataset["X_train_enc"], dataset["y_train"],
                n_clients=cfg.federated.n_clients,
                seed=cfg.data.random_seed,
                class_names=dataset["class_names"],
            )
        else:
            client_data, partition_info = dirichlet_partition(
                dataset["X_train_enc"], dataset["y_train"],
                n_clients=cfg.federated.n_clients,
                alpha=alpha,
                seed=cfg.data.random_seed,
                class_names=dataset["class_names"],
            )

        # Save partition distribution
        alpha_tag = "IID" if is_iid else f"alpha_{alpha}"
        save_partition_distribution(
            client_data,
            dataset["class_names"],
            os.path.join(results_dir, f"client_distribution_{alpha_tag}.csv"),
            alpha=None if is_iid else alpha,
            seed=cfg.data.random_seed,
        )

        # Run federation
        fed_results = run_federated_experiment(
            client_datasets=client_data,
            X_train_enc=dataset["X_train_enc"],
            y_train=dataset["y_train"],
            X_val_enc=dataset["X_val_enc"],
            y_val=dataset["y_val"],
            X_test_enc=dataset["X_test_enc"],
            y_test=dataset["y_test"],
            class_names=dataset["class_names"],
            n_rounds=cfg.federated.n_rounds,
            C=cfg.svm.C,
            n_qubits=cfg.quantum.n_qubits,
            aggregation=cfg.federated.aggregation,
            privacy_mode=cfg.privacy.mode,
            dp_epsilon=cfg.privacy.dp_epsilon,
            dp_delta=cfg.privacy.dp_delta,
            dp_clip_norm=cfg.privacy.dp_clip_norm,
            dp_randomness_mode=cfg.privacy.dp_randomness_mode,
            kernel_subsample=cfg.federated.kernel_subsample,
            max_sv=cfg.federated.n_nystrom_landmarks,
            landmark_source=cfg.federated.landmark_source,
            seed=cfg.data.random_seed,
            results_dir=os.path.join(results_dir, f"fed_{alpha_tag}"),
            federated_config=cfg.federated,
        )

        elapsed = time.time() - t0
        row = {
            "alpha": alpha,
            "partition_type": "IID" if is_iid else "Dirichlet",
            "n_clients": cfg.federated.n_clients,
            "n_rounds": cfg.federated.n_rounds,
            "global_macro_f1": fed_results.get("final_global_macro_f1", 0.0),
            "worst_client_f1": fed_results.get("final_worst_client_f1", 0.0),
            "best_client_f1": fed_results.get("final_best_client_f1", 0.0),
            "fairness_gap": fed_results.get("final_fairness_gap", 0.0),
            "total_comm_bytes": fed_results.get("total_comm_bytes", 0),
            "runtime_sec": elapsed,
        }
        all_rows.append(row)

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(results_dir, "table_non_iid_results.csv"), index=False)
    log.experiment(f"\n  Non-IID results saved: {results_dir}")
    return df


# -----------------------------------------------------------------------------
# E6: NISQ Noise Sweep
# -----------------------------------------------------------------------------

def run_e6_nisq_noise(
    cfg: ExperimentConfig,
    dataset: Dict,
    noise_levels: Optional[List[float]] = None,
    results_dir: str = "",
) -> pd.DataFrame:
    """
    E6: NISQ noise level sweep.

    Computes quantum kernel under various noise levels and evaluates
    classification performance and kernel quality.
    """
    results_dir = results_dir or os.path.join(str(RESULTS_DIR), "nisq")
    os.makedirs(results_dir, exist_ok=True)
    noise_levels = noise_levels or [0.005, 0.01, 0.02, 0.05]

    log.experiment(f"\n{'='*65}")
    log.experiment("  E6: NISQ NOISE EXPERIMENT")
    log.experiment(f"{'='*65}")

    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
    from sklearn.svm import SVC as SkSVC
    import hashlib

    # The first row is the clean reference. The remaining rows isolate the
    # requested physical noise channels and the finite-shot estimator.
    scenarios = [("clean", None)]
    scenarios.extend(
        (f"depolarizing_phase_{p:g}", NISQNoiseConfig(
            p_depolarizing=float(p), p_phase_damping=float(p) * 0.5,
            p_amplitude_damping=0.0, p_readout_error=0.0,
            seed=cfg.data.random_seed,
        ))
        for p in noise_levels
    )
    scenarios.extend([
        (f"amplitude_damping_{(cfg.quantum.p_amplitude_damping or 0.01):g}", NISQNoiseConfig(
            p_depolarizing=0.0, p_phase_damping=0.0,
            p_amplitude_damping=cfg.quantum.p_amplitude_damping or 0.01,
            p_readout_error=0.0,
            seed=cfg.data.random_seed,
        )),
        (f"readout_error_{(cfg.quantum.p_readout_error or 0.01):g}", NISQNoiseConfig(
            p_depolarizing=0.0, p_phase_damping=0.0,
            p_amplitude_damping=0.0,
            p_readout_error=cfg.quantum.p_readout_error or 0.01,
            seed=cfg.data.random_seed,
        )),
        (f"finite_shots_{cfg.quantum.n_shots or 1000}", NISQNoiseConfig(
            p_depolarizing=0.0, p_phase_damping=0.0,
            p_amplitude_damping=0.0, p_readout_error=0.0,
            n_shots=cfg.quantum.n_shots or 1000, seed=cfg.data.random_seed,
        )),
    ])

    all_rows = []
    def stratified_noise_subset(X, y, limit, seed):
        if int(limit) <= 0 or len(y) <= int(limit):
            return X, y
        indices = stratified_sample_indices(
            y, n_samples=int(limit), seed=seed, min_per_class=1
        )
        return X[indices], y[indices]

    X_noise_train, y_noise_train = stratified_noise_subset(
        dataset["X_train_enc"], dataset["y_train"],
        cfg.quantum.n_noise_samples, cfg.data.random_seed,
    )
    X_noise_test, y_noise_test = stratified_noise_subset(
        dataset["X_test_enc"], dataset["y_test"],
        cfg.quantum.n_noise_test_samples, cfg.data.random_seed + 2,
    )

    signature_config = {
        "cache_version": 2,
        "implementation_sha256": implementation_fingerprint(),
        "seed": cfg.data.random_seed,
        "task": cfg.data.task,
        "n_qubits": cfg.quantum.n_qubits,
        "n_layers": cfg.quantum.n_layers,
        "kernel_type": cfg.quantum.kernel_type,
        "noise_levels": list(noise_levels),
        "n_noise_samples": cfg.quantum.n_noise_samples,
        "n_noise_test_samples": cfg.quantum.n_noise_test_samples,
        "amplitude_damping": cfg.quantum.p_amplitude_damping,
        "readout_error": cfg.quantum.p_readout_error,
        "n_shots": cfg.quantum.n_shots,
        "svm_C": cfg.svm.C,
    }
    signature_hash = hashlib.sha256(
        json.dumps(signature_config, sort_keys=True, default=str).encode("utf-8")
    )
    for array in (X_noise_train, y_noise_train, X_noise_test, y_noise_test):
        signature_hash.update(np.ascontiguousarray(array).tobytes())
    checkpoint_signature = signature_hash.hexdigest()
    partial_path = os.path.join(results_dir, "table_noise_results.partial.csv")
    all_rows = []
    if os.path.isfile(partial_path):
        try:
            cached = pd.read_csv(partial_path)
            if (not cached.empty and "_checkpoint_signature" in cached.columns
                    and cached["_checkpoint_signature"].eq(checkpoint_signature).all()):
                all_rows = cached.drop_duplicates("scenario", keep="last").to_dict("records")
                log.experiment(
                    f"Resuming E6 from {len(all_rows)} completed NISQ scenario(s)."
                )
            else:
                log.warning("Ignoring E6 partial results with a mismatched run signature.")
        except (OSError, pd.errors.ParserError, ValueError) as exc:
            log.warning(f"Ignoring unreadable E6 partial results: {exc}")

    K_clean, clean_train_time = compute_kernel_matrix(
        X_noise_train, show_progress=True, desc="Train-K clean",
    )
    K_clean_test, clean_test_time = compute_kernel_matrix(
        X_noise_test, X_noise_train,
        show_progress=True, desc="Test-K clean",
    )
    clean_metrics = compute_kernel_metrics(
        K_clean, K_clean, y_noise_train, label="clean reference"
    )
    completed_scenarios = {str(row.get("scenario")) for row in all_rows}
    clean_row = next((row for row in all_rows if row.get("scenario") == "clean"), None)
    clean_f1 = float(clean_row["macro_f1"]) if clean_row else None

    for scenario_name, noise_cfg in scenarios:
        if scenario_name in completed_scenarios:
            log.experiment(f"  Reusing completed NISQ scenario: {scenario_name}")
            continue
        log.experiment(f"\n  NISQ scenario: {scenario_name}")
        t0 = time.time()
        if noise_cfg is None:
            K_train, K_test = K_clean, K_clean_test
            kernel_time = clean_train_time + clean_test_time
        else:
            K_train, k_train_t = compute_kernel_matrix(
                X_noise_train, noise_cfg=noise_cfg,
                show_progress=True, desc=f"Train-K {scenario_name}",
            )
            from dataclasses import replace
            test_noise_cfg = replace(noise_cfg, seed=noise_cfg.seed + 1)
            K_test, k_test_t = compute_kernel_matrix(
                X_noise_test, X_noise_train,
                noise_cfg=test_noise_cfg, show_progress=True,
                desc=f"Test-K {scenario_name}",
            )
            kernel_time = k_train_t + k_test_t

        kmetrics = compute_kernel_metrics(
            K_clean, K_train, y_noise_train, label=scenario_name
        )
        svm = SkSVC(
            kernel="precomputed", C=cfg.svm.C,
            class_weight="balanced", probability=False,
            decision_function_shape="ovr", random_state=cfg.data.random_seed,
        )
        t_fit = time.time()
        svm.fit(K_train, y_noise_train)
        fit_t = time.time() - t_fit
        t_inference = time.time()
        y_pred = svm.predict(K_test)
        inference_t = time.time() - t_inference
        macro_f1 = float(f1_score(
            y_noise_test, y_pred, average="macro", zero_division=0
        ))
        bal_acc = float(balanced_accuracy_score(y_noise_test, y_pred))
        if clean_f1 is None:
            clean_f1 = macro_f1

        labels = np.arange(len(dataset["class_names"]))
        cm = confusion_matrix(y_noise_test, y_pred, labels=labels)
        class_fprs = []
        per_class = {}
        for class_index, class_name in enumerate(dataset["class_names"]):
            tp = int(cm[class_index, class_index])
            fn = int(cm[class_index, :].sum() - tp)
            fp = int(cm[:, class_index].sum() - tp)
            tn = int(cm.sum() - tp - fn - fp)
            recall = tp / (tp + fn) if tp + fn else 0.0
            precision = tp / (tp + fp) if tp + fp else 0.0
            class_f1 = (2.0 * precision * recall / (precision + recall)
                        if precision + recall else 0.0)
            fpr = fp / (fp + tn) if fp + tn else 0.0
            class_fprs.append(fpr)
            per_class[f"recall_{class_name}"] = recall
            per_class[f"precision_{class_name}"] = precision
            per_class[f"f1_{class_name}"] = class_f1
            per_class[f"support_{class_name}"] = int(cm[class_index, :].sum())
        decision = np.asarray(svm.decision_function(K_test))
        row = {
            "scenario": scenario_name,
            "_checkpoint_signature": checkpoint_signature,
            "noise_level": noise_cfg.p_depolarizing if noise_cfg else 0.0,
            "p_depolarizing": noise_cfg.p_depolarizing if noise_cfg else 0.0,
            "p_phase_damping": noise_cfg.p_phase_damping if noise_cfg else 0.0,
            "p_amplitude_damping": noise_cfg.p_amplitude_damping if noise_cfg else 0.0,
            "p_readout_error": noise_cfg.p_readout_error if noise_cfg else 0.0,
            "n_shots": noise_cfg.n_shots if noise_cfg else 0,
            "seed": noise_cfg.seed if noise_cfg else cfg.data.random_seed,
            "n_train_kernel": len(y_noise_train),
            "n_test_kernel": len(y_noise_test),
            "train_class_supports": json.dumps({
                name: int(np.sum(y_noise_train == class_id))
                for class_id, name in enumerate(dataset["class_names"])
            }, ensure_ascii=False),
            "test_class_supports": json.dumps({
                name: int(np.sum(y_noise_test == class_id))
                for class_id, name in enumerate(dataset["class_names"])
            }, ensure_ascii=False),
            "sampling_strategy": "proportional_stratified_minimum_one_per_class",
            "macro_f1": macro_f1,
            "balanced_accuracy": bal_acc,
            "f1_degradation_from_clean": macro_f1 - clean_f1,
            "macro_fpr_ovr": float(np.mean(class_fprs)),
            "per_class_recall": json.dumps(per_class, ensure_ascii=False),
            **per_class,
            "support_vector_count": int(np.sum(svm.n_support_)),
            "mean_abs_decision_score": float(np.mean(np.abs(decision))),
            "confusion_matrix": json.dumps(cm.tolist()),
            "kernel_target_alignment": kmetrics.get("noisy_kernel_target_alignment",
                                                     kmetrics.get("kernel_target_alignment", 0.0)),
            "clean_kernel_target_alignment": clean_metrics.get("kernel_target_alignment", 0.0),
            "noise_frobenius_distance": kmetrics.get("noise_frobenius_distance", 0.0),
            "noise_relative_distortion": kmetrics.get("noise_relative_distortion", 0.0),
            "kernel_similarity": kmetrics.get("kernel_similarity", 1.0),
            "kernel_min_eigenvalue": kmetrics.get("noisy_eigenvalue_min", 0.0),
            "kernel_max_eigenvalue": kmetrics.get("noisy_eigenvalue_max", 0.0),
            "n_negative_eigenvalues": kmetrics.get(
                "noisy_n_negative_eigenvalues", 0
            ),
            "noisy_kernel_is_psd": kmetrics.get("noisy_is_psd", False),
            "frobenius_norm": float(np.linalg.norm(K_train, "fro")),
            "kernel_time_sec": kernel_time,
            "fit_time_sec": fit_t,
            "inference_time_sec": inference_t,
            "n_kernel_evaluations": int(len(K_train) * (len(K_train) + 1) / 2
                                          + len(K_test) * len(K_train)),
            "total_time_sec": time.time() - t0,
        }
        all_rows.append(row)
        partial_tmp_path = partial_path + ".tmp"
        pd.DataFrame(all_rows).to_csv(partial_tmp_path, index=False)
        os.replace(partial_tmp_path, partial_path)
        completed_scenarios.add(scenario_name)
        log.metric(
            f"  {scenario_name}: Macro-F1={macro_f1:.4f}, "
            f"KTA={row['kernel_target_alignment']:.4f}, "
            f"similarity={row['kernel_similarity']:.4f}, "
            f"PSD violations={row['n_negative_eigenvalues']}"
        )

    df = pd.DataFrame(all_rows).drop(columns=["_checkpoint_signature"], errors="ignore")
    df.to_csv(os.path.join(results_dir, "table_noise_results.csv"), index=False)
    if os.path.isfile(partial_path):
        os.remove(partial_path)
    log.experiment(f"\n  Noise results saved: {results_dir}")
    return df


# -----------------------------------------------------------------------------
# E5: Privacy (DP epsilon sweep)
# -----------------------------------------------------------------------------

def run_e5_privacy(
    cfg: ExperimentConfig,
    dataset: Dict,
    client_data: List[Tuple[np.ndarray, np.ndarray]],
    epsilon_values: Optional[List[float]] = None,
    results_dir: str = "",
) -> pd.DataFrame:
    """
    E5: Privacy-utility trade-off experiment.

    Tests federated learning under various DP epsilon values.
    """
    results_dir = results_dir or os.path.join(str(RESULTS_DIR), "privacy")
    os.makedirs(results_dir, exist_ok=True)
    epsilon_values = epsilon_values or [float("inf"), 8.0, 4.0, 2.0, 1.0]

    log.experiment(f"\n{'='*65}")
    log.experiment("  E5: PRIVACY EXPERIMENT (DP epsilon sweep)")
    log.experiment(f"{'='*65}")

    all_rows = []
    train_class_counts = np.bincount(
        np.asarray(dataset["y_train"], dtype=int),
        minlength=len(dataset["class_names"]),
    )
    nonzero_counts = train_class_counts[train_class_counts > 0]
    rare_class_ids = np.flatnonzero(
        train_class_counts == nonzero_counts.min()
    ) if len(nonzero_counts) else np.asarray([], dtype=int)

    for eps in epsilon_values:
        eps_tag = "inf" if eps == float("inf") else str(eps)
        priv_mode = "locality" if eps == float("inf") else "dp"

        log.privacy(f"\n  ε={eps_tag}, mode={priv_mode}")

        if priv_mode == "dp" and eps <= 0:
            log.error("  Invalid epsilon! Must be > 0 for DP.")
            continue

        fed_results = run_federated_experiment(
            client_datasets=client_data,
            X_train_enc=dataset["X_train_enc"],
            y_train=dataset["y_train"],
            X_val_enc=dataset["X_val_enc"],
            y_val=dataset["y_val"],
            X_test_enc=dataset["X_test_enc"],
            y_test=dataset["y_test"],
            class_names=dataset["class_names"],
            n_rounds=cfg.federated.n_rounds,
            C=cfg.svm.C,
            aggregation=cfg.federated.aggregation,
            privacy_mode=priv_mode,
            dp_epsilon=eps,
            dp_delta=cfg.privacy.dp_delta,
            dp_clip_norm=cfg.privacy.dp_clip_norm,
            dp_randomness_mode=cfg.privacy.dp_randomness_mode,
            kernel_subsample=cfg.federated.kernel_subsample,
            max_sv=cfg.federated.n_nystrom_landmarks,
            landmark_source=cfg.federated.landmark_source,
            seed=cfg.data.random_seed,
            results_dir=os.path.join(results_dir, f"eps_{eps_tag}"),
            federated_config=cfg.federated,
        )

        test_metrics = fed_results.get("test_metrics", {})
        rare_recalls = []
        for class_id in rare_class_ids:
            class_key = str(dataset["class_names"][int(class_id)]).lower().replace(" ", "_")
            support = test_metrics.get(f"per_class_support_{class_key}", 0)
            if support:
                rare_recalls.append(
                    float(test_metrics.get(f"per_class_recall_{class_key}", 0.0))
                )
        confusion = test_metrics.get("confusion_matrix")
        if isinstance(confusion, str):
            try:
                confusion = np.asarray(json.loads(confusion), dtype=float)
            except (TypeError, ValueError, json.JSONDecodeError):
                confusion = None
        macro_fpr = test_metrics.get("fpr", np.nan)
        if isinstance(confusion, np.ndarray) and confusion.ndim == 2:
            fprs = []
            for class_id in range(confusion.shape[0]):
                tp = confusion[class_id, class_id]
                fp = confusion[:, class_id].sum() - tp
                fn = confusion[class_id, :].sum() - tp
                tn = confusion.sum() - tp - fp - fn
                if fp + tn > 0:
                    fprs.append(fp / (fp + tn))
            macro_fpr = float(np.mean(fprs)) if fprs else np.nan
        row = {
            "epsilon": eps,
            "privacy_mode": priv_mode,
            "dp_delta": cfg.privacy.dp_delta if priv_mode == "dp" else None,
            "macro_f1": test_metrics.get(
                "macro_f1", fed_results.get("final_global_macro_f1", 0.0)
            ),
            "global_macro_f1": test_metrics.get(
                "macro_f1", fed_results.get("final_global_macro_f1", 0.0)
            ),
            "accuracy": test_metrics.get("accuracy", np.nan),
            "balanced_accuracy": test_metrics.get(
                "balanced_accuracy",
                fed_results.get("final_global_test_balanced_accuracy", np.nan),
            ),
            "macro_precision": test_metrics.get("macro_precision", np.nan),
            "macro_recall": test_metrics.get("macro_recall", np.nan),
            "weighted_f1": test_metrics.get("weighted_f1", np.nan),
            "fpr": macro_fpr,
            "rare_class_recall": float(np.mean(rare_recalls)) if rare_recalls else np.nan,
            # DP perturbs clipped client updates, not the fixed shared kernel map.
            "kernel_distortion": 0.0,
            "kernel_distortion_scope": "fixed_nystrom_map; DP on client updates",
            "worst_client_f1": fed_results.get("final_worst_client_f1", 0.0),
            "fairness_gap": fed_results.get("final_fairness_gap", 0.0),
            "total_comm_bytes": fed_results.get("total_comm_bytes", 0),
        }
        all_rows.append(row)
        log.metric(f"  ε={eps_tag}: F1={row['macro_f1']:.4f}, "
                   f"BalAcc={row['balanced_accuracy']:.4f}")

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(results_dir, "privacy_tradeoff.csv"), index=False)
    log.experiment(f"\n  Privacy results saved: {results_dir}")
    return df


# -----------------------------------------------------------------------------
# E8: Scalability
# -----------------------------------------------------------------------------

def run_e8_scalability(
    cfg: ExperimentConfig,
    dataset: Dict,
    sample_sizes: Optional[List[int]] = None,
    results_dir: str = "",
) -> pd.DataFrame:
    """
    E8: Scalability experiment — sample size vs runtime.

    Measures kernel computation time, memory, and performance
    for increasing training set sizes.
    """
    results_dir = results_dir or os.path.join(str(RESULTS_DIR), "scalability")
    os.makedirs(results_dir, exist_ok=True)
    sample_sizes = sample_sizes or [50, 100, 200, 300, 500]

    log.experiment(f"\n{'='*65}")
    log.experiment("  E8: SCALABILITY EXPERIMENT")
    log.experiment(f"{'='*65}")

    from sklearn.svm import SVC as SkSVC
    from sklearn.metrics import f1_score as skf1

    all_rows = []
    X_all = dataset["X_train_enc"]
    y_all = dataset["y_train"]
    X_test = dataset["X_test_enc"]
    y_test = dataset["y_test"]

    required_max = max(sample_sizes) if sample_sizes else len(X_all)
    if required_max > len(X_all):
        log.experiment(
            f"  Loading {required_max} train rows for scalability; "
            "using the shared train-fitted preprocessor."
        )
        X_raw, y_all, _, loaded_class_names = load_ciciot2023_split(
            cfg.data.train_csv, n_total=required_max, task=cfg.data.task,
            min_samples_per_raw_label=cfg.data.min_samples_per_raw_label,
            seed=cfg.data.random_seed, label="SCALABILITY TRAIN",
        )
        if list(loaded_class_names) != list(dataset["class_names"]):
            raise ValueError("Scalability sample class mapping differs from shared dataset")
        X_all = dataset["preprocessor"].transform(X_raw)

    for n in sample_sizes:
        if n > len(X_all):
            log.warning(f"  n={n} > available {len(X_all)} samples — skipping")
            continue

        log.experiment(f"\n  Sample size: {n}")
        # Preserve the source training distribution at each sample budget.
        idx = stratified_sample_indices(
            y_all, n_samples=n, seed=cfg.data.random_seed, min_per_class=1
        )

        X_n = X_all[idx]
        y_n = y_all[idx]

        mem_before = get_memory_mb()
        t0 = time.time()

        # Kernel computation
        K_train, k_train_t = compute_kernel_matrix(
            X_n, show_progress=False, desc=f"Train n={n}",
        )
        K_test, k_test_t = compute_kernel_matrix(
            X_test, X_n, show_progress=False, desc=f"Test n={n}",
        )
        kernel_time = k_train_t + k_test_t
        n_effective = len(X_n)
        n_kernel_evals = n_effective * (n_effective + 1) // 2 + len(X_test) * n_effective
        # Exact kernels now prepare each training state once for the Gram
        # matrix, then prepare test and training states once for rectangular
        # inference. This is the number of statevector circuit evaluations,
        # distinct from the number of pairwise kernel values returned.
        n_circuit_executions = 2 * n_effective + len(X_test)

        mem_after = get_memory_mb()

        # Train
        t_fit = time.time()
        svm = SkSVC(
            kernel="precomputed", C=cfg.svm.C,
            class_weight="balanced", random_state=cfg.data.random_seed,
        )
        svm.fit(K_train, y_n)
        fit_t = time.time() - t_fit

        # Infer
        t_inf = time.time()
        y_pred = svm.predict(K_test)
        inf_t = time.time() - t_inf

        total_t = time.time() - t0
        macro_f1 = float(skf1(y_test, y_pred, average="macro", zero_division=0))

        row = {
            "n_samples": n_effective,
            "requested_sample_size": n,
            "n_kernel_evaluations": n_kernel_evals,
            "n_circuit_executions": n_circuit_executions,
            "kernel_time_sec": kernel_time,
            "fit_time_sec": fit_t,
            "inference_time_sec": inf_t,
            "total_time_sec": total_t,
            "memory_delta_mb": float(mem_after - mem_before),
            "kernel_matrix_size_kb": n_effective * n_effective * 8 / 1024,
            "macro_f1": macro_f1,
            "train_class_supports": json.dumps({
                name: int(np.sum(y_n == class_id))
                for class_id, name in enumerate(dataset["class_names"])
            }, ensure_ascii=False),
            "test_class_supports": json.dumps({
                name: int(np.sum(y_test == class_id))
                for class_id, name in enumerate(dataset["class_names"])
            }, ensure_ascii=False),
            "train_sampling_strategy": "proportional_stratified_minimum_one_per_class",
        }
        all_rows.append(row)
        log.metric(f"  n={n}: kernel={kernel_time:.1f}s, F1={macro_f1:.4f}, "
                   f"evals={n_kernel_evals:,}")

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(results_dir, "scalability_results.csv"), index=False)
    log.experiment(f"\n  Scalability results saved: {results_dir}")
    return df


# -----------------------------------------------------------------------------
# E9: Ablation Study
# -----------------------------------------------------------------------------

def run_e9_ablation(
    cfg: ExperimentConfig,
    dataset: Dict,
    client_data: List[Tuple[np.ndarray, np.ndarray]],
    results_dir: str = "",
) -> pd.DataFrame:
    """
    E9: Ablation study — systematically remove proposal components.

    Ablation A: Class-aware aggregation OFF/ON
    Ablation B: Noise-aware aggregation OFF/ON
    Ablation C: DP OFF/ON
    Ablation D: Quantum noise OFF/ON
    Ablation E: IID vs Non-IID
    """
    results_dir = results_dir or os.path.join(str(RESULTS_DIR), "ablations")
    os.makedirs(results_dir, exist_ok=True)

    log.experiment(f"\n{'='*65}")
    log.experiment("  E9: ABLATION STUDY")
    log.experiment(f"{'='*65}")

    def run_variant(
        name, run_cfg, run_dataset, run_clients, aggregation="fed_class_noise",
        class_exp=0.5, noise_exp=0.5, privacy_mode="locality",
        noise_enabled=False, partition="IID", alpha=None, kernel_mode="compressed",
    ):
        noise_cfgs = None
        if noise_enabled:
            noise_cfgs = [NISQNoiseConfig(
                p_depolarizing=0.01, p_phase_damping=0.005,
                p_amplitude_damping=0.0, p_readout_error=0.0,
                seed=run_cfg.data.random_seed + k,
            ) for k in range(len(run_clients))]
        exact_n = len(run_dataset["X_train_enc"])
        if kernel_mode == "full_local_gram":
            # Use every private client row for its local Gram calculation;
            # the shared server map remains Nyström to preserve the actual
            # federated architecture and avoid reclassifying private rows as
            # public calibration landmarks.
            max_sv = min(run_cfg.federated.n_nystrom_landmarks, exact_n)
            local_subsample = max(len(X_k) for X_k, _ in run_clients)
        else:
            max_sv = min(run_cfg.federated.n_nystrom_landmarks, exact_n)
            local_subsample = run_cfg.federated.kernel_subsample

        fed_results = run_federated_experiment(
            client_datasets=run_clients,
            X_train_enc=run_dataset["X_train_enc"], y_train=run_dataset["y_train"],
            X_val_enc=run_dataset["X_val_enc"], y_val=run_dataset["y_val"],
            X_test_enc=run_dataset["X_test_enc"], y_test=run_dataset["y_test"],
            class_names=run_dataset["class_names"],
            n_rounds=run_cfg.federated.n_rounds, C=run_cfg.svm.C,
            aggregation=aggregation, class_weight_exp=class_exp,
            noise_weight_exp=noise_exp, noise_configs=noise_cfgs,
            privacy_mode=privacy_mode, dp_epsilon=run_cfg.privacy.dp_epsilon,
            dp_delta=run_cfg.privacy.dp_delta,
            dp_clip_norm=run_cfg.privacy.dp_clip_norm,
            dp_randomness_mode=run_cfg.privacy.dp_randomness_mode,
            kernel_subsample=local_subsample, max_sv=max_sv,
            landmark_source=run_cfg.federated.landmark_source,
            seed=run_cfg.data.random_seed,
            results_dir=os.path.join(results_dir, name),
            federated_config=run_cfg.federated,
        )
        return {
            "ablation": name,
            "seed": run_cfg.data.random_seed,
            "task": run_cfg.data.task,
            "partition": partition,
            "dirichlet_alpha": alpha,
            "aggregation": aggregation,
            "class_weight_exp": class_exp,
            "noise_weight_exp": noise_exp,
            "privacy_mode": privacy_mode,
            "quantum_noise": bool(noise_enabled),
            "kernel_mode": kernel_mode,
            "kernel_comparison_scope": "client_local_gram; shared_server_map_is_nystrom",
            "n_global_landmarks": max_sv,
            "global_macro_f1": fed_results.get("final_global_macro_f1", 0.0),
            "test_balanced_accuracy": fed_results.get(
                "final_global_test_balanced_accuracy", 0.0
            ),
            "worst_client_f1": fed_results.get("final_worst_client_f1", 0.0),
            "best_client_f1": fed_results.get("final_best_client_f1", 0.0),
            "fairness_gap": fed_results.get("final_fairness_gap", 0.0),
            "total_comm_bytes": fed_results.get("total_comm_bytes", 0),
            "status": "completed",
        }

    default_variants = [
        {"name": "Full_Proposed", "aggregation": "fed_class_noise",
         "class_weight_exp": 0.5, "noise_weight_exp": 0.5},
        {"name": "A_NoClassAware", "aggregation": "fed_sample",
         "class_weight_exp": 0.0, "noise_weight_exp": 0.0},
        {"name": "B_NoNoiseAware", "aggregation": "fed_class",
         "class_weight_exp": 0.5, "noise_weight_exp": 0.0},
        {"name": "C_ClientUpdateDP_ON", "aggregation": "fed_class_noise",
         "class_weight_exp": 0.5, "noise_weight_exp": 0.5,
         "privacy_mode": "dp", "dp_epsilon": 8.0},
        {"name": "D_QuantumNoise_ON", "aggregation": "fed_class_noise",
         "class_weight_exp": 0.5, "noise_weight_exp": 0.5,
         "quantum_noise": True},
        {"name": "E_NonIID_alpha_0.3", "aggregation": "fed_class_noise",
         "class_weight_exp": 0.5, "noise_weight_exp": 0.5,
         "partition": "dirichlet", "dirichlet_alpha": 0.3},
        {"name": "F_AlternateTask", "aggregation": "fed_class_noise",
         "class_weight_exp": 0.5, "noise_weight_exp": 0.5, "task":
         "multiclass" if cfg.data.task == "binary" else "binary"},
        {"name": "G_FullLocalGram", "aggregation": "fed_class_noise",
         "class_weight_exp": 0.5, "noise_weight_exp": 0.5,
         "kernel_mode": "full_local_gram"},
    ]
    variants = cfg.ablation_variants or default_variants
    dataset_cache = {cfg.data.task: (cfg, dataset)}
    all_rows = []

    for spec in variants:
        name = str(spec.get("name", f"variant_{len(all_rows) + 1}"))
        run_cfg = copy.deepcopy(cfg)
        task = str(spec.get("task", cfg.data.task))
        if name.startswith("F_") and task == cfg.data.task:
            task = "multiclass" if cfg.data.task == "binary" else "binary"
        if task not in dataset_cache:
            run_cfg.data.task = task
            task_dir = os.path.join(results_dir, f"task_{task}")
            task_dataset = build_quantum_dataset(
                run_cfg.data, seed=run_cfg.data.random_seed, results_dir=task_dir,
                preprocessor_save_path=os.path.join(task_dir, "preprocessor.pkl"),
            )
            dataset_cache[task] = (run_cfg, task_dataset)
        task_cfg, run_dataset = dataset_cache[task]
        run_cfg = copy.deepcopy(task_cfg)

        alpha = spec.get("dirichlet_alpha", spec.get("alpha"))
        partition_kind = str(spec.get("partition", spec.get("partition_type", "iid"))).lower()
        if alpha is None and partition_kind in {"iid", "none"}:
            run_clients, _ = iid_partition(
                run_dataset["X_train_enc"], run_dataset["y_train"],
                n_clients=run_cfg.federated.n_clients,
                seed=run_cfg.data.random_seed,
                class_names=run_dataset["class_names"],
            )
            partition_label = "IID"
        elif alpha is not None and float(alpha) >= 100.0:
            run_clients, _ = iid_partition(
                run_dataset["X_train_enc"], run_dataset["y_train"],
                n_clients=run_cfg.federated.n_clients,
                seed=run_cfg.data.random_seed,
                class_names=run_dataset["class_names"],
            )
            partition_label = "IID"
        else:
            alpha = float(alpha if alpha is not None else run_cfg.federated.dirichlet_alpha)
            run_clients, _ = dirichlet_partition(
                run_dataset["X_train_enc"], run_dataset["y_train"],
                n_clients=run_cfg.federated.n_clients, alpha=alpha,
                seed=run_cfg.data.random_seed,
                class_names=run_dataset["class_names"],
            )
            partition_label = "Dirichlet"

        aggregation = str(spec.get("aggregation", run_cfg.federated.aggregation))
        class_exp = float(spec.get("class_weight_exp",
                                   spec.get("class_weight_exponent",
                                            run_cfg.federated.class_weight_exponent)))
        noise_exp = float(spec.get("noise_weight_exp",
                                   spec.get("noise_weight_exponent",
                                            run_cfg.federated.noise_weight_exponent)))
        privacy_mode = str(spec.get("privacy_mode", run_cfg.privacy.mode))
        run_cfg.privacy.mode = privacy_mode
        if privacy_mode == "dp":
            run_cfg.privacy.dp_randomness_mode = spec.get(
                "dp_randomness_mode", run_cfg.privacy.dp_randomness_mode
            )
            run_cfg.privacy.dp_epsilon = float(spec.get(
                "dp_epsilon", run_cfg.privacy.dp_epsilon
            ))
            if not np.isfinite(run_cfg.privacy.dp_epsilon):
                run_cfg.privacy.dp_epsilon = 8.0
        noise_enabled = bool(spec.get("quantum_noise", spec.get("noise_enabled", False)))
        kernel_mode = str(spec.get("kernel_mode", "compressed"))
        log.experiment(
            f"\n  Ablation {name}: task={task}, partition={partition_label}, "
            f"aggregation={aggregation}, privacy={privacy_mode}"
        )
        all_rows.append(run_variant(
            name, run_cfg, run_dataset, run_clients,
            aggregation=aggregation, class_exp=class_exp, noise_exp=noise_exp,
            privacy_mode=privacy_mode, noise_enabled=noise_enabled,
            partition=partition_label, alpha=alpha, kernel_mode=kernel_mode,
        ))

    # Conditional prompt item: there is no trainable feature-map optimizer in
    # this fixed-kernel project. Keep the unsupported comparison explicit.
    all_rows.append({
        "ablation": "H_Fixed_vs_Trainable",
        "seed": cfg.data.random_seed,
        "task": cfg.data.task,
        "kernel_mode": "fixed_only",
        "status": "not_implemented",
        "reason": "Trainable quantum kernel is outside the implemented fixed-kernel model.",
    })

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(results_dir, "ablation_results.csv"), index=False)
    df.to_csv(os.path.join(results_dir, "raw_results.csv"), index=False)
    communication_cols = [
        col for col in ["ablation", "seed", "task", "kernel_mode",
                        "kernel_comparison_scope", "n_global_landmarks",
                        "total_comm_bytes"] if col in df.columns
    ]
    df[communication_cols].to_csv(
        os.path.join(results_dir, "communication_results.csv"), index=False
    )
    log.experiment(f"\n  Ablation results saved: {results_dir}")
    return df


# -----------------------------------------------------------------------------
# E2: Local vs Federated
# -----------------------------------------------------------------------------

def run_e2_local_vs_federated(
    cfg: ExperimentConfig,
    dataset: Dict,
    client_data: List[Tuple[np.ndarray, np.ndarray]],
    results_dir: str = "",
) -> pd.DataFrame:
    """
    E2: Compare local-only QKSVM vs federated QKSVM.

    Each client trains independently (no federation) and compares
    against the global federated model.
    """
    from sklearn.svm import SVC as SkSVC
    from sklearn.metrics import balanced_accuracy_score, f1_score as skf1

    results_dir = results_dir or os.path.join(str(RESULTS_DIR), "local_vs_fed")
    os.makedirs(results_dir, exist_ok=True)

    log.experiment(f"\n{'='*65}")
    log.experiment("  E2: LOCAL vs FEDERATED")
    log.experiment(f"{'='*65}")

    all_rows = []

    # Federated run
    log.experiment("\n  Running federated experiment...")
    fed_results = run_federated_experiment(
        client_datasets=client_data,
        X_train_enc=dataset["X_train_enc"],
        y_train=dataset["y_train"],
        X_val_enc=dataset["X_val_enc"],
        y_val=dataset["y_val"],
        X_test_enc=dataset["X_test_enc"],
        y_test=dataset["y_test"],
        class_names=dataset["class_names"],
        n_rounds=cfg.federated.n_rounds,
        C=cfg.svm.C,
        aggregation=cfg.federated.aggregation,
        privacy_mode=cfg.privacy.mode,
        dp_epsilon=cfg.privacy.dp_epsilon,
        dp_delta=cfg.privacy.dp_delta,
        dp_clip_norm=cfg.privacy.dp_clip_norm,
            dp_randomness_mode=cfg.privacy.dp_randomness_mode,
        kernel_subsample=cfg.federated.kernel_subsample,
        max_sv=cfg.federated.n_nystrom_landmarks,
        landmark_source=cfg.federated.landmark_source,
        seed=cfg.data.random_seed,
        results_dir=os.path.join(results_dir, "federated"),
        federated_config=cfg.federated,
    )
    all_rows.append({
        "model": "Fed-QKSVM",
        "macro_f1": fed_results.get("final_global_macro_f1", 0.0),
        "balanced_accuracy": fed_results.get(
            "final_global_test_balanced_accuracy", 0.0
        ),
        "worst_client_f1": fed_results.get("final_worst_client_f1", 0.0),
        "best_client_f1": fed_results.get("final_best_client_f1", 0.0),
        "fairness_gap": fed_results.get("final_fairness_gap", 0.0),
        "total_comm_bytes": fed_results.get("total_comm_bytes", 0),
    })

    # Reuse the exact row indices used by the encoded quantum clients so the
    # raw-feature classical FedAvg baseline has identical client membership.
    shared_indices = iid_partition_indices(
        dataset["y_train"], n_clients=len(client_data), seed=cfg.data.random_seed,
    )
    if len(shared_indices) != len(client_data):
        raise RuntimeError("E2 client partition count does not match the quantum run")
    for client_id, (indices, (X_client_enc, y_client)) in enumerate(
        zip(shared_indices, client_data)
    ):
        if (
            not np.array_equal(X_client_enc, dataset["X_train_enc"][indices])
            or not np.array_equal(y_client, dataset["y_train"][indices])
        ):
            raise RuntimeError(
                f"E2 quantum client {client_id} does not match the shared IID row partition"
            )
    raw_clients = [
        (dataset["X_train"][indices], dataset["y_train"][indices])
        for indices in shared_indices
    ]
    # The classical FedAvg references use the same deterministic client-local
    # evaluation shards as the quantum federation. Only confusion counts are
    # combined for global validation/test metrics.
    validation_shards_raw = _partition_evaluation_data(
        dataset["X_val"], dataset["y_val"], len(client_data), cfg.data.random_seed + 71
    )
    validation_shards_pca = _partition_evaluation_data(
        dataset["X_val_enc"], dataset["y_val"], len(client_data), cfg.data.random_seed + 71
    )
    test_shards_raw = _partition_evaluation_data(
        dataset["X_test"], dataset["y_test"], len(client_data), cfg.data.random_seed + 97
    )
    test_shards_pca = _partition_evaluation_data(
        dataset["X_test_enc"], dataset["y_test"], len(client_data), cfg.data.random_seed + 97
    )
    classical_fed = run_classical_federated_baseline(
        client_datasets=raw_clients,
        X_train=dataset["X_train"], y_train=dataset["y_train"],
        X_test=dataset["X_test"], y_test=dataset["y_test"],
        class_names=dataset["class_names"], task=cfg.data.task,
        seed=cfg.data.random_seed, n_rounds=cfg.federated.n_rounds,
        client_validation_datasets=validation_shards_raw,
        client_test_datasets=test_shards_raw,
        round_metrics_path=os.path.join(results_dir, "classical_fedavg_round_metrics.csv"),
    )
    pd.DataFrame([classical_fed.to_flat_dict()]).to_csv(
        os.path.join(results_dir, "classical_fedavg_metrics.csv"), index=False
    )
    all_rows.append({
        "model": classical_fed.model_name,
        "macro_f1": classical_fed.macro_f1,
        "balanced_accuracy": classical_fed.balanced_accuracy,
        "worst_client_f1": np.nan,
        "best_client_f1": np.nan,
        "fairness_gap": np.nan,
        "total_comm_bytes": classical_fed.total_comm_bytes,
    })
    pca_classical_fed = run_classical_federated_baseline(
        client_datasets=client_data,
        X_train=dataset["X_train_enc"], y_train=dataset["y_train"],
        X_test=dataset["X_test_enc"], y_test=dataset["y_test"],
        class_names=dataset["class_names"], task=cfg.data.task,
        seed=cfg.data.random_seed, n_rounds=cfg.federated.n_rounds,
        client_validation_datasets=validation_shards_pca,
        client_test_datasets=test_shards_pca,
        round_metrics_path=os.path.join(results_dir, "classical_fedavg_pca4_round_metrics.csv"),
    )
    pd.DataFrame([pca_classical_fed.to_flat_dict()]).to_csv(
        os.path.join(results_dir, "classical_fedavg_pca4_metrics.csv"), index=False
    )
    all_rows.append({
        "model": "Classical-FedAvg-LogisticRegression-PCA4",
        "macro_f1": pca_classical_fed.macro_f1,
        "balanced_accuracy": pca_classical_fed.balanced_accuracy,
        "worst_client_f1": np.nan,
        "best_client_f1": np.nan,
        "fairness_gap": np.nan,
        "total_comm_bytes": pca_classical_fed.total_comm_bytes,
    })

    # Local-only runs: each client trains independently on its data
    log.experiment("\n  Running local-only experiments...")
    local_metrics = []
    for k, (X_k, y_k) in enumerate(client_data):
        if len(np.unique(y_k)) < 2:
            log.warning(f"  Client {k}: only 1 class, skipping local eval")
            continue
        local_start = time.time()
        K_k, local_train_kernel_time = compute_kernel_matrix(X_k, show_progress=False)
        K_test, local_test_kernel_time = compute_kernel_matrix(
            dataset["X_test_enc"], X_k, show_progress=False
        )
        svm = SkSVC(
            kernel="precomputed", C=cfg.svm.C,
            class_weight="balanced", random_state=cfg.data.random_seed,
        )
        fit_start = time.time()
        svm.fit(K_k, y_k)
        fit_time = time.time() - fit_start
        inference_start = time.time()
        y_pred = svm.predict(K_test)
        inference_time = time.time() - inference_start
        local_metric = evaluate_predictions(
            dataset["y_test"], y_pred, class_names=dataset["class_names"],
            task=cfg.data.task, model_name=f"Local-QKSVM-C{k}",
            experiment_name="E2_local_qksvm", seed=cfg.data.random_seed,
            n_train=len(y_k), train_time_sec=fit_time,
            inference_time_sec=inference_time,
            kernel_time_sec=local_train_kernel_time + local_test_kernel_time,
            print_report=False,
        )
        local_metric.total_time_sec = time.time() - local_start
        local_metrics.append(local_metric)
        f1 = local_metric.macro_f1
        balanced_acc = local_metric.balanced_accuracy
        log.metric(f"  Client {k} local Macro-F1: {f1:.4f}")
        all_rows.append({
            "model": f"Local-QKSVM-C{k}",
            "accuracy": local_metric.accuracy,
            "macro_f1": f1,
            "balanced_accuracy": balanced_acc,
            "worst_client_f1": None,
            "best_client_f1": None,
            "fairness_gap": None,
            "total_comm_bytes": 0,
            "total_time_sec": local_metric.total_time_sec,
        })

    if local_metrics:
        save_metrics_to_csv(
            local_metrics, os.path.join(results_dir, "local_qksvm_metrics.csv")
        )

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(results_dir, "table_local_vs_fed.csv"), index=False)
    log.experiment(f"\n  E2 results saved: {results_dir}")
    return df


# -----------------------------------------------------------------------------
# E4: Aggregation Strategy Comparison
# -----------------------------------------------------------------------------

def run_e4_aggregation(
    cfg: ExperimentConfig,
    dataset: Dict,
    client_data: List[Tuple[np.ndarray, np.ndarray]],
    results_dir: str = "",
) -> pd.DataFrame:
    """
    E4: Compare aggregation strategies.

    FedSample vs FedClass vs FedClassNoise (proposed)
    """
    results_dir = results_dir or os.path.join(str(RESULTS_DIR), "aggregation")
    os.makedirs(results_dir, exist_ok=True)

    log.experiment(f"\n{'='*65}")
    log.experiment("  E4: AGGREGATION STRATEGY COMPARISON")
    log.experiment(f"{'='*65}")

    strategies = [
        {"name": "FedSample", "agg": "fed_sample",
         "class_exp": 0.0, "noise_exp": 0.0},
        {"name": "FedClass", "agg": "fed_class",
         "class_exp": 0.5, "noise_exp": 0.0},
        {"name": "FedClassNoise (proposed)", "agg": "fed_class_noise",
         "class_exp": 0.5, "noise_exp": 0.5},
    ]

    all_rows = []
    for strat in strategies:
        log.experiment(f"\n  Strategy: {strat['name']}")
        t0 = time.time()

        fed_results = run_federated_experiment(
            client_datasets=client_data,
            X_train_enc=dataset["X_train_enc"],
            y_train=dataset["y_train"],
            X_val_enc=dataset["X_val_enc"],
            y_val=dataset["y_val"],
            X_test_enc=dataset["X_test_enc"],
            y_test=dataset["y_test"],
            class_names=dataset["class_names"],
            n_rounds=cfg.federated.n_rounds,
            C=cfg.svm.C,
            aggregation=strat["agg"],
            class_weight_exp=strat["class_exp"],
            noise_weight_exp=strat["noise_exp"],
            privacy_mode=cfg.privacy.mode,
            dp_epsilon=cfg.privacy.dp_epsilon,
            dp_delta=cfg.privacy.dp_delta,
            dp_clip_norm=cfg.privacy.dp_clip_norm,
            dp_randomness_mode=cfg.privacy.dp_randomness_mode,
            kernel_subsample=cfg.federated.kernel_subsample,
            max_sv=cfg.federated.n_nystrom_landmarks,
            landmark_source=cfg.federated.landmark_source,
            seed=cfg.data.random_seed,
            results_dir=os.path.join(results_dir, strat["agg"]),
            federated_config=cfg.federated,
        )

        row = {
            "strategy": strat["name"],
            "aggregation": strat["agg"],
            "class_weight_exp": strat["class_exp"],
            "noise_weight_exp": strat["noise_exp"],
            "global_macro_f1": fed_results.get("final_global_macro_f1", 0.0),
            "balanced_accuracy": fed_results.get(
                "final_global_test_balanced_accuracy", 0.0
            ),
            "worst_client_f1": fed_results.get("final_worst_client_f1", 0.0),
            "best_client_f1": fed_results.get("final_best_client_f1", 0.0),
            "fairness_gap": fed_results.get("final_fairness_gap", 0.0),
            "total_comm_bytes": fed_results.get("total_comm_bytes", 0),
            "runtime_sec": time.time() - t0,
        }
        all_rows.append(row)
        log.metric(f"  {strat['name']}: F1={row['global_macro_f1']:.4f}, "
                   f"FairnessGap={row['fairness_gap']:.4f}")

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(results_dir, "table_aggregation_results.csv"), index=False)
    log.experiment(f"\n  Aggregation results saved: {results_dir}")
    return df


# -----------------------------------------------------------------------------
# E7: Heterogeneous Client Noise
# -----------------------------------------------------------------------------

def run_e7_heterogeneous_clients(
    cfg: ExperimentConfig,
    dataset: Dict,
    client_data: List[Tuple[np.ndarray, np.ndarray]],
    results_dir: str = "",
) -> pd.DataFrame:
    """
    E7: Heterogeneous quantum noise across clients.

    Client 0: clean (p=0.0)
    Client 1: low noise (p=0.005)
    Client 2: medium noise (p=0.01)
    Client 3: high noise (p=0.02)
    Client 4+: shot-noise-heavy
    """
    results_dir = results_dir or os.path.join(str(RESULTS_DIR), "heterogeneous")
    os.makedirs(results_dir, exist_ok=True)
    n_clients = len(client_data)

    log.experiment(f"\n{'='*65}")
    log.experiment("  E7: HETEROGENEOUS CLIENT NOISE")
    log.experiment(f"{'='*65}")

    # Five explicit backends ensure the experiment includes different channel
    # types even when the project's ordinary federation uses only three clients.
    heterogeneous_clients, _ = iid_partition(
        dataset["X_train_enc"], dataset["y_train"], n_clients=5,
        seed=cfg.data.random_seed, class_names=dataset["class_names"],
    )
    n_clients = len(heterogeneous_clients)
    noise_cfgs = [
        NISQNoiseConfig(p_depolarizing=0.005, p_phase_damping=0.0,
                        p_amplitude_damping=0.0, p_readout_error=0.0,
                        seed=cfg.data.random_seed + 0),
        NISQNoiseConfig(p_depolarizing=0.01, p_phase_damping=0.005,
                        p_amplitude_damping=0.0, p_readout_error=0.0,
                        seed=cfg.data.random_seed + 1),
        NISQNoiseConfig(p_depolarizing=0.05, p_phase_damping=0.025,
                        p_amplitude_damping=0.0, p_readout_error=0.0,
                        seed=cfg.data.random_seed + 2),
        NISQNoiseConfig(p_depolarizing=0.0, p_phase_damping=0.0,
                        p_amplitude_damping=0.0, p_readout_error=0.05,
                        seed=cfg.data.random_seed + 3),
        NISQNoiseConfig(p_depolarizing=0.0, p_phase_damping=0.0,
                        p_amplitude_damping=0.0, p_readout_error=0.0,
                        n_shots=256, seed=cfg.data.random_seed + 4),
    ]
    for k, noise_cfg in enumerate(noise_cfgs):
        log.experiment(f"  Client {k}: {noise_cfg.to_dict()}")

    # Compare against equal depolarizing+phase noise on every client.
    log.experiment("\n  Running homogeneous baseline (p_depol=0.01, p_phase=0.005)...")
    homo_cfgs = [NISQNoiseConfig(
        p_depolarizing=0.01, p_phase_damping=0.005,
        p_amplitude_damping=0.0, p_readout_error=0.0,
        seed=cfg.data.random_seed + k,
    ) for k in range(n_clients)]

    fed_homo = run_federated_experiment(
        client_datasets=heterogeneous_clients,
        X_train_enc=dataset["X_train_enc"],
        y_train=dataset["y_train"],
        X_val_enc=dataset["X_val_enc"],
        y_val=dataset["y_val"],
        X_test_enc=dataset["X_test_enc"],
        y_test=dataset["y_test"],
        class_names=dataset["class_names"],
        n_rounds=cfg.federated.n_rounds,
        C=cfg.svm.C,
        aggregation="fed_class_noise",
        class_weight_exp=cfg.federated.class_weight_exponent,
        noise_weight_exp=cfg.federated.noise_weight_exponent,
        privacy_mode="locality",
        dp_epsilon=cfg.privacy.dp_epsilon,
        dp_delta=cfg.privacy.dp_delta,
        dp_clip_norm=cfg.privacy.dp_clip_norm,
            dp_randomness_mode=cfg.privacy.dp_randomness_mode,
        noise_configs=homo_cfgs,
        kernel_subsample=cfg.federated.kernel_subsample,
        max_sv=cfg.federated.n_nystrom_landmarks,
        landmark_source=cfg.federated.landmark_source,
        seed=cfg.data.random_seed,
        results_dir=os.path.join(results_dir, "homogeneous"),
        federated_config=cfg.federated,
    )

    # Comparison 2: Heterogeneous noise (proposed)
    log.experiment("\n  Running heterogeneous noise experiment...")
    fed_hetero = run_federated_experiment(
        client_datasets=heterogeneous_clients,
        X_train_enc=dataset["X_train_enc"],
        y_train=dataset["y_train"],
        X_val_enc=dataset["X_val_enc"],
        y_val=dataset["y_val"],
        X_test_enc=dataset["X_test_enc"],
        y_test=dataset["y_test"],
        class_names=dataset["class_names"],
        n_rounds=cfg.federated.n_rounds,
        C=cfg.svm.C,
        aggregation="fed_class_noise",
        class_weight_exp=cfg.federated.class_weight_exponent,
        noise_weight_exp=cfg.federated.noise_weight_exponent,
        privacy_mode="locality",
        dp_epsilon=cfg.privacy.dp_epsilon,
        dp_delta=cfg.privacy.dp_delta,
        dp_clip_norm=cfg.privacy.dp_clip_norm,
            dp_randomness_mode=cfg.privacy.dp_randomness_mode,
        noise_configs=noise_cfgs,
        kernel_subsample=cfg.federated.kernel_subsample,
        max_sv=cfg.federated.n_nystrom_landmarks,
        landmark_source=cfg.federated.landmark_source,
        seed=cfg.data.random_seed,
        results_dir=os.path.join(results_dir, "heterogeneous"),
        federated_config=cfg.federated,
    )

    rows = [
        {
            "scenario": "Homogeneous (p=0.01 all)",
            "n_clients": n_clients,
            "global_macro_f1": fed_homo.get("final_global_macro_f1", 0.0),
            "worst_client_f1": fed_homo.get("final_worst_client_f1", 0.0),
            "fairness_gap": fed_homo.get("final_fairness_gap", 0.0),
            "mean_backend_quality": float(np.mean(
                fed_homo["round_metrics"][-1].get("client_kernel_quality", [np.nan])
            )),
            "client_noise_profiles": json.dumps(
                [c.to_dict() for c in homo_cfgs], sort_keys=True
            ),
        },
        {
            "scenario": "Heterogeneous (depolarizing, readout, finite-shots)",
            "n_clients": n_clients,
            "global_macro_f1": fed_hetero.get("final_global_macro_f1", 0.0),
            "worst_client_f1": fed_hetero.get("final_worst_client_f1", 0.0),
            "fairness_gap": fed_hetero.get("final_fairness_gap", 0.0),
            "mean_backend_quality": float(np.mean(
                fed_hetero["round_metrics"][-1].get("client_kernel_quality", [np.nan])
            )),
            "client_noise_profiles": json.dumps(
                [c.to_dict() for c in noise_cfgs], sort_keys=True
            ),
        },
    ]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "table_heterogeneous_results.csv"), index=False)
    pd.DataFrame([
        {"client_id": k, **noise_cfg.to_dict(),
         "backend_quality": fed_hetero["round_metrics"][-1]
         .get("client_kernel_quality", [np.nan] * n_clients)[k],
         "aggregation_weight": fed_hetero["round_metrics"][-1]
         .get("aggregation_weights", [np.nan] * n_clients)[k]}
        for k, noise_cfg in enumerate(noise_cfgs)
    ]).to_csv(os.path.join(results_dir, "client_backend_profiles.csv"), index=False)
    log.experiment(f"\n  E7 results saved: {results_dir}")
    return df
