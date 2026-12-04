"""
=============================================================================
run_experiments.py — Master Experiment Runner
=============================================================================
Project: Privacy-Preserving IIoT IDS via Federated Quantum Kernel SVM

Usage:
    python run_experiments.py --suite smoke
    python run_experiments.py --suite baseline
    python run_experiments.py --suite federated
    python run_experiments.py --suite non_iid
    python run_experiments.py --suite local_vs_fed
    python run_experiments.py --suite aggregation
    python run_experiments.py --suite heterogeneous
    python run_experiments.py --suite privacy
    python run_experiments.py --suite nisq
    python run_experiments.py --suite ablation
    python run_experiments.py --suite scalability
    python run_experiments.py --suite full

Suites:
    smoke       — Quick sanity check (~5 min)
    baseline    — Classical + centralized QKSVM baselines
    federated   — Federated experiment with default config
    non_iid     — Non-IID heterogeneity sweep
    privacy     — DP epsilon sweep
    nisq        — NISQ noise sweep
    ablation    — Ablation study
    scalability — Scalability analysis
    full        — All of the above (WARNING: may take hours)
=============================================================================
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import platform
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

from src.provenance import fingerprint_files, implementation_fingerprint
from src.config import (
    ExperimentConfig, DataConfig, QuantumConfig, FederatedConfig,
    PrivacyConfig, SVMConfig, RESULTS_DIR, LOGS_DIR, get_default_config,
)
from src.logger import get_logger
from src.data_pipeline import (
    build_quantum_dataset, dirichlet_partition, iid_partition,
    save_partition_distribution,
)
from src.quantum_kernel import validate_kernel_circuit, N_QUBITS
from src.federation import run_federated_experiment, NISQNoiseConfig as FedNoiseCfg
from src.quantum_kernel import NISQNoiseConfig
from src.baselines import (
    run_classical_baselines, run_centralized_qksvm,
    run_local_only_qksvm, build_comparison_table,
)
from src.experiments import (
    run_e1_centralized_baseline, run_e2_local_vs_federated,
    run_e3_non_iid, run_e4_aggregation, run_e5_privacy,
    run_e6_nisq_noise, run_e7_heterogeneous_clients,
    run_e8_scalability, run_e9_ablation,
    save_experiment_manifest, save_phase_summary,
)
from src.metrics import evaluate_predictions, get_memory_mb
from src.visualization import (
    plot_class_distribution, plot_client_distribution,
    plot_dirichlet_visualization, plot_federated_convergence,
    plot_model_comparison, plot_noise_analysis, plot_privacy_tradeoff,
    plot_scalability, plot_confusion_matrix, plot_client_fairness,
    plot_ablation_comparison, plot_communication_vs_performance,
)



def save_failure_record(
    suite: str,
    error: str,
    traceback_text: str,
    results_root: Optional[Union[str, Path]] = None,
    config_path: Optional[str] = None,
    status: str = "failed",
) -> Path:
    """Persist a failed or interrupted run without fabricating result rows."""
    root = Path(results_root or RESULTS_DIR) / "failed_runs"
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    path = root / f"{suite}_{status}_{stamp}.json"
    payload = {
        "suite": suite,
        "status": status,
        "timestamp": datetime.now().astimezone().isoformat(),
        "config_path": config_path,
        "error": str(error),
        "traceback": traceback_text,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# -----------------------------------------------------------------------------
# Seed management
# -----------------------------------------------------------------------------

def set_global_seed(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# -----------------------------------------------------------------------------
# Environment info
# -----------------------------------------------------------------------------

def save_environment_info(results_dir: str) -> None:
    """Save environment metadata for reproducibility."""
    try:
        import psutil
        ram_total_gib = round(psutil.virtual_memory().total / (1024 ** 3), 3)
    except Exception:
        ram_total_gib = None
    env = {
        "timestamp": datetime.now().isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "architecture": platform.architecture(),
        "ram_total_gib": ram_total_gib,
        "gpu_backend": "not used; PennyLane default.qubit/default.mixed CPU simulator",
        "quantum_backend": "PennyLane default.qubit/default.mixed",
    }

    # Package versions
    packages = ["pennylane", "scikit-learn", "numpy", "pandas", "lightgbm"]
    env["packages"] = {}
    for pkg in packages:
        try:
            import importlib.metadata
            env["packages"][pkg] = importlib.metadata.version(pkg)
        except Exception:
            env["packages"][pkg] = "N/A"

    path = os.path.join(results_dir, "environment_info.json")
    os.makedirs(results_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump(env, f, indent=2)

    log = get_logger()
    log.info(f"Environment info saved: {path}")


# -----------------------------------------------------------------------------
# Suite: Smoke Test
# -----------------------------------------------------------------------------

def run_smoke_suite(cfg: ExperimentConfig, log) -> bool:
    """
    Quick sanity check — verifies all core components work.

    Expected runtime: ~3-10 minutes depending on hardware.
    Uses very small data subsets.
    """
    log.experiment("\n" + "="*65)
    log.experiment("  SMOKE TEST SUITE")
    log.experiment("="*65)
    t0 = time.time()
    passed = []

    # 1. Kernel validation
    log.experiment("\n[Smoke 1] Quantum kernel validation...")
    try:
        validate_kernel_circuit(N_QUBITS, seed=42)
        passed.append("quantum_kernel_validation")
        log.experiment("  PASS: Kernel K(x,x)≈1.0, symmetric, bounded")
    except Exception as e:
        log.error(f"  FAIL: {e}")
        return False

    # 2. Data loading (small subset)
    log.experiment("\n[Smoke 2] Data pipeline (50 samples)...")
    try:
        cfg_smoke = ExperimentConfig(name="smoke")
        cfg_smoke.data.n_train_quantum = 50
        cfg_smoke.data.n_test_quantum = 20
        cfg_smoke.data.n_val_quantum = 20
        cfg_smoke.data.task = "binary"
        cfg_smoke.data.check_leakage = True

        dataset = build_quantum_dataset(
            cfg_smoke.data,
            seed=42,
            results_dir=os.path.join(str(RESULTS_DIR), "smoke"),
            preprocessor_save_path=os.path.join(str(RESULTS_DIR), "smoke",
                                                  "preprocessor_smoke.pkl"),
        )
        log.experiment(f"  PASS: Train={dataset['X_train_enc'].shape}, "
                       f"Test={dataset['X_test_enc'].shape}")
        passed.append("data_pipeline")
    except Exception as e:
        log.error(f"  FAIL: {e}")
        import traceback; traceback.print_exc()
        return False

    # 3. Quantum kernel matrix (tiny)
    log.experiment("\n[Smoke 3] Quantum kernel matrix (20×20)...")
    try:
        from src.quantum_kernel import compute_kernel_matrix
        X_small = dataset["X_train_enc"][:20]
        y_small = dataset["y_train"][:20]
        K, elapsed = compute_kernel_matrix(
            X_small, show_progress=True, desc="Smoke-K",
        )
        assert K.shape == (20, 20), f"Wrong shape: {K.shape}"
        assert abs(np.diag(K).mean() - 1.0) < 0.1, f"Diagonal not ≈ 1"
        log.experiment(f"  PASS: K.shape={K.shape}, diag_mean={np.diag(K).mean():.4f}, "
                       f"time={elapsed:.1f}s")
        passed.append("kernel_matrix_20x20")
    except Exception as e:
        log.error(f"  FAIL: {e}")
        import traceback; traceback.print_exc()
        return False

    # 4. Federated (mini: 2 clients, 2 rounds)
    log.experiment("\n[Smoke 4] Federated learning (2 clients, 2 rounds)...")
    try:
        client_data, _ = dirichlet_partition(
            dataset["X_train_enc"], dataset["y_train"],
            n_clients=2, alpha=1.0, seed=42,
            class_names=dataset["class_names"],
        )
        save_partition_distribution(
            client_data, dataset["class_names"],
            os.path.join(str(RESULTS_DIR), "smoke", "client_distribution_alpha_1.0.csv"),
            alpha=1.0, seed=42,
        )
        fed_dir = os.path.join(str(RESULTS_DIR), "smoke", "federated")
        results = run_federated_experiment(
            client_datasets=client_data,
            X_train_enc=dataset["X_train_enc"],
            y_train=dataset["y_train"],
            X_val_enc=dataset["X_val_enc"],
            y_val=dataset["y_val"],
            X_test_enc=dataset["X_test_enc"],
            y_test=dataset["y_test"],
            class_names=dataset["class_names"],
            n_rounds=2,
            C=5.0,
            kernel_subsample=20,
            max_sv=10,
            seed=42,
            results_dir=fed_dir,
        )

        # KEY ACCEPTANCE TEST: Did global state change between rounds?
        round_metrics = results["round_metrics"]
        if len(round_metrics) >= 2:
            hash_r1 = round_metrics[0].get("hash_after", "?")
            hash_r2 = round_metrics[1].get("hash_after", "?")
            state_changed = hash_r1 != hash_r2
            log.experiment(f"  Round 1 state hash: {hash_r1}")
            log.experiment(f"  Round 2 state hash: {hash_r2}")
            if state_changed:
                log.experiment("  PASS: Global state changed between rounds OK")
                passed.append("federation_state_change")
            else:
                raise AssertionError(
                    "Global model coefficients did not change between rounds"
                )
        else:
            log.warning("  Only 1 round — cannot verify state change")

        log.experiment(f"  PASS: Federation completed, "
                       f"global_F1={results.get('final_global_macro_f1', 0):.4f}")
    except Exception as e:
        log.error(f"  FAIL: {e}")
        import traceback; traceback.print_exc()

    total_time = time.time() - t0
    log.experiment(f"\n{'='*65}")
    log.experiment(f"  SMOKE TEST COMPLETE — {len(passed)}/4 passed in {total_time:.1f}s")
    log.experiment(f"  Passed: {passed}")
    log.experiment(f"{'='*65}\n")

    return len(passed) == 4


# -----------------------------------------------------------------------------
# Suite: Baseline
# -----------------------------------------------------------------------------

def run_baseline_suite(cfg: ExperimentConfig, log) -> None:
    """E1: Classical + centralized QKSVM baselines."""
    log.experiment("\n" + "="*65)
    log.experiment("  BASELINE SUITE")
    log.experiment("="*65)

    results_dir = os.path.join(str(RESULTS_DIR), "baselines")
    seed_frames = []
    for seed in list(dict.fromkeys(cfg.seeds or [cfg.data.random_seed])):
        seed_cfg = copy.deepcopy(cfg)
        seed_cfg.data.random_seed = int(seed)
        seed_cfg.seeds = [int(seed)]
        seed_dir = os.path.join("baselines", f"seed_{seed}")
        dataset = _load_suite_dataset(seed_cfg, seed_dir)
        seed_frame = run_e1_centralized_baseline(
            seed_cfg, dataset, seeds=[int(seed)],
            results_dir=os.path.join(str(RESULTS_DIR), seed_dir),
        )
        seed_frame["seed"] = int(seed)
        seed_frame.to_csv(
            os.path.join(str(RESULTS_DIR), seed_dir, "raw_results.csv"), index=False
        )
        seed_frames.append(seed_frame)

    _write_seed_summary({"baselines": seed_frames}, str(RESULTS_DIR))
    df = pd.concat(seed_frames, ignore_index=True, sort=False) if seed_frames else pd.DataFrame()
    df.to_csv(os.path.join(results_dir, "table_model_comparison.csv"), index=False)
    if not df.empty:
        df.to_csv(os.path.join(results_dir, "raw_results.csv"), index=False)

    figures_dir = os.path.join(str(RESULTS_DIR), "figures")
    if not df.empty:
        plot_model_comparison(df, figures_dir=figures_dir)

    project_root = Path(__file__).resolve().parent
    output_paths = [
        Path(results_dir) / "table_model_comparison.csv",
        Path(RESULTS_DIR) / "figures" / "fig06_model_comparison.png",
    ]
    best_row = (
        df.loc[df["Macro_F1"].idxmax()]
        if not df.empty and "Macro_F1" in df.columns else None
    )
    key_results = {}
    remaining_issues = []
    if best_row is not None:
        key_results = {
            "best_model": str(best_row.get("Model", "unknown")),
            "best_macro_f1": float(best_row["Macro_F1"]),
            "best_model_attack_recall": float(best_row.get("Attack_Recall", np.nan)),
            "seed_count": int(df["seed"].nunique()) if "seed" in df else len(seed_frames),
        }
        if "Attack_Recall" in df and (pd.to_numeric(df["Attack_Recall"], errors="coerce").fillna(0) == 0).all():
            remaining_issues.append(
                "All models have zero attack recall on this diagnostic split; accuracy is not evidence of useful IDS performance."
            )
    save_phase_summary(
        phase_num=1, phase_name="Classical/QKSVM Baselines",
        files_created=[
            os.path.relpath(item, project_root).replace(os.sep, "/")
            for item in output_paths
        ],
        files_modified=[],
        tests_passed=["classical_models_trained"],
        experiments_run=["E1_classical_baselines", "E1_centralized_qksvm"],
        key_results=key_results,
        remaining_issues=remaining_issues,
        next_phase="E2: Federated Experiment",
        results_dir=results_dir,
    )


# -----------------------------------------------------------------------------
# Suite: Federated
# -----------------------------------------------------------------------------

def run_federated_suite(
    cfg: ExperimentConfig, log, resume_from: Optional[str] = None
) -> None:
    """Run the configured IID federated experiment for every configured seed."""
    _validate_full_client_participation(cfg)
    log.experiment("\n" + "=" * 65)
    log.experiment("  FEDERATED SUITE")
    log.experiment("=" * 65)

    seeds = list(dict.fromkeys(cfg.seeds or [cfg.data.random_seed]))
    if resume_from and len(seeds) != 1:
        raise ValueError("--resume requires a single seed; pass --seed explicitly")

    seed_frames = []
    for seed in seeds:
        seed_cfg = copy.deepcopy(cfg)
        seed_cfg.data.random_seed = int(seed)
        seed_cfg.seeds = [int(seed)]
        set_global_seed(int(seed))
        seed_root = os.path.join("federated", f"seed_{seed}")
        results_dir = os.path.join(str(RESULTS_DIR), seed_root)
        figures_dir = os.path.join(str(RESULTS_DIR), "figures", "federated", f"seed_{seed}")
        os.makedirs(figures_dir, exist_ok=True)

        dataset = _load_suite_dataset(seed_cfg, seed_root)
        client_data, _ = _make_iid_clients(seed_cfg, dataset, seed_root)
        fed_results = run_federated_experiment(
            client_datasets=client_data,
            X_train_enc=dataset["X_train_enc"],
            y_train=dataset["y_train"],
            X_val_enc=dataset["X_val_enc"],
            y_val=dataset["y_val"],
            X_test_enc=dataset["X_test_enc"],
            y_test=dataset["y_test"],
            class_names=dataset["class_names"],
            n_rounds=seed_cfg.federated.n_rounds,
            C=seed_cfg.svm.C,
            aggregation=seed_cfg.federated.aggregation,
            class_weight_exp=seed_cfg.federated.class_weight_exponent,
            noise_weight_exp=seed_cfg.federated.noise_weight_exponent,
            privacy_mode=seed_cfg.privacy.mode,
            dp_epsilon=seed_cfg.privacy.dp_epsilon,
            dp_delta=seed_cfg.privacy.dp_delta,
            dp_clip_norm=seed_cfg.privacy.dp_clip_norm,
            kernel_subsample=seed_cfg.federated.kernel_subsample,
            max_sv=seed_cfg.federated.n_nystrom_landmarks,
            landmark_source=seed_cfg.federated.landmark_source,
            seed=int(seed),
            results_dir=results_dir,
            resume_from=resume_from,
        )

        row = dict(fed_results.get("test_metrics", {}))
        row.update({
            "seed": int(seed),
            "task": seed_cfg.data.task,
            "n_train": int(len(dataset["y_train"])),
            "n_val": int(len(dataset["y_val"])),
            "n_test": int(len(dataset["y_test"])),
            "min_samples_per_raw_label": int(seed_cfg.data.min_samples_per_raw_label),
            "n_clients": int(seed_cfg.federated.n_clients),
            "n_rounds": int(seed_cfg.federated.n_rounds),
            "aggregation": seed_cfg.federated.aggregation,
        })
        seed_frame = pd.DataFrame([row])
        seed_frame.to_csv(os.path.join(results_dir, "raw_results.csv"), index=False)
        seed_frames.append(seed_frame)

        round_metrics = fed_results.get("round_metrics", [])
        if round_metrics:
            plot_federated_convergence(round_metrics, figures_dir=figures_dir)
            plot_communication_vs_performance(round_metrics, figures_dir=figures_dir)
        plot_client_distribution(
            client_data, dataset["class_names"], alpha=100.0, figures_dir=figures_dir
        )

    if seed_frames:
        _write_seed_summary({"federated": seed_frames}, str(RESULTS_DIR))


# -----------------------------------------------------------------------------
# Suite: Non-IID
# -----------------------------------------------------------------------------

def run_non_iid_suite(cfg: ExperimentConfig, log) -> None:
    """E3: Non-IID heterogeneity experiment."""
    alpha_values = [100.0, 10.0, 1.0, 0.5, 0.3, 0.1]
    figures_dir = os.path.join(str(RESULTS_DIR), "figures")
    seed_frames = []
    for seed in list(dict.fromkeys(cfg.seeds or [cfg.data.random_seed])):
        seed_cfg = copy.deepcopy(cfg)
        seed_cfg.data.random_seed = int(seed)
        seed_cfg.seeds = [int(seed)]
        seed_root = os.path.join("non_iid", f"seed_{seed}")
        results_dir = os.path.join(str(RESULTS_DIR), seed_root)
        dataset = _load_suite_dataset(seed_cfg, seed_root)
        result = run_e3_non_iid(
            seed_cfg, dataset, alpha_values=alpha_values, results_dir=results_dir
        )
        result["seed"] = int(seed)
        result.to_csv(os.path.join(results_dir, "raw_results.csv"), index=False)
        seed_frames.append(result)
        for alpha in alpha_values:
            if alpha == 100.0:
                clients, _ = iid_partition(
                    dataset["X_train_enc"], dataset["y_train"],
                    n_clients=seed_cfg.federated.n_clients, seed=int(seed),
                    class_names=dataset["class_names"],
                )
                label = "IID"
            else:
                clients, _ = dirichlet_partition(
                    dataset["X_train_enc"], dataset["y_train"],
                    n_clients=seed_cfg.federated.n_clients, alpha=alpha,
                    seed=int(seed), class_names=dataset["class_names"],
                )
                label = f"alpha_{alpha}"
            plot_client_distribution(
                clients, dataset["class_names"], alpha=alpha,
                figures_dir=figures_dir,
                name=f"fig03_seed{seed}_client_distribution_{label}",
            )

    _write_seed_summary({"non_iid": seed_frames}, str(RESULTS_DIR))
    if seed_frames:
        merged = pd.concat(seed_frames, ignore_index=True, sort=False)
        merged.to_csv(
            os.path.join(str(RESULTS_DIR), "non_iid", "table_non_iid_results.csv"),
            index=False,
        )
    plot_dirichlet_visualization(
        alpha_values=[0.1, 0.3, 0.5, 1.0, 10.0, 100.0],
        n_clients=cfg.federated.n_clients,
        n_classes=len(dataset["class_names"]) if seed_frames else 2,
        figures_dir=figures_dir,
    )


def _load_suite_dataset(cfg: ExperimentConfig, suite_name: str):
    """Build a suite-local dataset and persist its fitted preprocessor."""
    results_dir = os.path.join(str(RESULTS_DIR), suite_name)
    return build_quantum_dataset(
        cfg.data,
        seed=cfg.data.random_seed,
        results_dir=results_dir,
        preprocessor_save_path=os.path.join(
            results_dir, f"preprocessor_{suite_name}.pkl"
        ),
    )


def _make_iid_clients(cfg: ExperimentConfig, dataset, suite_name: str):
    client_data, partition_info = iid_partition(
        dataset["X_train_enc"], dataset["y_train"],
        n_clients=cfg.federated.n_clients,
        seed=cfg.data.random_seed,
        class_names=dataset["class_names"],
    )
    save_partition_distribution(
        client_data, dataset["class_names"],
        os.path.join(str(RESULTS_DIR), suite_name, "client_distribution_IID.csv"),
        alpha=None, seed=cfg.data.random_seed,
    )
    return client_data, partition_info


def _fingerprint_files(paths: List[Union[str, Path]]) -> str:
    """Compatibility wrapper around the shared provenance helper."""
    return fingerprint_files(paths)


def _implementation_fingerprint() -> str:
    """Fingerprint the experiment runner and project implementation modules."""
    return implementation_fingerprint(Path(__file__).resolve().parent)


def _dataset_fingerprint(cfg: ExperimentConfig) -> str:
    """Fingerprint all raw split files used by the configured experiment."""
    return _fingerprint_files([
        cfg.data.train_csv, cfg.data.val_csv, cfg.data.test_csv,
    ])


def _full_suite_cache_signature(cfg: ExperimentConfig, seed: int, suite: str) -> str:
    """Fingerprint configuration, input data, and implementation for safe resume."""
    from dataclasses import asdict

    payload = {
        "cache_version": 4,
        "seed": int(seed),
        "suite": str(suite),
        "config": asdict(cfg),
        "implementation_sha256": _implementation_fingerprint(),
        "dataset_sha256": _dataset_fingerprint(cfg),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _can_reuse_full_suite_result(
    *,
    resume_completed: bool,
    suite: str,
    rerun_suites: set,
    marker_matches: bool,
    cached_path: str,
) -> bool:
    """Reuse only signature-matched outputs that were not explicitly rerun."""
    return bool(
        resume_completed
        and suite not in rerun_suites
        and marker_matches
        and os.path.isfile(cached_path)
    )


def _validate_full_client_participation(cfg: ExperimentConfig) -> None:
    """Reject configured subsampling until the runner implements it safely."""
    if (not np.isclose(float(cfg.federated.client_fraction), 1.0)
            or bool(cfg.federated.random_client_selection)):
        raise ValueError(
            "Federated suites currently select all clients every round. "
            "Set client_fraction=1.0 and random_client_selection=false; "
            "client-sampling amplification is not implemented."
        )


def _set_output_dirs(results_dir: Optional[str]) -> None:
    """Route run outputs and logs to an optional isolated directory."""
    global RESULTS_DIR, LOGS_DIR
    if not results_dir:
        return
    RESULTS_DIR = Path(results_dir).expanduser().resolve()
    LOGS_DIR = RESULTS_DIR / "logs"


def _write_seed_summary(frames: Dict[str, List[pd.DataFrame]], output_root: str):
    """Persist per-suite raw seed rows and t-based 95% confidence intervals."""
    from scipy.stats import t as student_t

    group_columns = {
        "federated": ["model_name", "task", "n_clients", "n_rounds", "aggregation"],
        "baselines": ["Model"],
        "local_vs_fed": ["model"],
        "non_iid": ["alpha", "partition_type", "n_clients", "n_rounds"],
        "aggregation": ["strategy", "aggregation", "class_weight_exp", "noise_weight_exp"],
        "privacy": ["epsilon", "privacy_mode"],
        "nisq": ["scenario"],
        "heterogeneous": ["scenario", "n_clients"],
        "scalability": ["n_samples"],
        "ablations": ["ablation", "task", "partition", "dirichlet_alpha",
                      "aggregation", "privacy_mode", "quantum_noise", "kernel_mode"],
    }
    os.makedirs(output_root, exist_ok=True)
    for suite, suite_frames in frames.items():
        if not suite_frames:
            continue
        os.makedirs(os.path.join(output_root, suite), exist_ok=True)
        raw = pd.concat(suite_frames, ignore_index=True, sort=False)
        raw.to_csv(os.path.join(output_root, suite, "raw_results.csv"), index=False)
        keys = [c for c in group_columns.get(suite, []) if c in raw.columns]
        numeric = [c for c in raw.select_dtypes(include=[np.number]).columns
                   if c not in keys and c != "seed"]
        summary_rows = []
        groups = raw.groupby(keys, dropna=False, sort=False) if keys else [((), raw)]
        for identity, group in groups:
            if not isinstance(identity, tuple):
                identity = (identity,)
            base = dict(zip(keys, identity))
            for metric in numeric:
                values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy()
                if not len(values):
                    continue
                n = len(values)
                mean = float(values.mean())
                std = float(values.std(ddof=1)) if n > 1 else 0.0
                critical = float(student_t.ppf(0.975, n - 1)) if n > 1 else 0.0
                half_width = critical * std / np.sqrt(n) if n > 1 else 0.0
                ci_low, ci_high = mean - half_width, mean + half_width
                metric_name = str(metric).lower()
                bounded_rate = (
                    metric_name in {"accuracy", "auc_roc", "auc_pr", "fairness_gap"}
                    or metric_name.startswith((
                        "per_class_accuracy_", "per_class_f1_",
                        "per_class_precision_", "per_class_recall_",
                    ))
                    or metric_name.endswith((
                        "_accuracy", "_f1", "_precision", "_recall", "_fpr", "_fnr"
                    ))
                )
                if bounded_rate:
                    ci_low = max(0.0, ci_low)
                    ci_high = min(1.0, ci_high)
                summary_rows.append({
                    **base, "metric": metric, "seed_count": n,
                    "mean": mean, "std": std,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                })
        pd.DataFrame(summary_rows).to_csv(
            os.path.join(output_root, suite, "summary_results.csv"), index=False
        )


def run_full_suite(
    cfg: ExperimentConfig,
    log,
    resume_completed: bool = False,
    rerun_suites: Optional[set] = None,
) -> None:
    """Run E1–E9 on independent configured seeds and summarize their raw rows."""
    from dataclasses import asdict

    _validate_full_client_participation(cfg)
    started = time.time()
    rerun_suites = set(rerun_suites or ())
    output_root = os.path.join(str(RESULTS_DIR), "full")
    figures_dir = os.path.join(str(RESULTS_DIR), "figures")
    os.makedirs(output_root, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    seed_list = list(dict.fromkeys(cfg.seeds or [cfg.data.random_seed]))
    log.experiment("\nWARNING: Full suite may take several hours per configured seed.")
    if resume_completed:
        log.experiment(
            "Resume enabled; completed per-seed CSVs are reused unless their suite "
            f"is selected for rerun: {sorted(rerun_suites)}"
        )
    log.experiment(f"Running E1–E9 for seeds: {seed_list}")

    frames: Dict[str, List[pd.DataFrame]] = {
        name: [] for name in ["baselines", "local_vs_fed", "non_iid", "aggregation",
                              "privacy", "nisq", "heterogeneous", "scalability", "ablations"]
    }
    output_files = []
    last_dataset, last_clients = None, None
    for seed in seed_list:
        seed_cfg = copy.deepcopy(cfg)
        seed_cfg.data.random_seed = int(seed)
        seed_cfg.seeds = [int(seed)]
        seed_tag = f"seed_{seed}"
        seed_root = os.path.join("full", seed_tag)
        log.experiment(f"\n{'=' * 65}\n FULL SUITE SEED {seed}\n{'=' * 65}")
        suite_paths = {name: os.path.join(str(RESULTS_DIR), seed_root, name)
                       for name in frames}
        if resume_completed:
            all_cached = True
            for suite in frames:
                cached_path = os.path.join(suite_paths[suite], "raw_results.csv")
                marker_path = os.path.join(suite_paths[suite], "full_suite_cache.json")
                marker_matches = False
                if os.path.isfile(marker_path):
                    try:
                        with open(marker_path, "r", encoding="utf-8") as marker_file:
                            marker_matches = (
                                json.load(marker_file).get("signature")
                                == _full_suite_cache_signature(seed_cfg, seed, suite)
                            )
                    except (OSError, json.JSONDecodeError):
                        marker_matches = False
                if not _can_reuse_full_suite_result(
                    resume_completed=True,
                    suite=suite,
                    rerun_suites=rerun_suites,
                    marker_matches=marker_matches,
                    cached_path=cached_path,
                ):
                    all_cached = False
                    break
            if all_cached:
                for suite in frames:
                    cached_path = os.path.join(suite_paths[suite], "raw_results.csv")
                    cached = pd.read_csv(cached_path)
                    if not cached.empty:
                        if "seed" not in cached.columns:
                            cached["seed"] = int(seed)
                        frames[suite].append(cached)
                        output_files.append(cached_path)
                log.experiment(
                    f"All suites for seed={seed} are complete and signature-matched; "
                    "skipping dataset reconstruction."
                )
                continue
        dataset = _load_suite_dataset(seed_cfg, seed_root)
        client_data, _ = _make_iid_clients(seed_cfg, dataset, seed_root)
        required_kernel_budget = len(dataset.get("class_names", []))
        if seed_cfg.federated.kernel_subsample < required_kernel_budget:
            raise ValueError(
                "Configured kernel_subsample="
                f"{seed_cfg.federated.kernel_subsample} cannot cover all "
                f"{required_kernel_budget} dataset classes in a client update; "
                "set it to at least the number of classes before starting E1-E9."
            )
        last_dataset, last_clients = dataset, client_data
        plot_class_distribution(
            dataset["y_train"], dataset["class_names"],
            title=f"Training class distribution ({seed_cfg.data.task}, seed={seed})",
            figures_dir=figures_dir, name=f"fig01_seed{seed}_class_distribution",
        )
        plot_client_distribution(
            client_data, dataset["class_names"], alpha=100.0,
            figures_dir=figures_dir, name=f"fig02_seed{seed}_client_distribution_IID",
        )
        for alpha in [100.0, 10.0, 1.0, 0.5, 0.3, 0.1]:
            if alpha == 100.0:
                plot_clients = client_data
                alpha_label = "IID"
            else:
                plot_clients, _ = dirichlet_partition(
                    dataset["X_train_enc"], dataset["y_train"],
                    n_clients=seed_cfg.federated.n_clients, alpha=alpha,
                    seed=seed, class_names=dataset["class_names"],
                )
                alpha_label = f"alpha_{alpha}"
            plot_client_distribution(
                plot_clients, dataset["class_names"], alpha=alpha,
                figures_dir=figures_dir,
                name=f"fig03_seed{seed}_client_distribution_{alpha_label}",
            )
        tasks = [
            ("baselines", "E1 centralized baselines", lambda: run_e1_centralized_baseline(
                seed_cfg, dataset, seeds=[seed], results_dir=suite_paths["baselines"])),
            ("local_vs_fed", "E2 local, classical federated and quantum federated",
             lambda: run_e2_local_vs_federated(
                 seed_cfg, dataset, client_data, results_dir=suite_paths["local_vs_fed"])),
            ("non_iid", "E3 non-IID", lambda: run_e3_non_iid(
                seed_cfg, dataset, alpha_values=[100.0, 10.0, 1.0, 0.5, 0.3, 0.1],
                results_dir=suite_paths["non_iid"])),
            ("aggregation", "E4 aggregation", lambda: run_e4_aggregation(
                seed_cfg, dataset, client_data, results_dir=suite_paths["aggregation"])),
            ("privacy", "E5 privacy", lambda: run_e5_privacy(
                seed_cfg, dataset, client_data, results_dir=suite_paths["privacy"])),
            ("nisq", "E6 NISQ noise", lambda: run_e6_nisq_noise(
                seed_cfg, dataset, results_dir=suite_paths["nisq"])),
            ("heterogeneous", "E7 client heterogeneity", lambda: run_e7_heterogeneous_clients(
                seed_cfg, dataset, client_data, results_dir=suite_paths["heterogeneous"])),
            ("scalability", "E8 scalability", lambda: run_e8_scalability(
                seed_cfg, dataset, sample_sizes=[50, 100, 200, 300, 500],
                results_dir=suite_paths["scalability"])),
            ("ablations", "E9 ablation", lambda: run_e9_ablation(
                seed_cfg, dataset, client_data, results_dir=suite_paths["ablations"])),
        ]
        for suite, name, runner in tasks:
            log.experiment(f"\n--- {name} | seed={seed} ---")
            cached_path = os.path.join(suite_paths[suite], "raw_results.csv")
            cache_marker_path = os.path.join(
                suite_paths[suite], "full_suite_cache.json"
            )
            expected_signature = _full_suite_cache_signature(seed_cfg, seed, suite)
            marker_matches = False
            if resume_completed and os.path.isfile(cache_marker_path):
                try:
                    with open(cache_marker_path, "r", encoding="utf-8") as marker_file:
                        marker_matches = (
                            json.load(marker_file).get("signature") == expected_signature
                        )
                except (OSError, json.JSONDecodeError):
                    marker_matches = False
            if _can_reuse_full_suite_result(
                resume_completed=resume_completed,
                suite=suite,
                rerun_suites=rerun_suites,
                marker_matches=marker_matches,
                cached_path=cached_path,
            ):
                cached = pd.read_csv(cached_path)
                if not cached.empty:
                    if "seed" not in cached.columns:
                        cached["seed"] = int(seed)
                    frames[suite].append(cached)
                    output_files.append(cached_path)
                    log.experiment(
                        f"Reused completed {suite} result for seed={seed}: {cached_path}"
                    )
                    continue
            result = runner()
            if isinstance(result, pd.DataFrame) and not result.empty:
                result = result.copy()
                result["seed"] = int(seed)
                result.to_csv(os.path.join(suite_paths[suite], "raw_results.csv"), index=False)
                marker_tmp = cache_marker_path + ".tmp"
                with open(marker_tmp, "w", encoding="utf-8") as marker_file:
                    json.dump({
                        "cache_version": 4,
                        "suite": suite,
                        "seed": int(seed),
                        "signature": expected_signature,
                        "completed_at": datetime.now().isoformat(timespec="seconds"),
                    }, marker_file, indent=2)
                os.replace(marker_tmp, cache_marker_path)
                frames[suite].append(result)
                output_files.append(os.path.join(suite_paths[suite], "raw_results.csv"))

    aggregate_paths = {
        suite: os.path.join(str(RESULTS_DIR), suite) for suite in frames
    }
    _write_seed_summary(frames, str(RESULTS_DIR))
    for suite, frame_list in frames.items():
        if not frame_list:
            continue
        merged = pd.concat(frame_list, ignore_index=True, sort=False)
        path_map = {
            "baselines": "table_model_comparison.csv",
            "local_vs_fed": "table_local_vs_fed.csv",
            "non_iid": "table_non_iid_results.csv",
            "aggregation": "table_aggregation_results.csv",
            "privacy": "privacy_tradeoff.csv",
            "nisq": "table_noise_results.csv",
            "heterogeneous": "table_heterogeneous_results.csv",
            "scalability": "scalability_results.csv",
            "ablations": "ablation_results.csv",
        }
        os.makedirs(aggregate_paths[suite], exist_ok=True)
        merged.to_csv(os.path.join(aggregate_paths[suite], path_map[suite]), index=False)
        output_files.extend([
            os.path.join(aggregate_paths[suite], "raw_results.csv"),
            os.path.join(aggregate_paths[suite], "summary_results.csv"),
            os.path.join(aggregate_paths[suite], path_map[suite]),
        ])

    communication_rows = []
    for suite in ["local_vs_fed", "non_iid", "aggregation", "privacy", "ablations"]:
        for frame in frames[suite]:
            if "total_comm_bytes" not in frame.columns:
                continue
            piece = frame.copy()
            piece["experiment_group"] = suite
            communication_rows.append(piece)
    if communication_rows:
        communication = pd.concat(communication_rows, ignore_index=True, sort=False)
        communication.to_csv(
            os.path.join(str(RESULTS_DIR), "communication_results.csv"), index=False
        )
        output_files.append(os.path.join(str(RESULTS_DIR), "communication_results.csv"))

    comparison_rows = []
    for frame in frames["baselines"]:
        for _, row in frame.iterrows():
            comparison_rows.append({
                "model": row.get("Model"), "family": "centralized",
                "macro_f1": row.get("Macro_F1"),
                "balanced_accuracy": row.get("Balanced_Accuracy"),
                "fpr": row.get("FPR"), "total_comm_bytes": 0,
                "seed": row.get("seed"), "status": row.get("Status", "ok"),
            })
    for frame in frames["local_vs_fed"]:
        for _, row in frame.iterrows():
            comparison_rows.append({
                "model": row.get("model"), "family": "local_or_federated",
                "macro_f1": row.get("macro_f1"),
                "balanced_accuracy": row.get("balanced_accuracy"),
                "fpr": np.nan, "total_comm_bytes": row.get("total_comm_bytes"),
                "seed": row.get("seed"), "status": "ok",
            })
    for frame in frames["aggregation"]:
        for _, row in frame.iterrows():
            comparison_rows.append({
                "model": row.get("strategy"), "family": "federated_aggregation",
                "macro_f1": row.get("global_macro_f1"),
                "balanced_accuracy": np.nan, "fpr": np.nan,
                "total_comm_bytes": row.get("total_comm_bytes"),
                "seed": row.get("seed"), "status": "ok",
            })
    if comparison_rows:
        comparison = pd.DataFrame(comparison_rows)
        comparison_dir = os.path.join(str(RESULTS_DIR), "baselines")
        comparison.to_csv(
            os.path.join(comparison_dir, "table_complete_model_comparison.csv"),
            index=False,
        )
        summary_rows = []
        for model, group in comparison.groupby("model", dropna=False):
            for metric in ["macro_f1", "balanced_accuracy", "fpr", "total_comm_bytes"]:
                values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy()
                if not len(values):
                    continue
                n = len(values)
                mean = float(values.mean())
                std = float(values.std(ddof=1)) if n > 1 else 0.0
                from scipy.stats import t as student_t
                critical = float(student_t.ppf(0.975, n - 1)) if n > 1 else 0.0
                half = critical * std / np.sqrt(n) if n > 1 else 0.0
                summary_rows.append({
                    "model": model, "metric": metric, "seed_count": n,
                    "mean": mean, "std": std,
                    "ci_low": mean - half, "ci_high": mean + half,
                })
        pd.DataFrame(summary_rows).to_csv(
            os.path.join(comparison_dir, "table_complete_model_summary.csv"), index=False
        )
        output_files.extend([
            os.path.join(comparison_dir, "table_complete_model_comparison.csv"),
            os.path.join(comparison_dir, "table_complete_model_summary.csv"),
        ])

    if last_dataset is not None:
        plot_class_distribution(
            last_dataset["y_train"], last_dataset["class_names"],
            title=f"Training class distribution ({cfg.data.task})",
            figures_dir=figures_dir, name="fig01_class_distribution",
        )
        if last_clients is not None:
            plot_client_distribution(
                last_clients, last_dataset["class_names"], alpha=100.0,
                figures_dir=figures_dir, name="fig02_client_distribution_IID",
            )
        plot_dirichlet_visualization(
            alpha_values=[0.1, 0.3, 0.5, 1.0, 10.0, 100.0],
            n_clients=cfg.federated.n_clients,
            n_classes=len(last_dataset["class_names"]),
            figures_dir=figures_dir,
        )
    for suite, frame_list in frames.items():
        merged = pd.concat(frame_list, ignore_index=True, sort=False) if frame_list else pd.DataFrame()
        if merged.empty:
            continue
        if suite == "baselines":
            plot_model_comparison(merged, figures_dir=figures_dir)
        elif suite == "privacy":
            plot_privacy_tradeoff(merged, figures_dir=figures_dir)
        elif suite == "nisq":
            plot_noise_analysis(merged, figures_dir=figures_dir)
        elif suite == "scalability":
            plot_scalability(merged, figures_dir=figures_dir)
        elif suite == "ablations":
            plot_ablation_comparison(merged, figures_dir=figures_dir)

    output_files.extend(str(path) for path in Path(figures_dir).glob("*.png"))

    from src.results_postprocess import finalize_full_results
    corrected = finalize_full_results(RESULTS_DIR)
    log.info(f"  Finalized multiclass FPR and scalability execution counts: {corrected}")

    save_experiment_manifest(
        experiment_id="full", config=asdict(cfg), output_files=output_files,
        start_time=started, results_dir=output_root,
    )
    log.experiment(f"Full suite finished; raw seed rows and CI tables: {output_root}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="QFL-IDS Master Experiment Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--suite", default="smoke",
        choices=["smoke", "baseline", "federated", "non_iid",
                 "local_vs_fed", "aggregation", "heterogeneous",
                 "privacy", "nisq", "ablation", "scalability", "full"],
        help="Experiment suite to run",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--results-dir", type=str, default=None,
                        help="Write outputs to this directory instead of results/")
    parser.add_argument("--n_clients", type=int, default=None)
    parser.add_argument("--n_rounds", type=int, default=None)
    parser.add_argument("--n_train", type=int, default=None)
    parser.add_argument("--task", default=None,
                        choices=["binary", "multiclass"])
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config file")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume the federated suite from a compatible checkpoint")
    parser.add_argument(
        "--resume-full", action="store_true",
        help="Reuse completed per-seed suite CSVs when running --suite full",
    )
    parser.add_argument(
        "--rerun-suites", type=str, default="",
        help=("Comma-separated full-suite names to rerun even if cached output exists; "
              "for example: local_vs_fed,non_iid,privacy,ablations"),
    )
    args = parser.parse_args()
    _set_output_dirs(args.results_dir)

    # Setup
    os.makedirs(str(RESULTS_DIR), exist_ok=True)
    os.makedirs(str(LOGS_DIR), exist_ok=True)
    os.makedirs(str(RESULTS_DIR / "figures"), exist_ok=True)

    log = get_logger(
        name="qfl_ids",
        log_dir=str(LOGS_DIR),
        level="INFO",
        experiment_tag=args.suite,
    )

    log.experiment(f"\n{'='*65}")
    log.experiment(f"  QFL-IDS: Privacy-Preserving IIoT IDS")
    log.experiment(f"  Suite: {args.suite.upper()}")
    log.experiment(f"  Start: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.experiment(f"{'='*65}\n")

    # Load or build config
    if args.config and os.path.exists(args.config):
        from src.config import load_config
        cfg = load_config(args.config)
    else:
        cfg = get_default_config(name=args.suite)

    cfg.results_dir = str(RESULTS_DIR)

    # Override from command line
    if args.seed is not None:
        cfg.data.random_seed = args.seed
        cfg.seeds = [args.seed]
    if args.n_train is not None:
        cfg.data.n_train_quantum = args.n_train
    if args.task is not None:
        cfg.data.task = args.task
    if args.n_clients is not None:
        cfg.federated.n_clients = args.n_clients
    if args.n_rounds is not None:
        cfg.federated.n_rounds = args.n_rounds

    set_global_seed(cfg.data.random_seed)
    save_environment_info(str(RESULTS_DIR))

    t_start = time.time()
    success = True

    try:
        federated_suites = {
            "full", "federated", "non_iid", "local_vs_fed", "aggregation",
            "heterogeneous", "privacy", "ablation",
        }
        if args.suite in federated_suites:
            _validate_full_client_participation(cfg)

        if args.suite == "smoke":
            success = run_smoke_suite(cfg, log)

        elif args.suite == "baseline":
            run_baseline_suite(cfg, log)

        elif args.suite == "federated":
            run_federated_suite(cfg, log, resume_from=args.resume)

        elif args.suite == "non_iid":
            run_non_iid_suite(cfg, log)

        elif args.suite == "local_vs_fed":
            seed_frames = []
            seed_list = list(dict.fromkeys(cfg.seeds or [cfg.data.random_seed]))
            for seed in seed_list:
                seed_cfg = copy.deepcopy(cfg)
                seed_cfg.data.random_seed = int(seed)
                seed_cfg.seeds = [int(seed)]
                set_global_seed(int(seed))
                seed_root = os.path.join("local_vs_fed", f"seed_{seed}")
                dataset = _load_suite_dataset(seed_cfg, seed_root)
                client_data, _ = _make_iid_clients(seed_cfg, dataset, seed_root)
                seed_dir = os.path.join(str(RESULTS_DIR), seed_root)
                df = run_e2_local_vs_federated(
                    seed_cfg, dataset, client_data, results_dir=seed_dir
                )
                if isinstance(df, pd.DataFrame) and not df.empty:
                    df = df.copy()
                    df["seed"] = int(seed)
                    df.to_csv(os.path.join(seed_dir, "raw_results.csv"), index=False)
                    seed_frames.append(df)
            if seed_frames:
                merged = pd.concat(seed_frames, ignore_index=True, sort=False)
                suite_root = os.path.join(str(RESULTS_DIR), "local_vs_fed")
                merged.to_csv(os.path.join(suite_root, "table_local_vs_fed.csv"), index=False)
                _write_seed_summary({"local_vs_fed": seed_frames}, str(RESULTS_DIR))

        elif args.suite == "aggregation":
            seed_frames = []
            for seed in list(dict.fromkeys(cfg.seeds or [cfg.data.random_seed])):
                seed_cfg = copy.deepcopy(cfg)
                seed_cfg.data.random_seed = int(seed)
                seed_cfg.seeds = [int(seed)]
                set_global_seed(int(seed))
                seed_root = os.path.join("aggregation", f"seed_{seed}")
                dataset = _load_suite_dataset(seed_cfg, seed_root)
                client_data, _ = _make_iid_clients(seed_cfg, dataset, seed_root)
                seed_dir = os.path.join(str(RESULTS_DIR), seed_root)
                frame = run_e4_aggregation(
                    seed_cfg, dataset, client_data, results_dir=seed_dir
                )
                frame["seed"] = int(seed)
                frame.to_csv(os.path.join(seed_dir, "raw_results.csv"), index=False)
                seed_frames.append(frame)
            if seed_frames:
                merged = pd.concat(seed_frames, ignore_index=True, sort=False)
                suite_root = os.path.join(str(RESULTS_DIR), "aggregation")
                merged.to_csv(
                    os.path.join(suite_root, "table_aggregation_results.csv"), index=False
                )
                _write_seed_summary({"aggregation": seed_frames}, str(RESULTS_DIR))

        elif args.suite == "heterogeneous":
            dataset = _load_suite_dataset(cfg, args.suite)
            client_data, _ = _make_iid_clients(cfg, dataset, args.suite)
            run_e7_heterogeneous_clients(
                cfg, dataset, client_data,
                results_dir=os.path.join(str(RESULTS_DIR), args.suite),
            )

        elif args.suite == "nisq":
            dataset = build_quantum_dataset(
                cfg.data, seed=cfg.data.random_seed,
                results_dir=os.path.join(str(RESULTS_DIR), "nisq"),
                preprocessor_save_path=os.path.join(str(RESULTS_DIR), "preprocessor.pkl"),
            )
            df = run_e6_nisq_noise(cfg, dataset,
                                    results_dir=os.path.join(str(RESULTS_DIR), "nisq"))
            if not df.empty:
                plot_noise_analysis(df, figures_dir=os.path.join(str(RESULTS_DIR), "figures"))

        elif args.suite == "privacy":
            seed_frames = []
            seed_list = list(dict.fromkeys(cfg.seeds or [cfg.data.random_seed]))
            for seed in seed_list:
                seed_cfg = copy.deepcopy(cfg)
                seed_cfg.data.random_seed = int(seed)
                seed_cfg.seeds = [int(seed)]
                set_global_seed(int(seed))
                seed_root = os.path.join("privacy", f"seed_{seed}")
                dataset = _load_suite_dataset(seed_cfg, seed_root)
                client_data, _ = _make_iid_clients(seed_cfg, dataset, seed_root)
                seed_dir = os.path.join(str(RESULTS_DIR), seed_root)
                df = run_e5_privacy(
                    seed_cfg, dataset, client_data, results_dir=seed_dir
                )
                if isinstance(df, pd.DataFrame) and not df.empty:
                    df = df.copy()
                    df["seed"] = int(seed)
                    df.to_csv(os.path.join(seed_dir, "raw_results.csv"), index=False)
                    seed_frames.append(df)
            if seed_frames:
                merged = pd.concat(seed_frames, ignore_index=True, sort=False)
                suite_root = os.path.join(str(RESULTS_DIR), "privacy")
                merged.to_csv(os.path.join(suite_root, "privacy_tradeoff.csv"), index=False)
                _write_seed_summary({"privacy": seed_frames}, str(RESULTS_DIR))
                plot_privacy_tradeoff(
                    merged, figures_dir=os.path.join(str(RESULTS_DIR), "figures")
                )

        elif args.suite == "scalability":
            dataset = build_quantum_dataset(
                cfg.data, seed=cfg.data.random_seed,
                results_dir=os.path.join(str(RESULTS_DIR), "scalability"),
                preprocessor_save_path=os.path.join(str(RESULTS_DIR), "preprocessor.pkl"),
            )
            df = run_e8_scalability(cfg, dataset,
                                     sample_sizes=[50, 100, 200, 300, 500],
                                     results_dir=os.path.join(str(RESULTS_DIR), "scalability"))
            if not df.empty:
                plot_scalability(df, figures_dir=os.path.join(str(RESULTS_DIR), "figures"))

        elif args.suite == "ablation":
            seed_frames = []
            seed_list = list(dict.fromkeys(cfg.seeds or [cfg.data.random_seed]))
            for seed in seed_list:
                seed_cfg = copy.deepcopy(cfg)
                seed_cfg.data.random_seed = int(seed)
                seed_cfg.seeds = [int(seed)]
                set_global_seed(int(seed))
                seed_dir = os.path.join(
                    str(RESULTS_DIR), "ablations", f"seed_{seed}"
                )
                dataset = build_quantum_dataset(
                    seed_cfg.data, seed=int(seed), results_dir=seed_dir,
                    preprocessor_save_path=os.path.join(seed_dir, "preprocessor.pkl"),
                )
                client_data, _ = iid_partition(
                    dataset["X_train_enc"], dataset["y_train"],
                    n_clients=seed_cfg.federated.n_clients, seed=int(seed),
                    class_names=dataset["class_names"],
                )
                df = run_e9_ablation(
                    seed_cfg, dataset, client_data, results_dir=seed_dir
                )
                if not df.empty:
                    df = df.copy()
                    df["seed"] = int(seed)
                    df.to_csv(os.path.join(seed_dir, "raw_results.csv"), index=False)
                    seed_frames.append(df)
            if seed_frames:
                merged = pd.concat(seed_frames, ignore_index=True, sort=False)
                ablation_root = os.path.join(str(RESULTS_DIR), "ablations")
                merged.to_csv(
                    os.path.join(ablation_root, "ablation_results.csv"), index=False
                )
                _write_seed_summary({"ablations": seed_frames}, str(RESULTS_DIR))
                plot_ablation_comparison(
                    merged, figures_dir=os.path.join(str(RESULTS_DIR), "figures")
                )

        elif args.suite == "full":
            rerun_suites = {
                item.strip() for item in args.rerun_suites.split(",") if item.strip()
            }
            valid_suites = {
                "baselines", "local_vs_fed", "non_iid", "aggregation", "privacy",
                "nisq", "heterogeneous", "scalability", "ablations",
            }
            invalid_suites = rerun_suites - valid_suites
            if invalid_suites:
                raise ValueError(f"Unknown full-suite name(s): {sorted(invalid_suites)}")
            if rerun_suites and not args.resume_full:
                raise ValueError("--rerun-suites requires --resume-full")
            run_full_suite(
                cfg, log, resume_completed=args.resume_full,
                rerun_suites=rerun_suites,
            )

        else:
            log.error(f"Unknown suite: {args.suite}")
            success = False

    except KeyboardInterrupt:
        log.warning("\nExperiment interrupted by user (Ctrl+C)")
        import traceback
        try:
            failure_path = save_failure_record(
                args.suite, "Experiment interrupted by user", traceback.format_exc(),
                config_path=args.config, status="interrupted",
            )
            log.warning(f"Interruption record saved: {failure_path}")
        except OSError as record_error:
            log.error(f"Could not save interruption record: {record_error}")
        success = False
    except Exception as e:
        log.error(f"\nExperiment failed: {e}")
        import traceback
        traceback_text = traceback.format_exc()
        traceback.print_exc()
        try:
            failure_path = save_failure_record(
                args.suite, str(e), traceback_text, config_path=args.config,
            )
            log.warning(f"Failure record saved: {failure_path}")
        except OSError as record_error:
            log.error(f"Could not save failure record: {record_error}")
        success = False

    total_time = time.time() - t_start
    status = "SUCCESS" if success else "FAILED"

    log.experiment(f"\n{'='*65}")
    log.experiment(f"  SUITE: {args.suite.upper()} — {status}")
    log.experiment(f"  Total time: {total_time/60:.1f} minutes")
    log.experiment(f"  Results: {RESULTS_DIR}")
    log.experiment(f"{'='*65}\n")

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
