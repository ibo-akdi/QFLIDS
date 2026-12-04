"""
=============================================================================
src/baselines.py — Classical and Federated Baseline Models
=============================================================================
Project: Privacy-Preserving IIoT IDS via Federated Quantum Kernel SVM

Runs all baseline comparisons on the same splits as QKSVM:
  Classical:
    - Logistic Regression
    - Classical RBF SVM
    - Random Forest
    - LightGBM / XGBoost

  Federated Baselines:
    - Local-only QKSVM (no federation)
    - Centralized classical SVM
    - Centralized QKSVM
    - Classical Federated (FedAvg-style)
    - Fed-QKSVM baseline (sample-weighted)
    - Proposed class-aware Fed-QKSVM
    - Proposed class+noise-aware Fed-QKSVM
=============================================================================
"""
from __future__ import annotations

import os
import pickle
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score, balanced_accuracy_score, accuracy_score, confusion_matrix,
    classification_report,
)

from .metrics import (
    evaluate_predictions, evaluate_confusion_matrix, ExperimentMetrics, get_memory_mb,
)
from .quantum_kernel import compute_kernel_matrix, N_QUBITS, NISQNoiseConfig
from .logger import get_logger

log = get_logger()


def _matched_federated_objective_gradient(
    X: np.ndarray,
    y: np.ndarray,
    coefficients: np.ndarray,
    bias: np.ndarray,
    client_indices: List[np.ndarray],
    multiclass_strategy: str = "crammer_singer",
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Central gradient of the sample-weighted local class-balanced objective.

    Each client's squared-hinge loss uses the same locally normalized class
    weights as ``FedQKSVMClient``. The local objectives are combined with
    sample-count weights, exactly matching their gradient average when all
    clients start from the same model. This matches the objective, not the
    multi-step FedAvg optimization trajectory.
    """
    from .federation import _squared_hinge_gradient

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or not len(y):
        raise ValueError("X and y must be aligned non-empty training arrays")
    if not client_indices:
        raise ValueError("At least one client partition is required")
    flattened = np.concatenate([np.asarray(idx, dtype=int) for idx in client_indices])
    if (len(flattened) != len(X) or not np.array_equal(
            np.sort(flattened), np.arange(len(X)))):
        raise ValueError("client_indices must partition every train row exactly once")

    grad_w = np.zeros_like(coefficients, dtype=float)
    grad_b = np.zeros_like(bias, dtype=float)
    total_loss = 0.0
    for idx in client_indices:
        idx = np.asarray(idx, dtype=int)
        local_grad_w, local_grad_b, local_loss = _squared_hinge_gradient(
            X[idx], y[idx], coefficients, bias,
            multiclass_strategy=multiclass_strategy,
        )
        weight = len(idx) / len(X)
        grad_w += weight * local_grad_w
        grad_b += weight * local_grad_b
        total_loss += weight * local_loss
    return grad_w, grad_b, float(total_loss)


def run_matched_objective_centralized_baseline(
    X_train_features: np.ndarray,
    y_train: np.ndarray,
    client_indices: List[np.ndarray],
    X_validation_features: np.ndarray,
    y_validation: np.ndarray,
    X_test_features: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    learning_rate: float,
    regularization: float,
    total_steps: int,
    multiclass_strategy: str = "crammer_singer",
) -> Dict:
    """Fit a centralized linear model on the federated objective and map.

    Nyström features are supplied by the caller so they can be shared exactly
    with a federated run. Checkpoint selection uses validation Macro-F1; the
    test split is evaluated only once after selecting the best step.
    """
    started = time.perf_counter()
    X_train_features = np.asarray(X_train_features, dtype=float)
    y_train = np.asarray(y_train, dtype=int)
    X_validation_features = np.asarray(X_validation_features, dtype=float)
    y_validation = np.asarray(y_validation, dtype=int)
    X_test_features = np.asarray(X_test_features, dtype=float)
    y_test = np.asarray(y_test, dtype=int)
    n_classes = len(class_names)
    if (learning_rate <= 0 or regularization < 0 or total_steps < 1
            or X_train_features.shape[1] == 0):
        raise ValueError("Invalid optimizer settings or empty feature dimension")

    W = np.zeros((X_train_features.shape[1], n_classes), dtype=float)
    b = np.zeros(n_classes, dtype=float)
    best_macro = -1.0
    best_step = None
    best_W = best_b = None
    validation_curve = []
    for step in range(1, total_steps + 1):
        grad_w, grad_b, objective = _matched_federated_objective_gradient(
            X_train_features, y_train, W, b, client_indices,
            multiclass_strategy=multiclass_strategy,
        )
        W -= learning_rate * (grad_w + regularization * W)
        b -= learning_rate * grad_b
        pred_val = np.argmax(X_validation_features @ W + b[None, :], axis=1)
        val_macro = float(f1_score(
            y_validation, pred_val, labels=np.arange(n_classes),
            average="macro", zero_division=0,
        ))
        validation_curve.append({
            "step": step, "objective": objective,
            "validation_macro_f1": val_macro,
        })
        if val_macro > best_macro:
            best_macro = val_macro
            best_step = step
            best_W, best_b = W.copy(), b.copy()

    pred_test = np.argmax(X_test_features @ best_W + best_b[None, :], axis=1)
    labels = np.arange(n_classes)
    return {
        "accuracy": float(accuracy_score(y_test, pred_test)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred_test)),
        "macro_f1": float(f1_score(
            y_test, pred_test, labels=labels, average="macro", zero_division=0,
        )),
        "classification_report": classification_report(
            y_test, pred_test, labels=labels, target_names=class_names,
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_test, pred_test, labels=labels).tolist(),
        "best_validation_macro_f1": best_macro,
        "best_step": int(best_step),
        "validation_curve": validation_curve,
        "coefficient_shape": list(best_W.shape),
        "optimizer_objective": (
            "sample-weighted mean of locally class-balanced multiclass squared-hinge losses"
        ),
        "optimization_path_note": (
            "central full-gradient steps; objective matches the common-start "
            "sample-weighted client gradient, but trajectory differs from multi-step FedAvg"
        ),
        "runtime_sec": float(time.perf_counter() - started),
    }


# -----------------------------------------------------------------------------
# 1. Classical Baselines
# -----------------------------------------------------------------------------

def run_classical_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    task: str = "binary",
    seed: int = 42,
    experiment_name: str = "classical_baseline",
    results_dir: str = "results/baselines",
    macro_f1_labels: Optional[np.ndarray] = None,
) -> List[ExperimentMetrics]:
    """
    Run all classical baseline models.

    Uses FULL features (no PCA), same train/test split as quantum models.

    Args:
        X_train, y_train: Training data (raw, not PCA-encoded)
        X_test, y_test: Test data
        class_names: Class names
        task: "binary" | "multiclass"
        seed: Random seed
        results_dir: Output directory

    Returns:
        List of ExperimentMetrics, one per model
    """
    os.makedirs(results_dir, exist_ok=True)
    results = []

    models = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=1000,
            random_state=seed, solver="lbfgs",
            multi_class="ovr" if task == "multiclass" else "auto",
        ),
        "ClassicalRBF_SVM": SVC(
            kernel="rbf", C=5.0, class_weight="balanced",
            probability=True, random_state=seed,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced",
            random_state=seed, n_jobs=-1,
        ),
    }

    # Try LightGBM
    try:
        import lightgbm as lgb
        models["LightGBM"] = lgb.LGBMClassifier(
            class_weight="balanced", random_state=seed,
            n_estimators=100, verbose=-1,
        )
    except ImportError:
        log.warning("  LightGBM not available — skipping")

    # Try XGBoost
    try:
        import xgboost as xgb
        models["XGBoost"] = xgb.XGBClassifier(
            use_label_encoder=False, eval_metric="mlogloss",
            random_state=seed, n_estimators=100, verbosity=0,
        )
    except ImportError:
        log.warning("  XGBoost not available — skipping")

    for name, model in models.items():
        log.experiment(f"\n[Baseline] {name}...")
        t0 = time.time()
        mem_before = get_memory_mb()

        try:
            model.fit(X_train, y_train)
            train_time = time.time() - t0

            t_inf = time.time()
            y_pred = model.predict(X_test)
            y_proba = None
            if hasattr(model, "predict_proba"):
                model_proba = model.predict_proba(X_test)
                # Align estimator columns to the shared project label space.
                # Natural-prior train samples may not contain rare classes.
                y_proba = np.zeros((len(X_test), len(class_names)), dtype=float)
                for column, class_id in enumerate(model.classes_):
                    if 0 <= int(class_id) < len(class_names):
                        y_proba[:, int(class_id)] = model_proba[:, column]
            inference_time = time.time() - t_inf
            total_time = time.time() - t0

            mem_after = get_memory_mb()

            m = evaluate_predictions(
                y_true=y_test,
                y_pred=y_pred,
                y_proba=y_proba,
                class_names=class_names,
                task=task,
                model_name=name,
                experiment_name=experiment_name,
                seed=seed,
                n_train=len(X_train),
                train_time_sec=train_time,
                inference_time_sec=inference_time,
                print_report=True,
                macro_f1_labels=macro_f1_labels,
            )
            m.memory_mb = float(mem_after - mem_before)
            m.total_time_sec = total_time
            results.append(m)

        except Exception as e:
            log.error(f"  {name} failed: {e}")
            m = ExperimentMetrics(
                model_name=name, experiment_name=experiment_name,
                status="failed", error_message=str(e), seed=seed,
            )
            results.append(m)

    return results


# -----------------------------------------------------------------------------
# 2. Centralized QKSVM Baseline
# -----------------------------------------------------------------------------

def run_centralized_qksvm(
    X_train_enc: np.ndarray,
    y_train: np.ndarray,
    X_test_enc: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    C: float = 5.0,
    noise_cfg: Optional[NISQNoiseConfig] = None,
    task: str = "binary",
    seed: int = 42,
    experiment_name: str = "centralized_qksvm",
    label: str = "QKSVM (Clean)",
) -> ExperimentMetrics:
    """
    Run centralized (non-federated) QKSVM — upper bound on QKSVM performance.

    Args:
        X_train_enc, X_test_enc: PCA-encoded, angle-scaled feature matrices
        y_train, y_test: Labels
        C: SVM regularization
        noise_cfg: NISQ noise (None = clean)
        label: Display name

    Returns:
        ExperimentMetrics
    """
    log.experiment(f"\n[Centralized QKSVM] {label}...")
    noise_str = f"p={noise_cfg.p_depolarizing}" if noise_cfg else "clean"
    log.quantum(f"  Kernel type: IQP/ZZ 4-qubit, noise={noise_str}")

    t0 = time.time()

    # Train kernel
    log.quantum(f"  Computing train kernel ({len(X_train_enc)}×{len(X_train_enc)})...")
    K_train, k_train_time = compute_kernel_matrix(
        X_train_enc, noise_cfg=noise_cfg,
        show_progress=True, desc="Train-K",
    )

    # Test kernel
    log.quantum(f"  Computing test kernel ({len(X_test_enc)}×{len(X_train_enc)})...")
    K_test, k_test_time = compute_kernel_matrix(
        X_test_enc, X_train_enc, noise_cfg=noise_cfg,
        show_progress=True, desc="Test-K",
    )
    kernel_total_time = k_train_time + k_test_time

    # Train QSVM
    svm = SVC(
        kernel="precomputed", C=C, class_weight="balanced",
        probability=True, random_state=seed,
    )
    t_fit = time.time()
    svm.fit(K_train, y_train)
    fit_time = time.time() - t_fit

    # Evaluate
    t_inf = time.time()
    y_pred = svm.predict(K_test)
    y_proba = svm.predict_proba(K_test) if hasattr(svm, "predict_proba") else None
    if y_proba is not None:
        aligned_proba = np.zeros((len(y_test), len(class_names)), dtype=float)
        for column, class_id in enumerate(svm.classes_):
            if 0 <= int(class_id) < len(class_names):
                aligned_proba[:, int(class_id)] = y_proba[:, column]
        y_proba = aligned_proba
    inf_time = time.time() - t_inf

    total_time = time.time() - t0

    m = evaluate_predictions(
        y_true=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        class_names=class_names,
        task=task,
        model_name=label,
        experiment_name=experiment_name,
        seed=seed,
        n_train=len(X_train_enc),
        train_time_sec=fit_time,
        inference_time_sec=inf_time,
        kernel_time_sec=kernel_total_time,
        noise_level=noise_cfg.p_depolarizing if noise_cfg else 0.0,
        print_report=True,
    )
    m.n_kernel_evaluations = len(X_train_enc)**2 + len(X_test_enc) * len(X_train_enc)
    m.total_time_sec = total_time

    log.info(f"  Kernel evals: {m.n_kernel_evaluations:,}")
    log.info(f"  SVM support vectors: {sum(svm.n_support_)}")

    return m


# -----------------------------------------------------------------------------
# 3. Classical Federated Logistic Regression (FedAvg)
# -----------------------------------------------------------------------------

def run_classical_federated_baseline(
    client_datasets: List[Tuple[np.ndarray, np.ndarray]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    task: str = "binary",
    seed: int = 42,
    n_rounds: int = 5,
    local_epochs: int = 5,
    learning_rate: float = 0.1,
    l2: float = 1e-3,
    client_validation_datasets: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    client_test_datasets: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    round_metrics_path: Optional[str] = None,
) -> ExperimentMetrics:
    """Run full-batch multiclass logistic FedAvg on the same client split.

    A scaler is fitted only on the shared training split. Clients keep their
    rows local and transmit model parameters; aggregation weights use sample
    counts. This is a classical federated reference, not a privacy guarantee.
    """
    from sklearn.metrics import f1_score

    started = time.time()
    scaler = StandardScaler().fit(X_train)
    X_test_scaled = scaler.transform(X_test)
    classes = np.arange(len(class_names), dtype=int)
    n_features, n_classes = X_train.shape[1], len(classes)
    global_w = np.zeros((n_features, n_classes), dtype=float)
    global_b = np.zeros(n_classes, dtype=float)
    counts = np.bincount(y_train.astype(int), minlength=n_classes).astype(float)
    class_weights = len(y_train) / np.maximum(n_classes * counts, 1.0)
    t_fit = time.time()

    def probabilities(features, weights, bias):
        logits = features @ weights + bias
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        return exp_logits / np.maximum(exp_logits.sum(axis=1, keepdims=True), 1e-12)

    round_records = []
    validation_report_upload_bytes = 0
    for _round in range(max(int(n_rounds), 1)):
        local_models = []
        local_weights = []
        for X_client, y_client in client_datasets:
            if not len(y_client):
                continue
            X_scaled = scaler.transform(X_client)
            weights, bias = global_w.copy(), global_b.copy()
            y_idx = y_client.astype(int)
            one_hot = np.eye(n_classes, dtype=float)[y_idx]
            row_weights = class_weights[y_idx]
            for _epoch in range(max(int(local_epochs), 1)):
                probs = probabilities(X_scaled, weights, bias)
                errors = (probs - one_hot) * row_weights[:, None]
                grad_w = X_scaled.T @ errors / len(y_idx) + l2 * weights
                grad_b = errors.mean(axis=0)
                weights -= learning_rate * grad_w
                bias -= learning_rate * grad_b
            local_models.append((weights, bias))
            local_weights.append(len(y_idx))

        normalized = np.asarray(local_weights, dtype=float)
        normalized /= normalized.sum()
        global_w = sum(w * model[0] for w, model in zip(normalized, local_models))
        global_b = sum(w * model[1] for w, model in zip(normalized, local_models))

        # Keep round diagnostics on client-local data. If validation shards are
        # supplied, combine only their confusion matrices for the global score.
        from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score
        client_scores = []
        for client_id, (X_client, y_client) in enumerate(client_datasets):
            pred = np.argmax(
                probabilities(scaler.transform(X_client), global_w, global_b), axis=1
            )
            client_scores.append({
                "client_id": client_id,
                "macro_f1": float(f1_score(y_client, pred, average="macro", zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(y_client, pred)),
            })
        record = {
            "round": _round + 1,
            "client_macro_f1": [item["macro_f1"] for item in client_scores],
            "client_balanced_accuracy": [item["balanced_accuracy"] for item in client_scores],
            "client_f1_min": min(item["macro_f1"] for item in client_scores),
            "client_f1_max": max(item["macro_f1"] for item in client_scores),
            "client_f1_gap": max(item["macro_f1"] for item in client_scores)
                - min(item["macro_f1"] for item in client_scores),
        }
        if client_validation_datasets is not None:
            if len(client_validation_datasets) != len(client_datasets):
                raise ValueError("Validation shards must match the client count")
            matrices = []
            client_validation_reports = []
            for client_id, (X_client_val, y_client_val) in enumerate(client_validation_datasets):
                pred_val = np.argmax(
                    probabilities(scaler.transform(X_client_val), global_w, global_b), axis=1
                )
                client_cm = confusion_matrix(
                    y_client_val, pred_val, labels=classes
                )
                matrices.append(client_cm)
                client_validation_reports.append({
                    "client_id": client_id, "split": "validation",
                    "confusion_matrix": client_cm,
                })
            report_bytes = sum(len(pickle.dumps(item)) for item in client_validation_reports)
            validation_report_upload_bytes += report_bytes
            record["validation_report_upload_bytes"] = report_bytes
            aggregate_cm = np.sum(matrices, axis=0)
            tp = np.diag(aggregate_cm).astype(float)
            support = aggregate_cm.sum(axis=1).astype(float)
            predicted = aggregate_cm.sum(axis=0).astype(float)
            precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
            recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
            f1 = np.divide(2 * precision * recall, precision + recall,
                           out=np.zeros_like(tp), where=(precision + recall) > 0)
            active = (support + predicted) > 0
            record["global_val_macro_f1"] = float(f1[active].mean()) if active.any() else 0.0
            record["global_val_confusion_matrix"] = aggregate_cm.tolist()
        round_records.append(record)

    fit_time = time.time() - t_fit
    inference_start = time.time()
    test_report_upload_bytes = 0
    if client_test_datasets is not None:
        from sklearn.metrics import confusion_matrix
        if len(client_test_datasets) != len(client_datasets):
            raise ValueError("Test shards must match the client count")
        aggregate_cm = np.zeros((n_classes, n_classes), dtype=np.int64)
        test_reports = []
        for client_id, (X_client_test, y_client_test) in enumerate(client_test_datasets):
            pred_test = np.argmax(
                probabilities(scaler.transform(X_client_test), global_w, global_b), axis=1
            )
            client_cm = confusion_matrix(y_client_test, pred_test, labels=classes)
            aggregate_cm += client_cm
            test_reports.append({
                "client_id": client_id, "split": "test", "confusion_matrix": client_cm,
            })
        test_report_upload_bytes = sum(len(pickle.dumps(item)) for item in test_reports)
        inference_time = time.time() - inference_start
        metrics = evaluate_confusion_matrix(
            aggregate_cm, class_names=class_names, task=task,
            model_name="Classical-FedAvg-LogisticRegression",
            experiment_name="E2_classical_federated_baseline", seed=seed,
            n_train=len(X_train), n_test=len(y_test), train_time_sec=fit_time,
            inference_time_sec=inference_time, print_report=True,
        )
    else:
        y_pred = np.argmax(probabilities(X_test_scaled, global_w, global_b), axis=1)
        inference_time = time.time() - inference_start
        metrics = evaluate_predictions(
            y_true=y_test, y_pred=y_pred, class_names=class_names, task=task,
            model_name="Classical-FedAvg-LogisticRegression",
            experiment_name="E2_classical_federated_baseline", seed=seed,
            n_train=len(X_train), train_time_sec=fit_time,
            inference_time_sec=inference_time, print_report=True,
        )
    parameter_bytes = int((global_w.size + global_b.size) * 8)
    parameter_upload_bytes = parameter_bytes * len(client_datasets) * n_rounds
    metrics.download_bytes = parameter_bytes * len(client_datasets) * n_rounds
    metrics.evaluation_report_upload_bytes = (
        validation_report_upload_bytes + test_report_upload_bytes
    )
    metrics.upload_bytes = parameter_upload_bytes + metrics.evaluation_report_upload_bytes
    metrics.total_comm_bytes = metrics.upload_bytes + metrics.download_bytes
    metrics.total_time_sec = time.time() - started
    metrics.n_kernel_evaluations = 0
    if round_metrics_path:
        os.makedirs(os.path.dirname(round_metrics_path) or ".", exist_ok=True)
        pd.DataFrame(round_records).to_csv(round_metrics_path, index=False)
    return metrics


# -----------------------------------------------------------------------------
# 4. Local-Only QKSVM (each client trains independently, no federation)
# -----------------------------------------------------------------------------

def run_local_only_qksvm(
    client_datasets: List[Tuple[np.ndarray, np.ndarray]],
    X_test_enc: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    C: float = 5.0,
    noise_configs: Optional[List[Optional[NISQNoiseConfig]]] = None,
    task: str = "binary",
    seed: int = 42,
    experiment_name: str = "local_only",
) -> ExperimentMetrics:
    """
    Run local-only QKSVM: each client trains independently.

    This is the "no federation" baseline — shows what you get
    without any federated learning.

    Returns global metrics (average over clients).
    """
    log.experiment(f"\n[Local-Only QKSVM] {len(client_datasets)} clients...")
    n_clients = len(client_datasets)
    if noise_configs is None:
        noise_configs = [None] * n_clients

    client_metrics = []

    for k, (X_k, y_k) in enumerate(client_datasets):
        noise_cfg = noise_configs[k]
        log.info(f"  Client {k}: {len(X_k)} samples, "
                 f"noise={noise_cfg.p_depolarizing if noise_cfg else 0}")

        # Train local kernel
        K_k, _ = compute_kernel_matrix(X_k, noise_cfg=noise_cfg, show_progress=False)

        # Train local SVM
        svm_k = SVC(
            kernel="precomputed", C=C, class_weight="balanced",
            probability=True, random_state=seed + k,
        )
        try:
            svm_k.fit(K_k, y_k)
        except Exception as e:
            log.warning(f"  Client {k} SVM failed: {e}")
            continue

        # Evaluate on global test set
        K_test_k, _ = compute_kernel_matrix(X_test_enc, X_k, noise_cfg=noise_cfg,
                                             show_progress=False)
        y_pred_k = svm_k.predict(K_test_k)

        local_f1 = float(f1_score(y_test, y_pred_k, average="macro", zero_division=0))
        log.info(f"  Client {k} test Macro-F1: {local_f1:.4f}")
        client_metrics.append(local_f1)

    if not client_metrics:
        return ExperimentMetrics(model_name="LocalOnly", status="failed",
                                  experiment_name=experiment_name)

    # Aggregate by averaging client test metrics
    avg_f1 = float(np.mean(client_metrics))
    m = ExperimentMetrics(
        model_name="LocalOnly-QKSVM",
        experiment_name=experiment_name,
        seed=seed,
        task=task,
        macro_f1=avg_f1,
        client_f1s=client_metrics,
        worst_client_f1=float(min(client_metrics)),
        best_client_f1=float(max(client_metrics)),
        client_f1_std=float(np.std(client_metrics)),
        fairness_gap=float(max(client_metrics) - min(client_metrics)),
        status="success",
    )
    return m


# -----------------------------------------------------------------------------
# 4. Comparison Table Builder
# -----------------------------------------------------------------------------

def build_comparison_table(
    metrics_list: List[ExperimentMetrics],
    output_path: str,
) -> pd.DataFrame:
    """
    Build formatted comparison table from list of metrics.

    Args:
        metrics_list: Results from all models
        output_path: CSV output path

    Returns:
        DataFrame with comparison
    """
    rows = []
    for m in metrics_list:
        rows.append({
            "Model": m.model_name,
            "Accuracy": m.accuracy,
            "Balanced_Accuracy": m.balanced_accuracy,
            "Macro_F1": m.macro_f1,
            "Weighted_F1": m.weighted_f1,
            "Macro_Precision": m.macro_precision,
            "Macro_Recall": m.macro_recall,
            "Attack_Recall": m.attack_recall,
            "Benign_Recall": m.benign_recall,
            "FPR": m.fpr,
            "AUC_ROC": m.auc_roc,
            "AUC_PR": m.auc_pr,
            "Inference_Time_s": m.inference_time_sec,
            "Train_Time_s": m.train_time_sec,
            "Kernel_Time_s": m.kernel_time_sec,
            "Total_Time_s": m.total_time_sec,
            "N_Train": m.n_train,
            "N_Test": m.n_test,
            "Status": m.status,
        })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    log.info(f"\n  Comparison table saved: {output_path}")

    # Print table
    log.experiment(f"\n{'='*80}")
    log.experiment("  MODEL COMPARISON TABLE")
    log.experiment(f"{'='*80}")
    display_cols = ["Model", "Accuracy", "Macro_F1", "Attack_Recall", "FPR", "AUC_ROC"]
    log.experiment(df[display_cols].to_string(index=False, float_format="{:.4f}".format))

    return df
