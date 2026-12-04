"""
=============================================================================
src/metrics.py — Comprehensive Evaluation Metrics
=============================================================================
Project: Privacy-Preserving IIoT IDS via Federated Quantum Kernel SVM

Computes all required metrics for academic reporting:
  - Accuracy, Balanced Accuracy
  - Macro/Weighted Precision, Recall, F1
  - Per-class Precision, Recall, F1
  - Confusion matrix
  - FPR, FNR, TPR
  - ROC-AUC, PR-AUC
  - Federated metrics: client F1, fairness gap
  - Quantum metrics: kernel alignment, distortion
  - System metrics: runtime, memory, communication bytes
=============================================================================
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
    roc_auc_score, average_precision_score,
)

from .logger import get_logger

log = get_logger()


def macro_fpr_from_confusion_matrix(confusion: np.ndarray) -> float:
    """Return macro one-vs-rest FPR for a multiclass confusion matrix."""
    cm = np.asarray(confusion, dtype=float)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or not cm.size:
        raise ValueError("confusion must be a non-empty square matrix")
    total = float(cm.sum())
    fprs = []
    for class_index in range(cm.shape[0]):
        tp = float(cm[class_index, class_index])
        fp = float(cm[:, class_index].sum() - tp)
        fn = float(cm[class_index, :].sum() - tp)
        tn = total - tp - fp - fn
        if fp + tn > 0:
            fprs.append(fp / (fp + tn))
    return float(np.mean(fprs)) if fprs else 0.0


# -----------------------------------------------------------------------------
# 1. Metric Dataclass
# -----------------------------------------------------------------------------

@dataclass
class ExperimentMetrics:
    """All metrics for a single experiment run."""

    # Experiment info
    experiment_name: str = ""
    model_name: str = ""
    seed: int = 42
    task: str = "binary"
    n_train: int = 0
    n_test: int = 0

    # Core classification metrics
    accuracy: float = 0.0
    balanced_accuracy: float = 0.0
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    macro_f1: float = 0.0
    observed_class_macro_f1: float = 0.0
    macro_f1_class_scope: str = ""
    balanced_accuracy_class_scope: str = ""
    weighted_f1: float = 0.0
    weighted_precision: float = 0.0
    weighted_recall: float = 0.0

    # Per-class (dicts: class_name -> value)
    per_class_precision: Dict[str, Optional[float]] = field(default_factory=dict)
    per_class_recall: Dict[str, Optional[float]] = field(default_factory=dict)
    per_class_f1: Dict[str, Optional[float]] = field(default_factory=dict)
    per_class_support: Dict[str, int] = field(default_factory=dict)

    # Binary-specific
    attack_recall: float = 0.0      # TPR for attack class
    benign_recall: float = 0.0      # TNR for benign class
    fpr: float = 0.0                # False positive rate
    fnr: float = 0.0                # False negative rate

    # ROC / PR curves
    auc_roc: Optional[float] = 0.0
    auc_pr: Optional[float] = 0.0   # Average precision (PR-AUC)

    # Federated metrics
    global_macro_f1: float = 0.0
    client_f1s: List[float] = field(default_factory=list)
    worst_client_f1: float = 0.0
    best_client_f1: float = 0.0
    client_f1_std: float = 0.0
    fairness_gap: float = 0.0

    # Quantum kernel metrics
    kernel_target_alignment: float = 0.0
    kernel_frobenius_norm: float = 0.0
    noise_frobenius_distance: float = 0.0
    noise_relative_distortion: float = 0.0
    kernel_n_negative_eigenvalues: int = 0
    kernel_min_eigenvalue: float = 0.0

    # System metrics
    train_time_sec: float = 0.0
    inference_time_sec: float = 0.0
    kernel_time_sec: float = 0.0
    total_time_sec: float = 0.0
    memory_mb: float = 0.0
    n_kernel_evaluations: int = 0
    n_circuit_executions: int = 0

    # Communication (federated)
    upload_bytes: int = 0
    download_bytes: int = 0
    total_comm_bytes: int = 0
    evaluation_report_upload_bytes: int = 0

    # Privacy
    privacy_mode: str = "none"
    dp_epsilon: float = float("inf")
    dp_delta: float = 0.0

    # Noise
    noise_level: float = 0.0
    f1_noise_degradation: float = 0.0

    # Confusion matrix (flattened)
    confusion_matrix: List[List[int]] = field(default_factory=list)

    # Status
    status: str = "success"
    error_message: str = ""

    def to_flat_dict(self) -> Dict:
        """Flatten to single-level dict for CSV export."""
        d = asdict(self)
        # Flatten per-class dicts
        for prefix in ["per_class_precision", "per_class_recall",
                        "per_class_f1", "per_class_support"]:
            for cls, val in d.pop(prefix, {}).items():
                d[f"{prefix}_{cls.lower().replace(' ', '_')}"] = val
        # Stringify confusion matrix
        d["confusion_matrix"] = str(self.confusion_matrix)
        # Stringify lists
        d["client_f1s"] = str(self.client_f1s)
        return d


# -----------------------------------------------------------------------------
# 2. Main Evaluation Function
# -----------------------------------------------------------------------------

def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
    task: str = "binary",
    model_name: str = "",
    experiment_name: str = "",
    seed: int = 42,
    n_train: int = 0,
    inference_time_sec: float = 0.0,
    kernel_time_sec: float = 0.0,
    train_time_sec: float = 0.0,
    noise_level: float = 0.0,
    privacy_mode: str = "none",
    dp_epsilon: float = float("inf"),
    print_report: bool = True,
    macro_f1_labels: Optional[np.ndarray] = None,
) -> ExperimentMetrics:
    """
    Comprehensive prediction evaluation.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Class probabilities [N, n_classes] (for AUC)
        class_names: Ordered class name list
        task: "binary" | "multiclass"
        model_name: Model identifier for logging
        print_report: Print formatted report

    Returns:
        ExperimentMetrics dataclass with all metrics
    """
    if class_names is None:
        classes = np.unique(np.concatenate([y_true, y_pred]))
        class_names = [str(c) for c in classes]

    m = ExperimentMetrics(
        experiment_name=experiment_name,
        model_name=model_name,
        seed=seed,
        task=task,
        n_train=n_train,
        n_test=len(y_true),
        inference_time_sec=inference_time_sec,
        kernel_time_sec=kernel_time_sec,
        train_time_sec=train_time_sec,
        noise_level=noise_level,
        privacy_mode=privacy_mode,
        dp_epsilon=dp_epsilon,
        auc_roc=None,
        auc_pr=None,
    )

    # Core metrics
    macro_labels = (np.unique(np.concatenate([y_true, y_pred]))
                    if macro_f1_labels is None else np.asarray(macro_f1_labels))
    m.accuracy = float(accuracy_score(y_true, y_pred))
    m.balanced_accuracy = float(balanced_accuracy_score(y_true, y_pred))
    m.macro_precision = float(precision_score(
        y_true, y_pred, labels=macro_labels, average="macro", zero_division=0
    ))
    m.macro_recall = float(recall_score(
        y_true, y_pred, labels=macro_labels, average="macro", zero_division=0
    ))
    m.observed_class_macro_f1 = float(
        f1_score(y_true, y_pred, average="macro", zero_division=0)
    )
    if macro_f1_labels is None:
        m.macro_f1 = m.observed_class_macro_f1
    else:
        m.macro_f1 = float(f1_score(
            y_true, y_pred, labels=macro_labels, average="macro", zero_division=0
        ))

    def label_name(label: object) -> str:
        try:
            numeric = float(label)
            index = int(numeric)
            if numeric.is_integer() and 0 <= index < len(class_names):
                return str(class_names[index])
        except (TypeError, ValueError, OverflowError):
            pass
        return str(label)

    m.macro_f1_class_scope = ",".join(label_name(label) for label in macro_labels)
    supported_labels = np.unique(y_true)
    m.balanced_accuracy_class_scope = ",".join(
        label_name(label) for label in supported_labels
    )
    m.weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    m.weighted_precision = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    m.weighted_recall = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))

    # Per-class metrics use the configured label space, including a class that
    # is predicted but absent from y_true. This keeps per-class reports aligned
    # with the fixed-label federated confusion-matrix path.
    for c in range(len(class_names)):
        mask = y_true == c
        predicted_mask = y_pred == c
        name = class_names[c]
        if mask.sum() == 0:
            m.per_class_precision[name] = (
                0.0 if predicted_mask.sum() > 0 else None
            )
            m.per_class_recall[name] = None
            # Recall is not estimable without positives. If the model predicts
            # this unsupported class, F1=0 records those false positives;
            # if it is never predicted either, the class is fully unobserved.
            m.per_class_f1[name] = 0.0 if predicted_mask.sum() > 0 else None
            m.per_class_support[name] = 0
            continue
        prec = float(precision_score(y_true == c, y_pred == c, zero_division=0))
        rec = float(recall_score(y_true == c, y_pred == c, zero_division=0))
        f1v = float(f1_score(y_true == c, y_pred == c, zero_division=0))
        m.per_class_precision[name] = prec
        m.per_class_recall[name] = rec
        m.per_class_f1[name] = f1v
        m.per_class_support[name] = int(mask.sum())

    # Binary-specific
    if task == "binary" and len(class_names) == 2:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        m.confusion_matrix = cm.tolist()
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            m.fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            m.fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
            # Attack = class 1
            m.attack_recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            # Benign = class 0
            m.benign_recall = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    else:
        labels = np.arange(len(class_names))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        m.confusion_matrix = cm.tolist()
        # For multiclass runs, report macro one-vs-rest FPR. Binary runs
        # retain the conventional benign false-positive rate.
        m.fpr = macro_fpr_from_confusion_matrix(cm)

    # ROC-AUC / PR-AUC
    if y_proba is not None and len(np.unique(y_true)) >= 2:
        try:
            if task == "binary" and y_proba.shape[1] == 2:
                m.auc_roc = float(roc_auc_score(y_true, y_proba[:, 1]))
                m.auc_pr = float(average_precision_score(y_true, y_proba[:, 1]))
            elif task == "multiclass" and y_proba.shape[1] == len(class_names):
                # Compute macro one-vs-rest scores only for classes present in
                # the test split. A class with zero support has no test AUC.
                roc_scores, pr_scores = [], []
                for class_id in range(len(class_names)):
                    binary_true = (y_true == class_id).astype(int)
                    if binary_true.min() == binary_true.max():
                        continue
                    score = y_proba[:, class_id]
                    roc_scores.append(float(roc_auc_score(binary_true, score)))
                    pr_scores.append(float(average_precision_score(binary_true, score)))
                if roc_scores:
                    m.auc_roc = float(np.mean(roc_scores))
                    m.auc_pr = float(np.mean(pr_scores))
        except Exception as e:
            log.warning(f"  AUC computation failed: {e}")

    if print_report:
        _print_metrics_report(m, y_true, y_pred, class_names)

    return m


def evaluate_confusion_matrix(
    matrix: np.ndarray,
    class_names: List[str],
    task: str = "multiclass",
    model_name: str = "",
    experiment_name: str = "",
    seed: int = 42,
    n_train: int = 0,
    n_test: Optional[int] = None,
    inference_time_sec: float = 0.0,
    kernel_time_sec: float = 0.0,
    train_time_sec: float = 0.0,
    privacy_mode: str = "none",
    dp_epsilon: float = float("inf"),
    print_report: bool = True,
) -> ExperimentMetrics:
    """Calculate classification metrics from client-aggregated counts only.

    This supports data-local evaluation: clients upload confusion counts, while
    raw evaluation rows, labels, and predictions remain on the clients.
    ROC-AUC and PR-AUC require score information and are deliberately null here.
    """
    cm = np.asarray(matrix, dtype=np.int64)
    if (cm.ndim != 2 or cm.shape[0] != cm.shape[1]
            or cm.shape[0] != len(class_names) or np.any(cm < 0)):
        raise ValueError("Confusion matrix must be non-negative, square, and match class_names")
    if cm.sum() <= 0:
        raise ValueError("Cannot evaluate an empty aggregated confusion matrix")

    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1_values = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros_like(tp), where=(precision + recall) > 0,
    )
    active = (support + predicted) > 0
    supported = support > 0

    m = ExperimentMetrics(
        experiment_name=experiment_name,
        model_name=model_name,
        seed=seed,
        task=task,
        n_train=n_train,
        n_test=int(cm.sum()) if n_test is None else int(n_test),
        inference_time_sec=inference_time_sec,
        kernel_time_sec=kernel_time_sec,
        train_time_sec=train_time_sec,
        privacy_mode=privacy_mode,
        dp_epsilon=dp_epsilon,
        confusion_matrix=cm.tolist(),
        auc_roc=None,
        auc_pr=None,
    )
    total = float(cm.sum())
    m.accuracy = float(tp.sum() / total)
    m.balanced_accuracy = float(recall[supported].mean()) if np.any(supported) else 0.0
    m.macro_precision = float(precision[active].mean()) if np.any(active) else 0.0
    m.macro_recall = float(recall[supported].mean()) if np.any(supported) else 0.0
    m.macro_f1 = float(f1_values[active].mean()) if np.any(active) else 0.0
    m.weighted_precision = float(np.dot(precision, support) / total)
    m.weighted_recall = float(np.dot(recall, support) / total)
    m.weighted_f1 = float(np.dot(f1_values, support) / total)
    for index, name in enumerate(class_names):
        if support[index] == 0 and predicted[index] == 0:
            m.per_class_precision[name] = None
            m.per_class_recall[name] = None
            m.per_class_f1[name] = None
            m.per_class_support[name] = 0
        else:
            m.per_class_precision[name] = float(precision[index])
            m.per_class_recall[name] = float(recall[index])
            m.per_class_f1[name] = float(f1_values[index])
            m.per_class_support[name] = int(support[index])
    if task == "binary" and cm.shape == (2, 2):
        tn, fp, fn, true_positive = cm.ravel()
        m.fpr = float(fp / (fp + tn)) if fp + tn else 0.0
        m.fnr = float(fn / (fn + true_positive)) if fn + true_positive else 0.0
        m.attack_recall = float(true_positive / (true_positive + fn)) if true_positive + fn else 0.0
        m.benign_recall = float(tn / (tn + fp)) if tn + fp else 0.0
    else:
        m.fpr = macro_fpr_from_confusion_matrix(cm)
    if print_report:
        log.metric(
            f"  {model_name}: accuracy={m.accuracy:.4f}, "
            f"balanced_accuracy={m.balanced_accuracy:.4f}, "
            f"macro_F1={m.macro_f1:.4f}; AUC unavailable from aggregate counts"
        )
    return m


def _print_metrics_report(
    m: ExperimentMetrics,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
) -> None:
    """Print formatted metrics report."""
    log.metric(f"\n{'═'*65}")
    log.metric(f"  METRICS: {m.model_name} | {m.experiment_name}")
    log.metric(f"{'═'*65}")

    log.metric(f"\n  Core Classification:")
    log.metric(f"    Accuracy:           {m.accuracy:.4f}")
    log.metric(f"    Balanced Accuracy:  {m.balanced_accuracy:.4f}")
    log.metric(f"    Macro-F1:           {m.macro_f1:.4f}  <- key metric")
    log.metric(f"    Weighted-F1:        {m.weighted_f1:.4f}")
    log.metric(f"    Macro-Precision:    {m.macro_precision:.4f}")
    log.metric(f"    Macro-Recall:       {m.macro_recall:.4f}")

    if m.task == "binary":
        log.metric(f"\n  Binary Classification:")
        log.metric(f"    Attack Recall:      {m.attack_recall:.4f}  (TPR)")
        log.metric(f"    Benign Recall:      {m.benign_recall:.4f}  (TNR)")
        log.metric(f"    False Positive Rate:{m.fpr:.4f}")
        log.metric(f"    False Negative Rate:{m.fnr:.4f}")

    if m.auc_roc is not None and m.auc_roc > 0:
        log.metric(f"\n  Curve Metrics:")
        log.metric(f"    ROC-AUC:            {m.auc_roc:.4f}")
        if m.auc_pr is not None:
            log.metric(f"    PR-AUC:             {m.auc_pr:.4f}")

    log.metric(f"\n  Per-Class Recall:")
    for cls, val in m.per_class_recall.items():
        support = m.per_class_support.get(cls, 0)
        f1v = m.per_class_f1.get(cls, 0)
        if val is None or f1v is None:
            log.metric(f"    {cls:20s}: not estimable, n={support}")
            continue
        log.metric(f"    {cls:20s}: recall={val:.4f}, f1={f1v:.4f}, n={support}")

    log.metric(f"\n  System:")
    log.metric(f"    Train time:         {m.train_time_sec:.2f}s")
    log.metric(f"    Inference time:     {m.inference_time_sec:.4f}s")
    if m.kernel_time_sec > 0:
        log.metric(f"    Kernel time:        {m.kernel_time_sec:.2f}s")

    log.metric(f"{'═'*65}\n")


# -----------------------------------------------------------------------------
# 3. Multiple Seeds Statistical Summary
# -----------------------------------------------------------------------------

def compute_statistical_summary(
    metrics_list: List[ExperimentMetrics],
) -> Dict[str, Dict]:
    """
    Compute mean, std, and 95% CI across multiple seeds.

    Args:
        metrics_list: List of ExperimentMetrics from multiple seeds

    Returns:
        summary: Dict {metric_name: {mean, std, ci_low, ci_high}}
    """
    if not metrics_list:
        return {}

    numeric_attrs = [
        "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
        "macro_precision", "macro_recall", "auc_roc", "auc_pr",
        "attack_recall", "benign_recall", "fpr", "fnr",
        "worst_client_f1", "best_client_f1", "client_f1_std", "fairness_gap",
        "train_time_sec", "inference_time_sec", "kernel_time_sec",
    ]

    summary = {}
    for attr in numeric_attrs:
        values = [getattr(m, attr) for m in metrics_list if hasattr(m, attr)]
        if not values:
            continue
        arr = np.array(values, dtype=float)
        n = len(arr)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if n > 1 else 0.0
        # 95% CI using t-distribution approximation
        t_val = 1.96 if n >= 30 else {1: 12.706, 2: 4.303, 3: 3.182,
                                        4: 2.776, 5: 2.571}.get(n - 1, 2.0)
        ci_half = t_val * std / np.sqrt(n) if n > 1 else 0.0
        summary[attr] = {
            "mean": mean,
            "std": std,
            "ci_low": mean - ci_half,
            "ci_high": mean + ci_half,
            "values": arr.tolist(),
        }

    return summary


def save_metrics_to_csv(
    metrics_list: List[ExperimentMetrics],
    output_path: str,
) -> None:
    """Save list of metrics to CSV file."""
    rows = [m.to_flat_dict() for m in metrics_list]
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    log.info(f"  Metrics saved: {output_path}")


def save_summary_to_csv(
    summary: Dict[str, Dict],
    model_name: str,
    output_path: str,
) -> None:
    """Save statistical summary to CSV."""
    rows = []
    for metric, stats in summary.items():
        rows.append({
            "model": model_name,
            "metric": metric,
            "mean": stats["mean"],
            "std": stats["std"],
            "ci_low": stats["ci_low"],
            "ci_high": stats["ci_high"],
        })
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    log.info(f"  Summary saved: {output_path}")


# -----------------------------------------------------------------------------
# 4. Memory Measurement
# -----------------------------------------------------------------------------

def get_memory_mb() -> float:
    """Get current process memory usage in MB."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return float(process.memory_info().rss / 1024 / 1024)
    except ImportError:
        # Fallback
        try:
            import resource
            return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        except Exception:
            return 0.0


# -----------------------------------------------------------------------------
# 5. Fairness Metrics
# -----------------------------------------------------------------------------

def compute_client_fairness_metrics(
    client_f1s: List[float],
) -> Dict[str, float]:
    """
    Compute federated fairness metrics.

    Args:
        client_f1s: List of per-client Macro-F1 scores

    Returns:
        Fairness metrics dict
    """
    if not client_f1s:
        return {}
    arr = np.array(client_f1s)
    return {
        "mean_f1": float(arr.mean()),
        "std_f1": float(arr.std()),
        "min_f1": float(arr.min()),
        "max_f1": float(arr.max()),
        "worst_client_f1": float(arr.min()),
        "best_client_f1": float(arr.max()),
        "fairness_gap": float(arr.max() - arr.min()),
        "jain_fairness_index": float(arr.sum()**2 / (len(arr) * (arr**2).sum() + 1e-10)),
    }
