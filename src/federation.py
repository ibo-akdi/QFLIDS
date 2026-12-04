"""Federated optimization in an approximate quantum-kernel feature space.

A shared calibration subset defines a Nyström map from the fixed fidelity
quantum kernel and is withheld from client partitions. Each client computes
local feature rows and a class-balanced squared-hinge gradient using its local
labels, then uploads only that gradient and approved summaries. The server
aggregates gradients, updates the global coefficient matrix, and broadcasts the
new matrix for the next round. This is a fixed quantum kernel with a federated
linear SVM optimizer; it is not trainable quantum feature-map optimization.

Privacy modes include data locality and clipped client-update Gaussian DP. The
DP implementation uses basic composition across rounds and protects a whole
client update as its privacy unit; it does not claim row-level traffic privacy.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import platform
import random
import secrets
import sys
import tempfile
import time
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr
from sklearn.svm import SVC
from sklearn.metrics import (
    balanced_accuracy_score, confusion_matrix, f1_score,
)

from .quantum_kernel import (
    compute_kernel_matrix, NISQNoiseConfig, N_QUBITS,
)
from .provenance import implementation_fingerprint
from .logger import (
    get_logger, log_round_header, log_round_footer,
    log_client_info,
)

log = get_logger()


def _partition_evaluation_data(
    X: Optional[np.ndarray],
    y: Optional[np.ndarray],
    n_clients: int,
    seed: int,
) -> List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]]:
    """Create deterministic client-local evaluation shards for FL simulation."""
    if X is None or y is None:
        return [(None, None) for _ in range(n_clients)]
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("Evaluation features and labels must be aligned matrices")
    rng = np.random.default_rng(seed)
    rows: List[List[int]] = [[] for _ in range(n_clients)]
    for label in np.unique(y):
        class_rows = np.flatnonzero(y == label)
        rng.shuffle(class_rows)
        for client_id, part in enumerate(np.array_split(class_rows, n_clients)):
            rows[client_id].extend(part.tolist())
    shards = []
    for client_rows in rows:
        rng.shuffle(client_rows)
        indices = np.asarray(client_rows, dtype=int)
        shards.append((X[indices].copy(), y[indices].copy()))
    return shards


def _sum_confusion_matrices(
    reports: List[Dict[str, Any]], n_classes: int
) -> Optional[np.ndarray]:
    matrices = [r.get("confusion_matrix") for r in reports]
    matrices = [np.asarray(m, dtype=np.int64) for m in matrices if m is not None]
    if not matrices:
        return None
    expected_shape = (n_classes, n_classes)
    if any(matrix.shape != expected_shape for matrix in matrices):
        raise ValueError(f"Client confusion matrices must have shape {expected_shape}")
    return np.sum(matrices, axis=0, dtype=np.int64)


def _evaluation_report_wire_roundtrip(report: Dict[str, Any]) -> Dict[str, Any]:
    """Simulate the exact client/server boundary for evaluation summaries."""
    payload = {
        "client_id": int(report["client_id"]),
        "confusion_matrix": report.get("confusion_matrix"),
        "n_examples": int(report.get("n_examples", 0)),
        "hinge_loss": report.get("hinge_loss"),
    }
    encoded = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    received = pickle.loads(encoded)
    received["report_upload_bytes"] = len(encoded)
    return received


def _macro_f1_from_confusion_matrix(matrix: np.ndarray) -> float:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.sum() <= 0:
        return 0.0
    true_positive = np.diag(matrix)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = np.divide(
        true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0
    )
    recall = np.divide(
        true_positive, support, out=np.zeros_like(true_positive), where=support > 0
    )
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros_like(precision), where=(precision + recall) > 0,
    )
    active = (support + predicted) > 0
    return float(f1[active].mean()) if np.any(active) else 0.0


def validation_checkpoint_is_better(
    current_macro_f1: float,
    current_balanced_accuracy: float,
    best_macro_f1: float,
    best_balanced_accuracy: float,
    *,
    tie_break_balanced_accuracy: bool = False,
) -> bool:
    """Compare validation-only checkpoints; exact residual ties keep the earlier round."""
    if current_macro_f1 > best_macro_f1:
        return True
    return bool(
        tie_break_balanced_accuracy
        and current_macro_f1 == best_macro_f1
        and current_balanced_accuracy > best_balanced_accuracy
    )


def persist_validation_checkpoint(path: str, payload: Dict[str, Any]) -> None:
    """Atomically persist a validation-selected state; called only on request.

    Clean runners may provide ``{round}`` in the path to give every improving
    round an immutable destination. A unique same-directory temporary file is
    closed and flushed before the atomic rename, avoiding reuse of a stale
    fixed-name temporary file on Windows.
    """
    round_number = int(payload["round"])
    immutable_round_path = "{round" in path
    round_token = f"{round_number:02d}"
    resolved_path = path.replace("{round:02d}", round_token).replace("{round}", str(round_number))
    if immutable_round_path and resolved_path == path:
        raise ValueError("Unsupported immutable checkpoint round placeholder")
    checkpoint_path = os.path.abspath(resolved_path)
    parent = os.path.dirname(checkpoint_path)
    os.makedirs(parent, exist_ok=True)
    if immutable_round_path and os.path.exists(checkpoint_path):
        raise FileExistsError(f"Refusing to overwrite immutable validation checkpoint: {checkpoint_path}")
    fd, temp_path = tempfile.mkstemp(prefix=f".{os.path.basename(checkpoint_path)}.",
                                     suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        if immutable_round_path:
            # On Windows os.rename fails if the destination exists; on the same
            # filesystem this is an atomic move. Destinations are round-unique.
            os.rename(temp_path, checkpoint_path)
        else:
            # Preserve legacy callers' replace-in-place behavior.
            os.replace(temp_path, checkpoint_path)
    except Exception:
        try:
            os.unlink(temp_path)
        except FileNotFoundError:
            pass
        raise


def analytic_gaussian_delta(epsilon: float, sensitivity: float, sigma: float) -> float:
    """Compute the exact (epsilon, delta) tradeoff for a Gaussian mechanism."""
    if epsilon <= 0 or sensitivity <= 0 or sigma <= 0:
        raise ValueError("epsilon, sensitivity, and sigma must be positive")
    ratio = sigma / sensitivity
    alpha = 0.5 / ratio - epsilon * ratio
    beta = -0.5 / ratio - epsilon * ratio
    log_first = float(log_ndtr(alpha))
    log_second = epsilon + float(log_ndtr(beta))
    if log_second >= log_first:
        return 0.0
    value = np.exp(log_first) * (-np.expm1(log_second - log_first))
    return float(np.clip(value, 0.0, 1.0))


def calibrate_analytic_gaussian_sigma(
    epsilon: float, delta: float, sensitivity: float,
) -> float:
    """Calibrate Gaussian noise using the analytic mechanism, not the eps<=1 bound."""
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    if not np.isfinite(sensitivity) or sensitivity <= 0:
        raise ValueError("sensitivity must be finite and positive")

    def objective(log_ratio: float) -> float:
        ratio = float(np.exp(log_ratio))
        return analytic_gaussian_delta(epsilon, 1.0, ratio) - delta

    log_ratio = brentq(objective, -30.0, 30.0, xtol=1e-13, rtol=1e-13)
    return float(sensitivity * np.exp(log_ratio) * (1.0 + 1e-12))


def clip_joint_client_model_delta(
    coefficient_delta: np.ndarray,
    bias_delta: np.ndarray,
    clip_norm: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """L2-clip the concatenated coefficient and bias update on the client."""
    coefficient_delta = np.asarray(coefficient_delta, dtype=float)
    bias_delta = np.asarray(bias_delta, dtype=float)
    if not np.isfinite(coefficient_delta).all() or not np.isfinite(bias_delta).all():
        raise ValueError("Client model deltas must be finite")
    if not np.isfinite(clip_norm) or clip_norm <= 0:
        raise ValueError("clip_norm must be finite and positive")
    preclip_norm = float(np.linalg.norm(np.concatenate([
        coefficient_delta.ravel(), bias_delta.ravel()
    ])))
    clip_scale = min(1.0, clip_norm / max(preclip_norm, 1e-12))
    clipped_coefficients = coefficient_delta * clip_scale
    clipped_bias = bias_delta * clip_scale
    return clipped_coefficients, clipped_bias, {
        "preclip_norm": preclip_norm,
        "clip_scale": float(clip_scale),
        "postclip_norm": float(np.linalg.norm(np.concatenate([
            clipped_coefficients.ravel(), clipped_bias.ravel()
        ]))),
    }


def privatize_client_model_delta(
    coefficient_delta: np.ndarray,
    bias_delta: np.ndarray,
    *,
    epsilon: float,
    delta: float,
    clip_norm: float,
    rounds: int,
    round_num: int,
    randomness_mode: str,
    seed: Optional[int] = None,
    audit_telemetry: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Jointly clip a client model delta, then add analytic-Gaussian noise.

    Epsilon and delta are total per-client budgets across ``rounds`` and are
    split using basic composition. The returned diagnostic intentionally omits
    the unclipped norm because it is private client-derived metadata.
    """
    coefficient_delta = np.asarray(coefficient_delta, dtype=float)
    bias_delta = np.asarray(bias_delta, dtype=float)
    if not np.isfinite(coefficient_delta).all() or not np.isfinite(bias_delta).all():
        raise ValueError("Client model deltas must be finite")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    if not 0 < delta < 1 or not np.isfinite(delta):
        raise ValueError("delta must be finite and in (0, 1)")
    if not np.isfinite(clip_norm) or clip_norm <= 0:
        raise ValueError("clip_norm must be finite and positive")
    if rounds < 1 or not 1 <= round_num <= rounds:
        raise ValueError("round_num must be within the configured rounds")

    clipped_coefficients, clipped_bias, clip_diagnostics = clip_joint_client_model_delta(
        coefficient_delta, bias_delta, clip_norm
    )

    per_round_epsilon = epsilon / rounds
    per_round_delta = delta / rounds
    sensitivity = 2.0 * clip_norm
    sigma = calibrate_analytic_gaussian_sigma(
        per_round_epsilon, per_round_delta, sensitivity
    )
    if randomness_mode == "simulation":
        if seed is None:
            raise ValueError("simulation DP mode requires an explicit experiment seed")
        rng = np.random.default_rng(seed + 100_003 * round_num)
        coefficient_noise = rng.normal(0.0, sigma, size=clipped_coefficients.shape)
        bias_noise = rng.normal(0.0, sigma, size=clipped_bias.shape)
    elif randomness_mode == "secure":
        # SystemRandom draws from the operating system CSPRNG. Do not seed or
        # persist it; there is intentionally no replay path in secure mode.
        rng = secrets.SystemRandom()
        coefficient_noise = np.fromiter(
            (rng.gauss(0.0, sigma) for _ in range(clipped_coefficients.size)),
            dtype=float, count=clipped_coefficients.size,
        ).reshape(clipped_coefficients.shape)
        bias_noise = np.fromiter(
            (rng.gauss(0.0, sigma) for _ in range(clipped_bias.size)),
            dtype=float, count=clipped_bias.size,
        ).reshape(clipped_bias.shape)
    else:
        raise ValueError("DP randomness_mode must be explicitly 'simulation' or 'secure'")
    noisy_coefficients = clipped_coefficients + coefficient_noise
    noisy_bias = clipped_bias + bias_noise
    # Only simulation mode may retain local research diagnostics. Secure mode
    # returns accounting parameters, never data-dependent norms or RNG state.
    diagnostics: Dict[str, Any] = {
        "randomness_mode": randomness_mode,
        "per_round_epsilon": float(per_round_epsilon),
        "per_round_delta": float(per_round_delta),
        "l2_sensitivity": float(sensitivity),
        "noise_std": float(sigma),
    }
    if randomness_mode == "simulation":
        diagnostics.update(clip_diagnostics)
        diagnostics["clipped_joint_norm"] = float(np.linalg.norm(np.concatenate([
            clipped_coefficients.ravel(), clipped_bias.ravel()
        ])))
        diagnostics["realized_noise_norm"] = float(np.linalg.norm(np.concatenate([
            coefficient_noise.ravel(), bias_noise.ravel()
        ])))
        diagnostics["noise_seed"] = int(seed + 100_003 * round_num)
    if audit_telemetry:
        # Opt-in, in-memory only telemetry for the separately isolated E5
        # supervisor audit. Never retain update/noise vectors or RNG state.
        diagnostics["mechanism_audit"] = {
            **clip_diagnostics,
            "clipping_applied": bool(clip_diagnostics["clip_scale"] < 1.0),
            "realized_noise_norm": float(np.linalg.norm(np.concatenate([
                coefficient_noise.ravel(), bias_noise.ravel()
            ]))),
            "noise_std": float(sigma),
            "phase_order": [
                "local_sgd", "joint_model_delta", "l2_clip",
                "secure_gaussian_addition", "serialize_upload", "uniform_aggregate",
            ],
        }
    return noisy_coefficients, noisy_bias, diagnostics


# -----------------------------------------------------------------------------
# 1. Global State (server-side)
# -----------------------------------------------------------------------------

@dataclass
class GlobalState:
    """
    Federated server global state.

    This is what gets broadcast to clients and updated each round.
    The hash of this state is tracked to verify convergence.
    """
    round_num: int = 0

    # Fixed synthetic/public landmarks define one common Nyström feature space.
    support_vectors: Optional[np.ndarray] = None
    support_labels: Optional[np.ndarray] = None   # calibration labels (metadata)

    # Nyström map and global linear model in the approximate quantum RKHS.
    nystrom_transform: Optional[np.ndarray] = None
    global_coefficients: Optional[np.ndarray] = None
    global_bias: Optional[np.ndarray] = None
    n_classes: int = 0

    # Legacy compatibility field; the current optimizer is global_coefficients.
    global_svm: Optional[SVC] = None

    # Shared calibration kernel; clients do not upload per-example Gram blocks.
    global_gram: Optional[np.ndarray] = None
    global_gram_labels: Optional[np.ndarray] = None
    landmark_source: str = "unknown"
    landmark_seed: int = 0

    # Round history (for convergence tracking)
    round_metrics: List[Dict] = field(default_factory=list)

    def to_hash(self) -> str:
        """Hash learned numeric state, excluding the round counter."""
        digest = hashlib.sha256()
        for value in (self.support_vectors, self.nystrom_transform,
                      self.global_coefficients, self.global_bias):
            if value is None:
                digest.update(b"none")
            else:
                array = np.ascontiguousarray(value)
                digest.update(str(array.shape).encode("ascii"))
                digest.update(array.dtype.str.encode("ascii"))
                digest.update(array.tobytes())
        digest.update(str(self.n_classes).encode("ascii"))
        return digest.hexdigest()[:12]

    def is_initialized(self) -> bool:
        return self.support_vectors is not None


def _serialize_global_model_state(state: GlobalState) -> bytes:
    """Serialize exactly the shared model/map fields sent to every client."""
    payload = {
        "anchors": state.support_vectors,
        "nystrom_transform": state.nystrom_transform,
        "global_coefficients": state.global_coefficients,
        "global_bias": state.global_bias,
        "round_num": int(state.round_num),
        "n_classes": int(state.n_classes),
    }
    return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)


def _deserialize_global_model_state(payload_bytes: bytes) -> GlobalState:
    """Build a client view from the serialized shared state, excluding server data."""
    payload = pickle.loads(payload_bytes)
    return GlobalState(
        round_num=int(payload["round_num"]),
        support_vectors=np.asarray(payload["anchors"], dtype=float),
        nystrom_transform=np.asarray(payload["nystrom_transform"], dtype=float),
        global_coefficients=np.asarray(payload["global_coefficients"], dtype=float),
        global_bias=np.asarray(payload["global_bias"], dtype=float),
        n_classes=int(payload["n_classes"]),
    )


# -----------------------------------------------------------------------------
# 2. Client Contribution (uploaded to server)
# -----------------------------------------------------------------------------

@dataclass
class ClientContribution:
    """
    What a client uploads to the server.

    Raw X_local data is never included. ``gradient`` and ``bias_gradient``
    carry the local model delta; only the sanitized wire representation reaches
    the server aggregation path.
    """
    client_id: int
    n_samples: int                              # number of local samples
    n_classes: int                              # number of local classes
    class_counts: Dict[str, int] = field(default_factory=dict)

    # Legacy optional fields. The current protocol leaves both unset.
    K_cross: Optional[np.ndarray] = None
    y_local: Optional[np.ndarray] = None
    gradient: Optional[np.ndarray] = None      # clipped/noised coefficient delta
    bias_gradient: Optional[np.ndarray] = None  # clipped/noised intercept delta
    local_loss: float = 0.0

    # Local kernel quality score
    kernel_quality: float = 1.0

    # Noise-aware score and diagnostics are sent only when explicitly computed.
    # They are data-dependent summaries and are not a formal privacy mechanism.
    noise_quality: Optional[float] = None
    noise_quality_components: Dict[str, float] = field(default_factory=dict)

    # Local QSVM performance (diagnostic, not used for aggregation)
    local_macro_f1: float = 0.0
    local_balanced_acc: float = 0.0

    # Communication tracking
    upload_bytes: int = 0

    # Noise info (heterogeneous clients)
    noise_config: Optional[Dict] = None

    def to_wire_payload(self, min_class_count_to_share: int = 5) -> Dict[str, Any]:
        """Return only permitted fields, with small locality counts suppressed."""
        if min_class_count_to_share < 1:
            raise ValueError("min_class_count_to_share must be at least 1")
        safe_counts = {
            str(name): int(count)
            for name, count in self.class_counts.items()
            if int(count) >= min_class_count_to_share
        }
        payload = {
            "client_id": int(self.client_id),
            "n_samples": int(self.n_samples),
            "n_classes": int(len(safe_counts)),
            "class_counts": safe_counts,
            "gradient": self.gradient,
            "bias_gradient": self.bias_gradient,
            # Coarsen this diagnostic because it is not covered by update DP.
            "kernel_quality": float(np.round(self.kernel_quality, 2)),
        }
        if self.noise_quality is not None:
            payload["noise_quality"] = float(np.round(self.noise_quality, 6))
            payload["noise_quality_components"] = {
                str(name): float(np.round(value, 6))
                for name, value in self.noise_quality_components.items()
            }
        return payload

    def serialize_for_server(self, min_class_count_to_share: int = 5) -> bytes:
        """Serialize the sanitized message that crosses the simulated boundary."""
        return pickle.dumps(
            self.to_wire_payload(min_class_count_to_share),
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    @classmethod
    def from_wire_payload(
        cls, payload: Dict[str, Any], upload_bytes: int = 0
    ) -> "ClientContribution":
        """Reconstruct the server-side object from an actual wire payload."""
        if not isinstance(payload, dict):
            raise TypeError("Client wire payload must be a dictionary")
        required = {
            "client_id", "n_samples", "n_classes", "class_counts",
            "gradient", "bias_gradient", "kernel_quality",
        }
        missing = required - set(payload)
        if missing:
            raise ValueError(f"Client wire payload is missing fields: {sorted(missing)}")
        return cls(
            client_id=int(payload["client_id"]),
            n_samples=int(payload["n_samples"]),
            n_classes=int(payload["n_classes"]),
            class_counts={str(k): int(v) for k, v in payload["class_counts"].items()},
            gradient=(None if payload["gradient"] is None
                      else np.asarray(payload["gradient"], dtype=float)),
            bias_gradient=(None if payload["bias_gradient"] is None
                           else np.asarray(payload["bias_gradient"], dtype=float)),
            kernel_quality=float(payload["kernel_quality"]),
            noise_quality=(None if payload.get("noise_quality") is None
                           else float(payload["noise_quality"])),
            noise_quality_components={
                str(k): float(v)
                for k, v in payload.get("noise_quality_components", {}).items()
            },
            upload_bytes=int(upload_bytes),
        )

    def compute_upload_bytes(self, min_class_count_to_share: int = 5) -> int:
        """Measure the exact sanitized serialized payload size."""
        self.upload_bytes = len(self.serialize_for_server(min_class_count_to_share))
        return self.upload_bytes


# -----------------------------------------------------------------------------
# 3. Privacy: Differential Privacy on Kernel Values
# -----------------------------------------------------------------------------

def apply_dp_noise(
    K_cross: np.ndarray,
    epsilon: float,
    delta: float,
    clip_norm: float = 1.0,
    sensitivity: Optional[float] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """
    Legacy Gaussian mechanism helper for a kernel block.

    The active federation path applies DP to clipped client gradients instead.
    This helper clips each row before noise and should not be used as the
    project's privacy accountant.

    Gaussian mechanism: noise σ = sensitivity · √(2·ln(1.25/δ)) / ε

    Args:
        K_cross: Kernel values [N_local, N_sv]
        epsilon: Privacy budget (smaller = more private)
        delta: Failure probability
        clip_norm: L2 sensitivity clipping bound
        sensitivity: Global L2 sensitivity of kernel values

    Returns:
        K_noisy: Noisy kernel matrix
        noise_std: Actual noise standard deviation
    """
    if epsilon == float("inf") or epsilon <= 0:
        return K_cross.copy(), 0.0
    if clip_norm <= 0 or not 0 < delta < 1:
        raise ValueError("clip_norm must be positive and delta must be in (0,1)")

    row_norms = np.linalg.norm(K_cross, axis=1, keepdims=True)
    clipped = K_cross * np.minimum(1.0, clip_norm / np.maximum(row_norms, 1e-12))
    sensitivity = float(sensitivity if sensitivity is not None else 2.0 * clip_norm)
    sigma = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / epsilon

    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, size=clipped.shape)

    # Clip kernel values to valid range after adding noise
    K_noisy = np.clip(clipped + noise, 0.0, 1.0)

    log.privacy(f"  DP noise: ε={epsilon}, δ={delta}, σ={sigma:.4f}")
    return K_noisy, float(sigma)


def _squared_hinge_gradient(
    features: np.ndarray,
    labels: np.ndarray,
    coefficients: np.ndarray,
    bias: Optional[np.ndarray] = None,
    multiclass_strategy: str = "crammer_singer",
    class_weighting: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return squared-hinge gradients; optionally balance locally present classes."""
    if features.ndim != 2 or coefficients.ndim != 2:
        raise ValueError("features and coefficients must be matrices")
    if len(features) != len(labels) or not len(labels):
        raise ValueError("A local update requires matching non-empty features and labels")
    if features.shape[1] != coefficients.shape[0]:
        raise ValueError("Local kernel features do not match the global model dimension")
    if np.any(labels < 0) or np.any(labels >= coefficients.shape[1]):
        raise ValueError("Encoded label is outside the global class range")

    n_rows = len(labels)
    present, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if class_weighting:
        class_weights = n_rows / (len(present) * counts[inverse])
        class_weights = class_weights / max(float(class_weights.mean()), 1e-12)
    else:
        class_weights = np.ones(n_rows, dtype=float)

    strategy = str(multiclass_strategy).lower()
    if strategy not in {"crammer_singer", "one_vs_rest"}:
        raise ValueError(f"Unsupported multiclass strategy: {multiclass_strategy}")
    intercept = (np.zeros(coefficients.shape[1], dtype=float) if bias is None
                 else np.asarray(bias, dtype=float))
    if intercept.shape != (coefficients.shape[1],):
        raise ValueError("bias must have one value per class")
    scores = features @ coefficients + intercept[None, :]

    if strategy == "crammer_singer":
        correct = scores[np.arange(n_rows), labels]
        margins = np.maximum(0.0, 1.0 + scores - correct[:, None])
        margins[np.arange(n_rows), labels] = 0.0
        weighted_margins = margins * class_weights[:, None]
        score_gradient = weighted_margins
        score_gradient[np.arange(n_rows), labels] = -weighted_margins.sum(axis=1)
        loss = float(0.5 * np.sum(margins ** 2 * class_weights[:, None]) / n_rows)
    else:
        targets = -np.ones_like(scores)
        targets[np.arange(n_rows), labels] = 1.0
        margins = np.maximum(0.0, 1.0 - targets * scores)
        score_gradient = -targets * margins * class_weights[:, None]
        loss = float(0.5 * np.sum(margins ** 2 * class_weights[:, None]) / n_rows)

    gradient = features.T @ score_gradient / n_rows
    bias_gradient = score_gradient.sum(axis=0) / n_rows
    return gradient, bias_gradient, loss


# -----------------------------------------------------------------------------
# 4. Federated Client
# -----------------------------------------------------------------------------

class FedQKSVMClient:
    """
    Federated Quantum Kernel SVM Client.

    Local features and labels stay on the client. Each round computes a local
    gradient from the current global state; only the update and approved
    summary fields are serialized.
    """

    def __init__(
        self,
        client_id: int,
        X_local_enc: np.ndarray,
        y_local: np.ndarray,
        n_qubits: int = N_QUBITS,
        C: float = 5.0,
        kernel_subsample: int = 60,
        noise_cfg: Optional[NISQNoiseConfig] = None,
        privacy_mode: str = "locality",  # "none"|"locality"|"dp"
        dp_epsilon: float = float("inf"),
        dp_delta: float = 1e-5,
        dp_clip_norm: float = 1.0,
        dp_rounds: int = 1,
        dp_randomness_mode: Optional[str] = None,
        class_names: Optional[List[str]] = None,
        seed: int = 42,
        optimizer: str = "sgd",
        local_epochs: int = 1,
        learning_rate: float = 0.1,
        regularization: float = 0.2,
        multiclass_strategy: str = "crammer_singer",
        min_class_count_to_share: int = 5,
        X_validation_local: Optional[np.ndarray] = None,
        y_validation_local: Optional[np.ndarray] = None,
        X_test_local: Optional[np.ndarray] = None,
        y_test_local: Optional[np.ndarray] = None,
        proximal_mu: float = 0.0,
        measure_noise_quality: bool = False,
        mechanism_audit_enabled: bool = False,
    ) -> None:
        """
        Args:
            client_id: Unique client identifier
            X_local_enc: PREPROCESSED local features [N, n_qubits]
                         (uses GLOBAL preprocessor — same space for all clients)
            y_local: Local labels [N]
            n_qubits: Qubit count
            C: SVM regularization
            kernel_subsample: Max samples for kernel computation (O(N²) limit)
            noise_cfg: NISQ noise (None = noiseless)
            privacy_mode: Privacy level
            dp_epsilon, dp_delta: DP parameters (used if privacy_mode="dp")
            class_names: Class name list
            seed: Random seed
        """
        self.client_id = client_id
        self.X_local_enc = X_local_enc
        self.y_local = y_local
        self.n_qubits = n_qubits
        self.C = C
        self.kernel_subsample = kernel_subsample
        self.noise_cfg = noise_cfg
        self.privacy_mode = privacy_mode
        self.dp_epsilon = dp_epsilon
        self.dp_delta = dp_delta
        self.dp_clip_norm = dp_clip_norm
        self.dp_rounds = max(int(dp_rounds), 1)
        self.dp_randomness_mode = dp_randomness_mode
        if privacy_mode == "dp" and dp_randomness_mode not in {"simulation", "secure"}:
            raise ValueError("DP requires explicit dp_randomness_mode='simulation' or 'secure'")
        self.optimizer = str(optimizer).lower()
        self.local_epochs = int(local_epochs)
        self.learning_rate = float(learning_rate)
        self.regularization = float(regularization)
        self.proximal_mu = float(proximal_mu)
        self.measure_noise_quality = bool(measure_noise_quality)
        self.mechanism_audit_enabled = bool(mechanism_audit_enabled)
        self.multiclass_strategy = str(multiclass_strategy).lower()
        self.min_class_count_to_share = int(min_class_count_to_share)
        if self.optimizer != "sgd":
            raise ValueError("Only optimizer='sgd' is currently supported")
        if (self.local_epochs < 1 or self.learning_rate <= 0
                or self.regularization < 0 or not np.isfinite(self.proximal_mu)
                or self.proximal_mu < 0):
            raise ValueError("Invalid local optimizer configuration")
        if self.multiclass_strategy not in {"crammer_singer", "one_vs_rest"}:
            raise ValueError("multiclass_strategy must be crammer_singer or one_vs_rest")
        if self.min_class_count_to_share < 1:
            raise ValueError("min_class_count_to_share must be at least 1")
        self.class_names = class_names or [str(i) for i in np.unique(y_local)]
        self.seed = seed
        self.X_validation_local = X_validation_local
        self.y_validation_local = y_validation_local
        self.X_test_local = X_test_local
        self.y_test_local = y_test_local
        self._evaluation_feature_cache: Dict[str, Tuple[str, np.ndarray]] = {}

        # Subsampled working set (for kernel computation)
        self._idx_sub = self._get_subsample_idx()
        self.X_sub = X_local_enc[self._idx_sub]
        self.y_sub = y_local[self._idx_sub]

        # Local model (trained on local data, for local eval only)
        self.local_svm: Optional[SVC] = None
        self.K_local: Optional[np.ndarray] = None
        self.K_clean_reference: Optional[np.ndarray] = None
        self._cached_feature_map_key: Optional[str] = None
        self._cached_phi_local: Optional[np.ndarray] = None
        self._last_optimizer_steps = 0
        self._last_local_kernel_time_sec = 0.0
        self._last_nystrom_kernel_time_sec = 0.0
        self._last_nystrom_transform_time_sec = 0.0

        # Communication tracking
        self.total_upload_bytes = 0
        self.total_download_bytes = 0

        # Log init
        class_dist = {self.class_names[c]: int((y_local == c).sum())
                      for c in np.unique(y_local)}
        if privacy_mode == "dp":
            log.federation(
                f"  Client {client_id} init: DP mode, noise={noise_cfg is not None}"
            )
        else:
            log.federation(f"  Client {client_id} init: N={len(X_local_enc)}, "
                           f"sub={len(self._idx_sub)}, noise={noise_cfg is not None}, "
                           f"priv={privacy_mode}")

    def _get_subsample_idx(self) -> np.ndarray:
        """Return a seeded, class-covering stratified kernel working set."""
        n = len(self.X_local_enc)
        if self.kernel_subsample < 1:
            raise ValueError("kernel_subsample must be at least 1")
        if n <= self.kernel_subsample:
            return np.arange(n)

        rng = np.random.default_rng(self.seed + self.client_id * 1000)
        classes = np.unique(self.y_local)
        if self.kernel_subsample < len(classes):
            raise ValueError(
                f"kernel_subsample={self.kernel_subsample} is smaller than the "
                f"{len(classes)} classes present on client {self.client_id}; "
                "increase the budget to preserve class coverage"
            )

        class_rows = [np.flatnonzero(self.y_local == c) for c in classes]
        # Reserve one row for every locally present class before allocating the
        # remaining budget. Extras follow remaining class capacities, with a
        # seeded randomized tie-break for reproducible largest-remainder quotas.
        quotas = np.ones(len(classes), dtype=int)
        capacity = np.asarray([len(rows) - 1 for rows in class_rows], dtype=int)
        remaining = self.kernel_subsample - len(classes)
        while remaining:
            available = np.flatnonzero(capacity > 0)
            if not len(available):
                break
            ideal = remaining * capacity[available] / capacity[available].sum()
            base = np.minimum(np.floor(ideal).astype(int), capacity[available])
            if base.sum():
                quotas[available] += base
                capacity[available] -= base
                remaining -= int(base.sum())
                if remaining == 0:
                    break
            # At most one extra per available class in this remainder pass.
            candidates = np.flatnonzero(capacity > 0)
            fractions = ideal - np.floor(ideal)
            order = rng.permutation(len(available))
            tie_rank = np.empty(len(available), dtype=int)
            tie_rank[order] = np.arange(len(available))
            ranked = sorted(
                (i for i, cls_idx in enumerate(available) if capacity[cls_idx] > 0),
                key=lambda i: (-fractions[i], tie_rank[i]),
            )
            added = 0
            for i in ranked:
                cls_idx = available[i]
                quotas[cls_idx] += 1
                capacity[cls_idx] -= 1
                remaining -= 1
                added += 1
                if remaining == 0:
                    break
            if added == 0 and not base.sum():
                raise RuntimeError("Unable to allocate the stratified kernel subsample")

        selected = []
        for rows, quota in zip(class_rows, quotas):
            selected.extend(rng.choice(rows, size=int(quota), replace=False).tolist())
        selected = np.asarray(selected, dtype=int)
        rng.shuffle(selected)
        if len(selected) != self.kernel_subsample:
            raise RuntimeError(
                f"Stratified sampler produced {len(selected)} rows; "
                f"expected {self.kernel_subsample}"
            )
        return selected

    def local_round(
        self,
        global_state: GlobalState,
        round_num: int,
        X_val_enc: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> ClientContribution:
        """
        Execute one federated round on the client.

        Steps:
        1. Compute the local quantum kernel and shared Nyström features.
        2. Compute a local gradient using the received global coefficients.
        3. Clip and add Gaussian noise in DP mode.
        4. Package the gradient and approved summary (NO private X rows).

        Args:
            global_state: Server global state received from server
            round_num: Current round number
            X_val_enc, y_val: Optional local validation set

        Returns:
            ClientContribution to upload
        """
        t0 = time.time()
        log.federation(f"\n  [Client {self.client_id}] Round {round_num} starting...")

        if global_state.support_vectors is None or global_state.nystrom_transform is None:
            raise RuntimeError("Server must broadcast a fitted shared kernel map")
        if global_state.global_coefficients is None or global_state.global_bias is None:
            raise RuntimeError("Server must broadcast initialized model coefficients")

        # -- Step 1: Local Quantum Kernel --
        if self.K_local is None or round_num == 1:
            if self.privacy_mode == "dp":
                log.quantum("    Computing private local kernel...")
            else:
                log.quantum(
                    f"    Computing local kernel ({len(self.X_sub)}×{len(self.X_sub)})..."
                )
            self.K_local, k_time = compute_kernel_matrix(
                self.X_sub, noise_cfg=self.noise_cfg,
                show_progress=False, desc=f"C{self.client_id}-local",
            )
            self._last_local_kernel_time_sec = float(k_time)
        else:
            k_time = 0.0  # cached
            self._last_local_kernel_time_sec = 0.0

        # -- Step 2: Local quantum kernel features and gradient --
        anchors = global_state.support_vectors
        if self.privacy_mode == "dp":
            log.quantum("    Computing private kernel map...")
        else:
            log.quantum(
                f"    Computing kernel map ({len(self.X_sub)}×{len(anchors)})..."
            )
        map_digest = hashlib.sha256()
        for array in (anchors, global_state.nystrom_transform):
            contiguous = np.ascontiguousarray(array)
            map_digest.update(str(contiguous.shape).encode("ascii"))
            map_digest.update(contiguous.dtype.str.encode("ascii"))
            map_digest.update(contiguous.tobytes())
        feature_map_key = map_digest.hexdigest()
        if (self._cached_phi_local is not None
                and self._cached_feature_map_key == feature_map_key):
            # The map is fixed across rounds. Reuse local features, then
            # recompute gradients against the newly broadcast coefficients.
            Phi_local = self._cached_phi_local
            self._last_nystrom_kernel_time_sec = 0.0
            self._last_nystrom_transform_time_sec = 0.0
            log.quantum("    Reusing cached local Nyström features")
        else:
            K_cross, nystrom_kernel_time = compute_kernel_matrix(
                self.X_sub, anchors, noise_cfg=self.noise_cfg,
                show_progress=False, desc=f"C{self.client_id}-nystrom",
            )
            self._last_nystrom_kernel_time_sec = float(nystrom_kernel_time)
            transform_start = time.perf_counter()
            Phi_local = K_cross @ global_state.nystrom_transform
            self._last_nystrom_transform_time_sec = time.perf_counter() - transform_start
            self._cached_feature_map_key = feature_map_key
            self._cached_phi_local = Phi_local
        self._last_features = Phi_local
        self._last_labels = self.y_sub.copy()
        self.gradient_subsample_class_counts = {
            name: int(np.sum(self.y_sub == class_id))
            for class_id, name in enumerate(self.class_names)
        }
        initial_coefficients = global_state.global_coefficients.copy()
        initial_bias = global_state.global_bias.copy()
        local_coefficients = initial_coefficients.copy()
        local_bias = initial_bias.copy()
        epoch_losses = []
        epoch_gradient_norms = []
        self._last_optimizer_steps = 0
        for _ in range(self.local_epochs):
            gradient, bias_gradient, local_loss = _squared_hinge_gradient(
                Phi_local, self.y_sub, local_coefficients, local_bias,
                self.multiclass_strategy,
            )
            if self.proximal_mu:
                gradient, bias_gradient, proximal_penalty = _proximal_gradient(
                    gradient, bias_gradient, local_coefficients, local_bias,
                    initial_coefficients, initial_bias, self.proximal_mu,
                )
                local_loss += proximal_penalty
            epoch_gradient_norms.append(float(np.linalg.norm(
                np.concatenate([gradient.ravel(), bias_gradient.ravel()])
            )))
            local_coefficients -= self.learning_rate * (
                gradient + self.regularization * local_coefficients
            )
            local_bias -= self.learning_rate * bias_gradient
            epoch_losses.append(local_loss)
            self._last_optimizer_steps += 1
        self._last_epoch_losses = list(epoch_losses)
        self._last_epoch_gradient_norms = list(epoch_gradient_norms)
        # A client returns a model delta relative to the broadcast W_t, b_t.
        gradient = local_coefficients - initial_coefficients
        bias_gradient = local_bias - initial_bias
        local_loss = float(np.mean(epoch_losses))
        current_predictions = np.argmax(
            Phi_local @ initial_coefficients + initial_bias[None, :], axis=1
        )
        local_macro_f1 = float(f1_score(
            self.y_sub, current_predictions, average="macro", zero_division=0
        ))
        local_bal_acc = float(balanced_accuracy_score(self.y_sub, current_predictions))

        # DP protects the joint (W,b) model delta. Basic composition splits
        # the total budget across all configured client updates/rounds.
        if self.privacy_mode == "dp":
            gradient, bias_gradient, dp_diagnostics = privatize_client_model_delta(
                gradient, bias_gradient,
                epsilon=self.dp_epsilon,
                delta=self.dp_delta,
                clip_norm=self.dp_clip_norm,
                rounds=self.dp_rounds,
                round_num=round_num,
                randomness_mode=self.dp_randomness_mode,
                seed=self.seed if self.dp_randomness_mode == "simulation" else None,
                audit_telemetry=self.mechanism_audit_enabled,
            )
            self._last_dp_diagnostics = dp_diagnostics
            round_epsilon = dp_diagnostics["per_round_epsilon"]
            round_delta = dp_diagnostics["per_round_delta"]
            sigma = dp_diagnostics["noise_std"]
            log.privacy(
                f"    Client-update DP: total ε={self.dp_epsilon:g}, "
                f"δ={self.dp_delta:g}; per-round ε={round_epsilon:.4g}, "
                f"δ={round_delta:.4g}, σ={sigma:.4g}"
            )

        elif self.privacy_mode == "clip":
            gradient, bias_gradient, clip_diagnostics = clip_joint_client_model_delta(
                gradient, bias_gradient, self.dp_clip_norm
            )
            self._last_dp_diagnostics = clip_diagnostics

        # -- Step 4: Kernel quality score --
        kernel_quality = self._compute_kernel_quality(self.K_local)
        noise_quality = None
        noise_quality_components: Dict[str, float] = {}
        if self.measure_noise_quality and self.privacy_mode != "dp":
            noise_is_active = bool(
                self.noise_cfg is not None and any((
                    self.noise_cfg.p_depolarizing > 0,
                    self.noise_cfg.p_phase_damping > 0,
                    self.noise_cfg.p_amplitude_damping > 0,
                    self.noise_cfg.p_readout_error > 0,
                    self.noise_cfg.n_shots > 0,
                ))
            )
            if self.K_clean_reference is None:
                if noise_is_active:
                    self.K_clean_reference, _ = compute_kernel_matrix(
                        self.X_sub, noise_cfg=None, show_progress=False,
                        desc=f"C{self.client_id}-clean-quality-reference",
                    )
                else:
                    self.K_clean_reference = np.asarray(self.K_local, dtype=float).copy()
            noise_quality, noise_quality_components = self._compute_noise_quality(
                self.K_local,
                self.K_clean_reference,
                n_shots=(int(self.noise_cfg.n_shots)
                         if self.noise_cfg is not None else 0),
            )

        # -- Step 5: Build non-private class distribution summary --
        class_dist = {
            name: int((self.y_local == i).sum())
            for i, name in enumerate(self.class_names)
        }

        # DP messages exclude sample counts, class histograms, local scores,
        # and quality metadata; those values would bypass the update mechanism.
        if self.privacy_mode == "dp":
            class_dist = {}
            n_samples_for_wire = 0
            n_classes_for_wire = 0
            quality_for_wire = 1.0
            noise_quality_for_wire = None
            noise_quality_components_for_wire = {}
            local_f1_for_wire = 0.0
            local_bal_acc_for_wire = 0.0
            local_loss_for_wire = 0.0
        else:
            n_samples_for_wire = len(self.y_local)
            n_classes_for_wire = len(np.unique(self.y_local))
            quality_for_wire = kernel_quality
            noise_quality_for_wire = noise_quality
            noise_quality_components_for_wire = noise_quality_components
            local_f1_for_wire = local_macro_f1
            local_bal_acc_for_wire = local_bal_acc
            local_loss_for_wire = local_loss

        # -- Step 6: Package only the model update and approved summaries --
        contrib = ClientContribution(
            client_id=self.client_id,
            n_samples=n_samples_for_wire,
            n_classes=n_classes_for_wire,
            class_counts=class_dist,
            K_cross=None,
            y_local=None,
            gradient=gradient,
            bias_gradient=bias_gradient,
            local_loss=local_loss_for_wire,
            kernel_quality=quality_for_wire,
            noise_quality=noise_quality_for_wire,
            noise_quality_components=noise_quality_components_for_wire,
            local_macro_f1=local_f1_for_wire,
            local_balanced_acc=local_bal_acc_for_wire,
            noise_config=(self.noise_cfg.to_dict()
                          if self.noise_cfg and self.privacy_mode != "dp" else None),
        )
        upload_bytes = contrib.compute_upload_bytes(self.min_class_count_to_share)
        self.total_upload_bytes += upload_bytes

        round_time = time.time() - t0
        if self.privacy_mode == "dp":
            log.federation(
                f"    [Client {self.client_id}] private update uploaded "
                f"({upload_bytes/1024:.2f}KB, time={round_time:.1f}s)"
            )
        else:
            log.federation(
                f"    [Client {self.client_id}] local_F1={local_macro_f1:.4f}, "
                f"kq={kernel_quality:.4f}, upload={upload_bytes/1024:.2f}KB, "
                f"time={round_time:.1f}s"
            )

        return contrib

    def evaluate_broadcast_model(self, global_state: GlobalState) -> Dict[str, float]:
        """Evaluate the just-broadcast global model locally without exporting rows."""
        if not hasattr(self, "_last_features"):
            raise RuntimeError("Client must complete a local round before evaluation")
        prediction = np.argmax(
            self._last_features @ global_state.global_coefficients
            + global_state.global_bias[None, :], axis=1
        )
        return {
            "client_id": self.client_id,
            "macro_f1": float(f1_score(
                self._last_labels, prediction, average="macro", zero_division=0
            )),
            "balanced_accuracy": float(balanced_accuracy_score(
                self._last_labels, prediction
            )),
        }

    def evaluate_local_split(
        self, global_state: GlobalState, split: str
    ) -> Dict[str, Any]:
        """Evaluate a broadcast model on client-held rows and return counts only."""
        if split == "validation":
            X_eval, y_eval = self.X_validation_local, self.y_validation_local
        elif split == "test":
            X_eval, y_eval = self.X_test_local, self.y_test_local
        else:
            raise ValueError(f"Unknown local evaluation split: {split}")
        if X_eval is None or y_eval is None or len(y_eval) == 0:
            return {"client_id": self.client_id, "confusion_matrix": None, "kernel_time_sec": 0.0,
                    "kernel_evaluations": 0, "inference_time_sec": 0.0,
                    "n_examples": 0, "hinge_loss": None}

        feature_map_digest = hashlib.sha256()
        for array in (global_state.support_vectors, global_state.nystrom_transform):
            values = np.ascontiguousarray(array)
            feature_map_digest.update(str(values.shape).encode("ascii"))
            feature_map_digest.update(values.dtype.str.encode("ascii"))
            feature_map_digest.update(values.tobytes())
        key = feature_map_digest.hexdigest()
        cached = self._evaluation_feature_cache.get(split)
        if cached is not None and cached[0] == key:
            features = cached[1]
            kernel_time = 0.0
            inference_start = time.time()
        else:
            kernel_start = time.time()
            kernel, kernel_time = compute_kernel_matrix(
                X_eval, global_state.support_vectors,
                noise_cfg=self.noise_cfg, show_progress=False,
                desc=f"C{self.client_id}-{split}-kernel",
            )
            features = kernel @ global_state.nystrom_transform
            self._evaluation_feature_cache[split] = (key, features)
            inference_start = time.time()

        scores = features @ global_state.global_coefficients + global_state.global_bias[None, :]
        predictions = np.argmax(scores, axis=1)
        _, _, hinge_loss = _squared_hinge_gradient(
            features, y_eval, global_state.global_coefficients,
            global_state.global_bias, self.multiclass_strategy,
        )
        inference_time = time.time() - inference_start
        matrix = confusion_matrix(
            y_eval, predictions, labels=np.arange(len(self.class_names))
        )
        return {
            "client_id": self.client_id,
            "confusion_matrix": matrix,
            "kernel_time_sec": float(kernel_time),
            "kernel_evaluations": int(len(y_eval) * len(global_state.support_vectors)),
            "inference_time_sec": float(inference_time),
            "n_examples": int(len(y_eval)),
            "hinge_loss": float(hinge_loss),
        }

    def _compute_kernel_quality(self, K: np.ndarray) -> float:
        """
        Compute a legacy structural kernel-quality heuristic in [0, 1].

        The score uses diagonal/off-diagonal spread and a PSD-related ratio.
        It does not compare noisy and clean kernels and therefore is not itself
        a measured noise-distortion score. New noise-aware strategies use
        _compute_noise_quality instead.

        Returns:
            quality score: 1.0 = perfect, 0.0 = degraded
        """
        if K is None or K.size == 0:
            return 0.0
        if K.ndim != 2 or K.shape[0] < 2 or K.shape[1] < 2:
            # A singleton Gram matrix has no off-diagonal spread estimate.
            # Treat its quality as the minimum signal instead of NaN.
            return 0.0

        try:
            # Off-diagonal spread (higher = more discriminative)
            diag = np.diag(K)
            off_diag = K[~np.eye(K.shape[0], dtype=bool)]
            spread = float(diag.mean() - off_diag.mean())  # want this high

            # Eigenvalue condition (PSD quality)
            K_sym = (K + K.T) / 2
            eigvals = np.linalg.eigvalsh(K_sym)
            psd_ratio = float(eigvals[eigvals > 0].sum() /
                               (eigvals.sum() + 1e-10 + abs(eigvals.min())))

            # Combine: quality ∝ spread × psd_ratio
            quality = np.clip((spread + 0.1) * psd_ratio, 0.0, 1.0)
            return float(quality) if np.isfinite(quality) else 0.0
        except Exception:
            return 0.5  # fallback

    @staticmethod
    def _compute_noise_quality(
        K_noisy: np.ndarray,
        K_clean: np.ndarray,
        n_shots: int = 0,
    ) -> Tuple[float, Dict[str, float]]:
        """Score a measured kernel against a clean, same-row reference.

        The score is a heuristic for aggregation ablations, not a privacy
        guarantee or a calibrated hardware-quality estimate. It combines
        relative Frobenius distortion, negative spectral mass, symmetry error,
        and (when finite shots are used) the Bernoulli standard error of the
        measured all-zero probability.
        """
        noisy = np.asarray(K_noisy, dtype=float)
        clean = np.asarray(K_clean, dtype=float)
        if (noisy.ndim != 2 or clean.shape != noisy.shape or noisy.size == 0
                or not np.isfinite(noisy).all() or not np.isfinite(clean).all()):
            raise ValueError("Noise-quality kernels must be finite, non-empty, and shape matched")
        if n_shots < 0:
            raise ValueError("n_shots must be non-negative")

        eps = np.finfo(float).eps
        relative_distortion = float(
            np.linalg.norm(noisy - clean, ord="fro") /
            max(float(np.linalg.norm(clean, ord="fro")), eps)
        )
        denom = max(float(np.linalg.norm(noisy, ord="fro")), eps)
        symmetry_error = float(np.linalg.norm(noisy - noisy.T, ord="fro") / denom)
        symmetric = (noisy + noisy.T) * 0.5
        eigenvalues = np.linalg.eigvalsh(symmetric)
        negative_mass = float(np.abs(eigenvalues[eigenvalues < 0]).sum())
        total_spectral_mass = max(float(np.abs(eigenvalues).sum()), eps)
        psd_violation = float(np.clip(negative_mass / total_spectral_mass, 0.0, 1.0))

        if n_shots:
            probabilities = np.clip(noisy, 0.0, 1.0)
            shot_standard_error = float(np.mean(
                np.sqrt(probabilities * (1.0 - probabilities) / n_shots)
            ))
        else:
            shot_standard_error = 0.0

        distortion_factor = float(np.exp(-min(relative_distortion, 50.0)))
        psd_factor = float(np.exp(-5.0 * psd_violation))
        symmetry_factor = float(np.exp(-5.0 * symmetry_error))
        shot_factor = float(np.exp(-4.0 * shot_standard_error))
        score = float(np.clip(
            distortion_factor * psd_factor * symmetry_factor * shot_factor,
            0.0, 1.0,
        ))
        components = {
            "relative_frobenius_distortion": relative_distortion,
            "psd_violation_ratio": psd_violation,
            "symmetry_error_ratio": symmetry_error,
            "mean_shot_standard_error": shot_standard_error,
            "distortion_factor": distortion_factor,
            "psd_factor": psd_factor,
            "symmetry_factor": symmetry_factor,
            "shot_factor": shot_factor,
            "noise_quality": score,
        }
        return score, components


# -----------------------------------------------------------------------------
# 5. Aggregation Strategies
# -----------------------------------------------------------------------------

def compute_aggregation_weights(
    contributions: List[ClientContribution],
    strategy: str,
    class_weight_exp: float = 0.5,
    noise_weight_exp: float = 0.5,
    total_class_count: Optional[int] = None,
) -> np.ndarray:
    """
    Compute per-client aggregation weights.

    Strategies:
      "fed_sample":     w_k ∝ n_k
      "fed_class":      w_k ∝ n_k × coverage_k^α
      "fed_class_noise": w_k ∝ n_k × coverage_k^α × quality_k^β
      "fed_noise":      w_k ∝ n_k × noise_quality_k^β
      "fed_class_noise_aware": w_k ∝ n_k × coverage_k^α × noise_quality_k^β
      "uniform":        w_k = 1/K
      "coordinate_median": coordinate-wise median update (K >= 3)

    Args:
        contributions: List of client contributions
        strategy: Aggregation strategy name
        class_weight_exp: α exponent for class coverage
        noise_weight_exp: β exponent for kernel quality

    Returns:
        weights: Normalized weight array [K]
    """
    K = len(contributions)
    n_samples = np.array([c.n_samples for c in contributions], dtype=float)

    # Total classes across all clients
    all_classes = set()
    for c in contributions:
        all_classes.update(c.class_counts.keys())
    n_total_classes = max(
        int(total_class_count) if total_class_count is not None else len(all_classes),
        1,
    )

    # Class coverage: fraction of total classes present in client
    class_coverage = np.array([
        c.n_classes / n_total_classes for c in contributions
    ], dtype=float)

    # Kernel quality scores
    kernel_quality = np.array([c.kernel_quality for c in contributions], dtype=float)
    kernel_quality = np.nan_to_num(
        kernel_quality, nan=0.01, posinf=1.0, neginf=0.01
    )
    kernel_quality = np.clip(kernel_quality, 0.01, 1.0)  # numerical stability
    noise_quality = np.asarray([
        np.nan if c.noise_quality is None else c.noise_quality
        for c in contributions
    ], dtype=float)

    sample_component = n_samples / max(float(n_samples.sum()), 1.0)
    class_component = np.ones(K, dtype=float)
    quality_component = np.ones(K, dtype=float)

    # Compute raw weights
    if strategy == "fed_sample":
        raw_weights = n_samples

    elif strategy == "uniform":
        raw_weights = np.ones(K, dtype=float)

    elif strategy == "coordinate_median":
        if K < 3:
            raise ValueError("coordinate_median requires at least 3 client updates")
        raw_weights = np.ones(K, dtype=float)

    elif strategy == "fed_class":
        class_component = class_coverage ** class_weight_exp
        raw_weights = n_samples * class_component

    elif strategy == "fed_class_noise":
        class_component = class_coverage ** class_weight_exp
        quality_component = kernel_quality ** noise_weight_exp
        raw_weights = n_samples * class_component * quality_component

    elif strategy in {"fed_noise", "fed_class_noise_aware"}:
        if not np.isfinite(noise_quality).all():
            raise ValueError(
                f"{strategy} requires finite per-client noise_quality diagnostics"
            )
        noise_quality = np.clip(noise_quality, 0.0, 1.0)
        quality_component = noise_quality ** noise_weight_exp
        if strategy == "fed_class_noise_aware":
            class_component = class_coverage ** class_weight_exp
        raw_weights = n_samples * class_component * quality_component
    else:
        raise ValueError(f"Unknown aggregation strategy: {strategy}")

    # Normalize
    if not np.isfinite(raw_weights).all():
        log.warning(
            "  Non-finite aggregation components; replacing invalid weights with zero."
        )
        raw_weights = np.nan_to_num(
            raw_weights, nan=0.0, posinf=0.0, neginf=0.0
        )
    total = float(raw_weights.sum())
    if not np.isfinite(total) or total < 1e-10:
        log.warning("  All aggregation weights are near-zero! Using uniform weights.")
        weights = np.ones(K) / K
    else:
        weights = raw_weights / total

    # Log per-client weights
    for i, (c, w) in enumerate(zip(contributions, weights)):
        quality_value = (
            float(noise_quality[i])
            if strategy in {"fed_noise", "fed_class_noise_aware"}
            else float(kernel_quality[i])
        )
        quality_label = (
            "noise_quality" if strategy in {"fed_noise", "fed_class_noise_aware"}
            else "kernel_quality"
        )
        weight_label = (
            "nominal_median_participation_weight"
            if strategy == "coordinate_median" else "final_aggregation_weight"
        )
        log.federation(
            f"    Client {c.client_id}: sample_weight={sample_component[i]:.4f}, "
            f"class_weight={class_component[i]:.4f}, "
            f"{quality_label}={quality_value:.4f}, "
            f"quality_component={quality_component[i]:.4f}, "
            f"{weight_label}={w:.4f}"
        )

    return weights


def _bounded_weighted_gradient(
    gradients: List[np.ndarray], weights: np.ndarray, max_norm: float = 1e6,
) -> Tuple[np.ndarray, float]:
    """Build a finite weighted gradient and cap only extreme numerical outliers."""
    if not gradients or max_norm <= 0:
        raise ValueError("Gradients and a positive max_norm are required")
    if any(not np.isfinite(gradient).all() for gradient in gradients):
        raise ValueError("Cannot aggregate non-finite client gradients")

    largest_component = max(float(np.max(np.abs(gradient))) for gradient in gradients)
    if largest_component == 0.0:
        return np.zeros_like(gradients[0]), 0.0

    scaled = np.zeros_like(gradients[0], dtype=float)
    for weight, gradient in zip(weights, gradients):
        scaled += float(weight) * (gradient / largest_component)
    scaled_norm = float(np.linalg.norm(scaled))
    if not np.isfinite(scaled_norm):
        raise FloatingPointError("Scaled aggregate gradient is non-finite")
    if scaled_norm == 0.0:
        return np.zeros_like(gradients[0]), 0.0

    # Compare in scaled space so neither the norm nor the weighted sum needs to
    # represent potentially overflowing intermediate values.
    if largest_component > max_norm / scaled_norm:
        bounded = scaled * (max_norm / scaled_norm)
        original_norm = largest_component * scaled_norm
        return bounded, original_norm
    return scaled * largest_component, largest_component * scaled_norm


def _coordinate_median_update(updates: List[np.ndarray]) -> np.ndarray:
    """Coordinate-wise median for exploratory robust aggregation.

    Requires at least three finite, same-shaped client updates. This is an
    aggregation rule, not a Byzantine-resilience guarantee for a small
    federation.
    """
    if len(updates) < 3:
        raise ValueError("coordinate_median requires at least 3 client updates")
    shape = updates[0].shape
    if any(value.shape != shape for value in updates):
        raise ValueError("coordinate_median updates must have identical shapes")
    if any(not np.isfinite(value).all() for value in updates):
        raise ValueError("coordinate_median cannot aggregate non-finite updates")
    return np.median(np.stack(updates, axis=0), axis=0)


def _proximal_gradient(
    gradient: np.ndarray,
    bias_gradient: np.ndarray,
    local_coefficients: np.ndarray,
    local_bias: np.ndarray,
    reference_coefficients: np.ndarray,
    reference_bias: np.ndarray,
    proximal_mu: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Add FedProx's gradient for mu/2 * ||theta - theta_global||^2."""
    if not np.isfinite(proximal_mu) or proximal_mu < 0:
        raise ValueError("proximal_mu must be finite and non-negative")
    delta_w = local_coefficients - reference_coefficients
    delta_b = local_bias - reference_bias
    return (
        gradient + proximal_mu * delta_w,
        bias_gradient + proximal_mu * delta_b,
        0.5 * proximal_mu * float(np.sum(delta_w ** 2) + np.sum(delta_b ** 2)),
    )


# -----------------------------------------------------------------------------
# 6. Federation Server
# -----------------------------------------------------------------------------

class FedQKSVMServer:
    """
    Federated Quantum Kernel SVM Server.

    Maintains global state and aggregates client contributions.
    Optimizes one global model in the shared Nyström quantum-kernel space.
    State hashes cover learned coefficients and the kernel map, not the round.
    """

    def __init__(
        self,
        n_clients: int,
        n_qubits: int = N_QUBITS,
        C: float = 5.0,
        aggregation: str = "fed_class_noise",
        class_weight_exp: float = 0.5,
        noise_weight_exp: float = 0.5,
        max_sv: int = 50,        # max support vectors to broadcast
        nystrom_ridge: float = 1e-6,
        nystrom_eigenvalue_relative_tolerance: float = 1e-8,
        nystrom_eigenvalue_absolute_tolerance: float = 1e-10,
        seed: int = 42,
    ) -> None:
        """
        Args:
            n_clients: Total number of clients
            n_qubits: Qubit count
            C: SVM C parameter
            aggregation: Aggregation strategy
            class_weight_exp, noise_weight_exp: Aggregation hyperparameters
            max_sv: Maximum number of support vectors to broadcast (limits communication)
            seed: Random seed
        """
        self.n_clients = n_clients
        self.n_qubits = n_qubits
        self.C = C
        self.aggregation = aggregation
        self.class_weight_exp = class_weight_exp
        self.noise_weight_exp = noise_weight_exp
        self.max_sv = max_sv
        self.nystrom_ridge = float(nystrom_ridge)
        self.nystrom_eigenvalue_relative_tolerance = float(
            nystrom_eigenvalue_relative_tolerance
        )
        self.nystrom_eigenvalue_absolute_tolerance = float(
            nystrom_eigenvalue_absolute_tolerance
        )
        if self.nystrom_ridge < 0:
            raise ValueError("nystrom_ridge must be non-negative")
        if (self.nystrom_eigenvalue_relative_tolerance < 0
                or self.nystrom_eigenvalue_absolute_tolerance < 0):
            raise ValueError("Nyström eigenvalue tolerances must be non-negative")
        self.seed = seed

        self.global_state = GlobalState()
        self.cumulative_upload_bytes = 0
        self.cumulative_download_bytes = 0
        self.round_logs: List[Dict] = []
        self._validation_features: Optional[np.ndarray] = None

    def initialize(
        self,
        X_train_enc: Optional[np.ndarray],
        y_train: Optional[np.ndarray],
        n_init: int = 30,
        n_classes: Optional[int] = None,
        landmark_source: str = "synthetic",
        X_calibration_enc: Optional[np.ndarray] = None,
        angle_min: float = 0.0,
        angle_max: float = np.pi,
    ) -> GlobalState:
        """
        Initialize a shared Nyström map from synthetic, public, or held-out points.

        Args:
            X_train_enc, y_train: Used only for the explicitly named legacy
                ``train_holdout`` source.
            n_init: Retained for compatibility with earlier callers.
            landmark_source: ``synthetic``, ``public_calibration``, or
                ``train_holdout``. Production defaults are selected by the
                experiment runner; private train rows are never the default.
            X_calibration_enc: Shared, consented/public calibration features.
            angle_min, angle_max: Domain for synthetic quantum inputs.

        Returns:
            Initialized GlobalState
        """
        log.federation("[Server] Initializing shared quantum-kernel feature map...")
        rng = np.random.default_rng(self.seed)
        source = str(landmark_source).lower()
        n_landmarks = max(int(self.max_sv), 1)
        anchor_labels = None
        if source == "synthetic":
            if not np.isfinite([angle_min, angle_max]).all() or angle_min >= angle_max:
                raise ValueError("Synthetic landmark bounds must be finite and increasing")
            anchors = rng.uniform(
                float(angle_min), float(angle_max),
                size=(n_landmarks, self.n_qubits),
            )
        elif source == "public_calibration":
            if X_calibration_enc is None:
                raise ValueError(
                    "public_calibration landmark source requires X_calibration_enc"
                )
            calibration = np.asarray(X_calibration_enc, dtype=float)
            if (calibration.ndim != 2 or calibration.shape[1] != self.n_qubits
                    or len(calibration) == 0 or not np.isfinite(calibration).all()):
                raise ValueError("Public calibration landmarks have invalid shape or values")
            take = min(n_landmarks, len(calibration))
            selected = rng.choice(len(calibration), size=take, replace=False)
            anchors = calibration[selected].copy()
        elif source == "train_holdout":
            if (X_train_enc is None or y_train is None
                    or len(X_train_enc) != len(y_train) or not len(y_train)):
                raise ValueError("train_holdout requires aligned non-empty training data")
            classes = np.unique(y_train)
            class_counts = {int(c): int(np.sum(y_train == c)) for c in classes}
            max_calibration_rows = sum(max(count - 1, 0) for count in class_counts.values())
            if max_calibration_rows < 1:
                raise ValueError(
                    "Cannot build a shared calibration set while preserving one private "
                    "training row per class"
                )
            n_landmarks = min(n_landmarks, max_calibration_rows)
            quotas = {int(c): n_landmarks // len(classes) for c in classes}
            for c in classes[:n_landmarks % len(classes)]:
                quotas[int(c)] += 1
            anchor_idx = []
            for c in classes:
                c_idx = np.flatnonzero(y_train == c)
                n_take = min(quotas[int(c)], max(len(c_idx) - 1, 0))
                if n_take:
                    anchor_idx.extend(rng.choice(c_idx, n_take, replace=False).tolist())
            selected = set(anchor_idx)
            fill_candidates = []
            for c in classes:
                c_idx = np.flatnonzero(y_train == c)
                available = np.asarray([i for i in c_idx if i not in selected], dtype=int)
                capacity = max(len(available) - 1, 0)
                if capacity:
                    fill_candidates.extend(
                        rng.choice(available, capacity, replace=False).tolist()
                    )
            n_to_fill = n_landmarks - len(anchor_idx)
            if n_to_fill:
                if len(fill_candidates) < n_to_fill:
                    raise RuntimeError(
                        "Unable to fill calibration set without consuming a class"
                    )
                anchor_idx.extend(
                    rng.choice(fill_candidates, n_to_fill, replace=False).tolist()
                )
            anchor_idx = np.asarray(anchor_idx, dtype=int)
            rng.shuffle(anchor_idx)
            anchors = np.asarray(X_train_enc[anchor_idx], dtype=float)
            anchor_labels = np.asarray(y_train)[anchor_idx].copy()
        else:
            raise ValueError(
                "landmark_source must be synthetic, public_calibration, or train_holdout"
            )

        anchor_kernel, _ = compute_kernel_matrix(
            anchors, show_progress=False, desc="Server-calibration-kernel"
        )
        anchor_kernel = (anchor_kernel + anchor_kernel.T) * 0.5
        eigvals, eigvecs = np.linalg.eigh(anchor_kernel)
        threshold = max(
            float(eigvals.max()) * self.nystrom_eigenvalue_relative_tolerance,
            self.nystrom_eigenvalue_absolute_tolerance,
        )
        keep = eigvals > threshold
        if not np.any(keep):
            raise ValueError("Calibration kernel has no positive eigenvalues")
        transform = eigvecs[:, keep] / np.sqrt(
            eigvals[keep] + self.nystrom_ridge
        )[None, :]

        self.global_state.support_vectors = anchors
        self.global_state.support_labels = anchor_labels
        self.global_state.nystrom_transform = transform
        inferred_classes = int(np.max(y_train)) + 1 if y_train is not None and len(y_train) else 0
        self.global_state.n_classes = max(inferred_classes, int(n_classes or 0))
        if self.global_state.n_classes < 2:
            raise ValueError("Federated classification requires at least two classes")
        self.global_state.global_coefficients = np.zeros(
            (transform.shape[1], self.global_state.n_classes), dtype=float
        )
        self.global_state.global_bias = np.zeros(
            self.global_state.n_classes, dtype=float
        )
        self.global_state.global_gram = anchor_kernel
        self.global_state.global_gram_labels = anchor_labels
        self.global_state.landmark_source = source
        self.global_state.landmark_seed = self.seed
        self.global_state.round_num = 0

        log.federation(
            f"  Shared {source} landmarks: {len(anchors)}; "
            f"Nyström rank: {transform.shape[1]}; classes: {self.global_state.n_classes}"
        )
        return self.global_state

    def aggregate(
        self,
        contributions: List[ClientContribution],
        round_num: int,
    ) -> Tuple[GlobalState, Dict]:
        """
        Aggregate client contributions and update global state.

        Steps:
        1. Normalize sample/class/kernel-quality aggregation components.
        2. Aggregate client gradients in the shared Nyström feature space.
        3. Apply the regularized optimizer update to global coefficients.
            4. Record global state and communication metrics. Validation rows
               remain on clients and are summarized after this update.

        Args:
            contributions: List of client uploads
            round_num: Current round number

        Returns:
            Updated GlobalState, round metrics dict
        """
        hash_before = self.global_state.to_hash()
        t0 = time.time()
        if not contributions:
            raise ValueError("At least one client update is required per round")
        if self.aggregation == "coordinate_median" and len(contributions) < 3:
            raise ValueError("coordinate_median requires at least 3 client updates")

        log.federation(f"\n[Server] Round {round_num}: aggregating {len(contributions)} updates")
        weights = compute_aggregation_weights(
            contributions,
            strategy=self.aggregation,
            class_weight_exp=self.class_weight_exp,
            noise_weight_exp=self.noise_weight_exp,
            total_class_count=self.global_state.n_classes,
        )

        expected_shape = self.global_state.global_coefficients.shape
        n_classes = expected_shape[1]
        deltas = []
        for contrib in contributions:
            if contrib.gradient is None or contrib.gradient.shape != expected_shape:
                raise ValueError(
                    f"Client {contrib.client_id} sent an invalid coefficient-delta shape"
                )
            if (contrib.bias_gradient is None
                    or contrib.bias_gradient.shape != (n_classes,)):
                raise ValueError(
                    f"Client {contrib.client_id} sent an invalid bias-delta shape"
                )
            if (not np.isfinite(contrib.gradient).all()
                    or not np.isfinite(contrib.bias_gradient).all()):
                raise ValueError(f"Client {contrib.client_id} sent NaN/Inf model deltas")
            deltas.append(np.vstack([contrib.gradient, contrib.bias_gradient[None, :]]))

        if self.aggregation == "coordinate_median":
            aggregated_delta = _coordinate_median_update(deltas)
        else:
            aggregated_delta = sum(w * delta for w, delta in zip(weights, deltas))
        current = self.global_state.global_coefficients
        current_bias = self.global_state.global_bias
        updated = current + aggregated_delta[:-1]
        updated_bias = current_bias + aggregated_delta[-1]
        optimizer_fallback = False
        if not np.isfinite(updated).all() or not np.isfinite(updated_bias).all():
            # A highly non-IID partition can yield a finite but enormous
            # squared-hinge update in the ill-conditioned tail of a Nystr\u00f6m
            # map. Keep ordinary rounds bit-for-bit unchanged; only when the
            # proposed state is non-finite, rebuild and cap the aggregate in
            # scaled space, then back off the step until it is representable.
            if self.aggregation == "coordinate_median":
                median_delta = _coordinate_median_update(deltas)
                aggregated_delta, reported_norm = _bounded_weighted_gradient(
                    [median_delta], np.ones(1), max_norm=1e6
                )
            else:
                aggregated_delta, reported_norm = _bounded_weighted_gradient(
                    deltas, weights, max_norm=1e6
                )
            optimizer_fallback = True
            updated = current + aggregated_delta[:-1]
            updated_bias = current_bias + aggregated_delta[-1]
            if not np.isfinite(updated).all() or not np.isfinite(updated_bias).all():
                raise FloatingPointError(
                    "Global optimizer remained non-finite after bounded model-delta fallback"
                )
            log.warning(
                "  Non-finite optimizer proposal recovered with bounded aggregate "
                f"model delta (original norm={reported_norm:.3g}); inspect this round."
            )
        self.global_state.global_coefficients = updated
        self.global_state.global_bias = updated_bias
        self.global_state.round_num = round_num

        hash_after = self.global_state.to_hash()
        state_changed = hash_before != hash_after

        global_val_f1 = 0.0

        # These are client-side training diagnostics, not global test metrics.
        client_f1s = [c.local_macro_f1 for c in contributions]
        client_f1_std = float(np.std(client_f1s)) if len(client_f1s) > 1 else 0.0
        worst_f1 = float(min(client_f1s)) if client_f1s else 0.0
        best_f1 = float(max(client_f1s)) if client_f1s else 0.0
        weighted_local_train_f1 = float(np.dot(weights, client_f1s)) if client_f1s else 0.0

        # Count exactly the objects sent on the wire in both directions.
        total_upload = sum(c.upload_bytes for c in contributions)
        self.cumulative_upload_bytes += total_upload
        broadcast = {
            "anchors": self.global_state.support_vectors,
            "nystrom_transform": self.global_state.nystrom_transform,
            "global_coefficients": self.global_state.global_coefficients,
            "global_bias": self.global_state.global_bias,
            "round_num": round_num,
        }
        serialized_broadcast_bytes = len(pickle.dumps(broadcast))
        total_download = serialized_broadcast_bytes * len(contributions)
        self.cumulative_download_bytes += total_download
        round_time = time.time() - t0

        metrics = {
            "round": round_num,
            "weighted_client_train_macro_f1": weighted_local_train_f1,
            "global_val_macro_f1": global_val_f1,
            "worst_client_f1": worst_f1,
            "best_client_f1": best_f1,
            "client_f1_std": client_f1_std,
            "fairness_gap": best_f1 - worst_f1,
            "n_global_sv": len(self.global_state.support_vectors),
            "nystrom_rank": int(expected_shape[0]),
            "n_global_samples": int(sum(c.n_samples for c in contributions)),
            "state_changed": state_changed,
            "optimizer_numerical_fallback": optimizer_fallback,
            "hash_before": hash_before,
            "hash_after": hash_after,
            "model_delta_norm": float(np.linalg.norm(aggregated_delta)),
            "round_upload_bytes": total_upload,
            "round_download_bytes": total_download,
            "cumulative_upload_bytes": self.cumulative_upload_bytes,
            "cumulative_download_bytes": self.cumulative_download_bytes,
            "total_comm_bytes": self.cumulative_upload_bytes + self.cumulative_download_bytes,
            "round_time_sec": round_time,
            "aggregation_weights": weights.tolist(),
            "aggregation_rule": (
                "coordinate_wise_median; nominal uniform client weights are not scalar median coefficients"
                if self.aggregation == "coordinate_median" else "weighted_mean"
            ),
            "client_update_norms": [
                float(np.linalg.norm(np.vstack([c.gradient, c.bias_gradient[None, :]])))
                for c in contributions
            ],
            "global_coefficient_norm": float(np.linalg.norm(updated)),
            "global_bias_norm": float(np.linalg.norm(updated_bias)),
            "global_validation_loss": None,
        }
        # Backend quality can inform aggregation and is useful for the
        # heterogeneous-noise audit. DP-mode contributions intentionally omit
        # this client metadata, so do not reintroduce it in round outputs.
        if not all(c.n_samples == 0 and c.n_classes == 0 and not c.class_counts
                   for c in contributions):
            metrics["client_kernel_quality"] = [
                float(c.kernel_quality) for c in contributions
            ]
        if all(c.noise_quality is not None for c in contributions):
            metrics["client_noise_quality"] = [
                float(c.noise_quality) for c in contributions
            ]
            metrics["client_noise_quality_components"] = [
                dict(c.noise_quality_components) for c in contributions
            ]
        self.global_state.round_metrics.append(metrics)
        self.round_logs.append(metrics)

        if not state_changed:
            log.warning(
                f"WARNING: Global federated state did not change in round {round_num}. "
                f"Hash: {hash_before} -> {hash_after}"
            )
        log.metric(
            f"  Round {round_num}: model update complete, "
            f"||Δ(W,b)||={np.linalg.norm(aggregated_delta):.5f}, "
            f"state_changed={state_changed}"
        )
        return self.global_state, metrics

    def record_local_evaluation(
        self,
        metrics: Dict,
        split: str,
        global_confusion: Optional[np.ndarray],
        report_upload_bytes: int,
        global_loss: Optional[float] = None,
    ) -> Dict:
        """Record aggregate evaluation counts/loss and serialized payload size."""
        self.cumulative_upload_bytes += int(report_upload_bytes)
        metrics[f"{split}_report_upload_bytes"] = int(report_upload_bytes)
        metrics["round_upload_bytes"] = int(
            metrics.get("round_upload_bytes", 0) + report_upload_bytes
        )
        metrics["cumulative_upload_bytes"] = int(self.cumulative_upload_bytes)
        metrics["total_comm_bytes"] = int(
            self.cumulative_upload_bytes + self.cumulative_download_bytes
        )
        if global_confusion is not None:
            metrics[f"global_{split}_confusion_matrix"] = np.asarray(
                global_confusion, dtype=int
            ).tolist()
            if split == "validation":
                metrics["global_val_macro_f1"] = _macro_f1_from_confusion_matrix(
                    global_confusion
                )
                cm = np.asarray(global_confusion, dtype=np.int64)
                support = cm.sum(axis=1)
                recall = np.divide(
                    np.diag(cm), support, out=np.zeros_like(support, dtype=float),
                    where=support > 0,
                )
                metrics["global_val_balanced_accuracy"] = (
                    float(recall[support > 0].mean()) if np.any(support > 0) else 0.0
                )
        if global_loss is not None:
            metrics[f"global_{split}_loss"] = float(global_loss)
        return metrics

    def record_client_scores(
        self, metrics: Dict, scores: List[Dict[str, float]]
    ) -> Dict:
        """Record scalar on-client evaluation after the new state is broadcast."""
        if not scores:
            return metrics
        values = np.asarray([item["macro_f1"] for item in scores], dtype=float)
        weights = np.asarray(metrics["aggregation_weights"], dtype=float)
        metrics["client_f1s"] = values.tolist()
        metrics["worst_client_f1"] = float(values.min())
        metrics["best_client_f1"] = float(values.max())
        metrics["client_f1_std"] = float(values.std())
        metrics["fairness_gap"] = float(values.max() - values.min())
        metrics["weighted_client_train_macro_f1"] = float(np.dot(weights, values))

        # This is a second, scalar-only uplink. Include its serialized size in
        # the measured round communication rather than silently omitting it.
        score_payloads = [
            {"client_id": item["client_id"], "macro_f1": item["macro_f1"],
             "balanced_accuracy": item["balanced_accuracy"]}
            for item in scores
        ]
        score_bytes = sum(
            len(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
            for payload in score_payloads
        )
        metrics["client_metric_upload_bytes"] = score_bytes
        metrics["round_upload_bytes"] += score_bytes
        self.cumulative_upload_bytes += score_bytes
        metrics["cumulative_upload_bytes"] = self.cumulative_upload_bytes
        metrics["total_comm_bytes"] = (
            self.cumulative_upload_bytes + self.cumulative_download_bytes
        )
        return metrics

    def get_global_model_info(self) -> Dict:
        """Return summary of the global model."""
        if self.global_state.global_coefficients is None:
            return {"status": "not_trained"}
        return {
            "model_type": "federated_nystrom_quantum_kernel_svm",
            "landmark_source": self.global_state.landmark_source,
            "landmark_seed": int(self.global_state.landmark_seed),
            "n_support_vectors": int(len(self.global_state.support_vectors)),
            "nystrom_rank": int(self.global_state.global_coefficients.shape[0]),
            "coefficient_norm": float(np.linalg.norm(self.global_state.global_coefficients)),
            "bias_norm": float(np.linalg.norm(self.global_state.global_bias)),
            "n_rounds_trained": self.global_state.round_num,
            "aggregation": self.aggregation,
            "n_global_sv_broadcast": (len(self.global_state.support_vectors)
                                       if self.global_state.support_vectors is not None else 0),
        }


# -----------------------------------------------------------------------------
# 7. Full Federated Experiment Runner
# -----------------------------------------------------------------------------

def _withhold_calibration_rows(
    client_datasets: List[Tuple[np.ndarray, np.ndarray]],
    anchors: np.ndarray,
    anchor_labels: np.ndarray,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], int]:
    """Remove shared calibration examples from client training partitions."""
    pending: Dict[bytes, int] = {}
    for row, label in zip(anchors, anchor_labels):
        key = hashlib.sha256(
            np.ascontiguousarray(row).tobytes() + np.asarray(label).tobytes()
        ).digest()
        pending[key] = pending.get(key, 0) + 1

    filtered = []
    removed = 0
    for X_client, y_client in client_datasets:
        keep = np.ones(len(y_client), dtype=bool)
        for i, (row, label) in enumerate(zip(X_client, y_client)):
            key = hashlib.sha256(
                np.ascontiguousarray(row).tobytes() + np.asarray(label).tobytes()
            ).digest()
            if pending.get(key, 0):
                keep[i] = False
                pending[key] -= 1
                removed += 1
        filtered.append((X_client[keep], y_client[keep]))
    return filtered, removed


def _rebalance_empty_clients(
    client_datasets: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Dict[str, int]]]:
    """Move one private row from a donor so calibration cannot empty a client."""
    adjusted = [(np.asarray(X).copy(), np.asarray(y).copy()) for X, y in client_datasets]
    rebalances: List[Dict[str, int]] = []
    for empty_client, (_, y_empty) in enumerate(adjusted):
        if len(y_empty):
            continue
        donors = [k for k, (_, y) in enumerate(adjusted) if k != empty_client and len(y) > 1]
        if not donors:
            raise ValueError(
                "Calibration holdout emptied a client and no donor has a spare private row"
            )
        donor = max(donors, key=lambda k: len(adjusted[k][1]))
        X_donor, y_donor = adjusted[donor]
        X_empty, y_empty = adjusted[empty_client]
        adjusted[donor] = (X_donor[:-1], y_donor[:-1])
        adjusted[empty_client] = (
            np.concatenate([X_empty, X_donor[-1:]], axis=0),
            np.concatenate([y_empty, y_donor[-1:]], axis=0),
        )
        rebalances.append({"from_client": donor, "to_client": empty_client})
    return adjusted, rebalances

def validate_participation_schedule(
    n_clients: int, n_rounds: int, schedule: Optional[List[List[int]]]
) -> List[List[int]]:
    """Validate and normalize a deterministic round-to-client schedule."""
    if schedule is None:
        return [list(range(n_clients)) for _ in range(n_rounds)]
    if len(schedule) != n_rounds:
        raise ValueError("participation_schedule must contain one client list per round")
    normalized = []
    for round_clients in schedule:
        selected = [int(client_id) for client_id in round_clients]
        if not selected or len(selected) != len(set(selected)):
            raise ValueError("Each round must select unique, non-empty client ids")
        if any(client_id < 0 or client_id >= n_clients for client_id in selected):
            raise ValueError("participation_schedule contains an invalid client id")
        normalized.append(selected)
    return normalized


def validate_client_epoch_budgets(
    n_clients: int, epochs_by_client: Optional[List[int]], default_epochs: int
) -> Optional[List[int]]:
    """Validate optional per-client local epoch budgets."""
    if epochs_by_client is None:
        if int(default_epochs) < 1:
            raise ValueError("local_epochs must be positive")
        return None
    normalized = [int(value) for value in epochs_by_client]
    if len(normalized) != n_clients or any(value < 1 for value in normalized):
        raise ValueError("local_epochs_by_client must have one positive epoch budget per client")
    return normalized


def run_federated_experiment(
    client_datasets: List[Tuple[np.ndarray, np.ndarray]],
    X_train_enc: np.ndarray,
    y_train: np.ndarray,
    X_val_enc: np.ndarray,
    y_val: np.ndarray,
    X_test_enc: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    n_rounds: int = 5,
    C: float = 5.0,
    n_qubits: int = N_QUBITS,
    aggregation: str = "fed_class_noise",
    class_weight_exp: float = 0.5,
    noise_weight_exp: float = 0.5,
    noise_configs: Optional[List[Optional[NISQNoiseConfig]]] = None,
    privacy_mode: str = "locality",
    dp_epsilon: float = float("inf"),
    dp_delta: float = 1e-5,
    dp_clip_norm: float = 1.0,
    dp_randomness_mode: Optional[str] = None,
    kernel_subsample: int = 60,
    max_sv: Optional[int] = 40,
    seed: int = 42,
    results_dir: str = "results/federated",
    checkpoint_every: int = 2,
    optimizer: str = "sgd",
    local_epochs: int = 1,
    learning_rate: float = 0.1,
    regularization: Optional[float] = None,
    multiclass_strategy: str = "crammer_singer",
    nystrom_ridge: float = 1e-6,
    nystrom_eigenvalue_relative_tolerance: float = 1e-8,
    nystrom_eigenvalue_absolute_tolerance: float = 1e-10,
    min_class_count_to_share: int = 5,
    federated_config: Optional[Any] = None,
    resume_from: Optional[str] = None,
    landmark_source: str = "synthetic",
    X_calibration_enc: Optional[np.ndarray] = None,
    angle_min: float = 0.0,
    angle_max: float = np.pi,
    proximal_mu: float = 0.0,
    local_epochs_by_client: Optional[List[int]] = None,
    participation_schedule: Optional[List[List[int]]] = None,
    select_best_validation_checkpoint: bool = False,
    validation_tiebreak_balanced_accuracy: bool = False,
    best_checkpoint_path: Optional[str] = None,
    checkpoint_context: Optional[Dict[str, Any]] = None,
) -> Dict:
    """
    Run complete federated quantum kernel experiment.

    Args:
        client_datasets: List of (X_enc_k, y_k) per client
        X_train_enc, y_train: Retained for provenance and the explicitly
            selected legacy ``train_holdout`` landmark source.
        X_val_enc, y_val, X_test_enc, y_test: Simulation inputs that are
            deterministically sharded into client-local evaluation sets before
            the server is initialized. The server receives only aggregate counts.
        class_names: Class name list
        n_rounds: Number of federation rounds
        C: SVM C parameter
        n_qubits: Qubit count
        aggregation: Aggregation strategy
        class_weight_exp, noise_weight_exp: Aggregation hyperparameters
        noise_configs: Per-client noise configs (None = uniform clean)
        privacy_mode: Privacy mode for clients
        dp_epsilon, dp_delta: DP parameters
        dp_clip_norm: L2 clipping norm for client updates in DP mode
        kernel_subsample: Per-client kernel subsample
        max_sv: Max support vectors to broadcast
        seed: Random seed
        results_dir: Output directory
        checkpoint_every: Save checkpoint every N rounds
        resume_from: Optional checkpoint path; configuration and dataset must match
        landmark_source: synthetic (default), public_calibration, or train_holdout
        X_calibration_enc: shared public/consented calibration features when used

    Returns:
        experiment_results dict
    """
    os.makedirs(results_dir, exist_ok=True)
    if federated_config is not None:
        optimizer = str(federated_config.optimizer)
        local_epochs = int(federated_config.local_epochs)
        learning_rate = float(federated_config.learning_rate)
        regularization = float(federated_config.regularization)
        proximal_mu = float(getattr(federated_config, "proximal_mu", 0.0))
        multiclass_strategy = str(federated_config.multiclass_strategy)
        nystrom_ridge = float(federated_config.nystrom_ridge)
        nystrom_eigenvalue_relative_tolerance = float(
            federated_config.nystrom_eigenvalue_relative_tolerance
        )
        nystrom_eigenvalue_absolute_tolerance = float(
            federated_config.nystrom_eigenvalue_absolute_tolerance
        )
        min_class_count_to_share = int(federated_config.min_class_count_to_share)
    n_clients = len(client_datasets)
    if n_clients < 1 or n_rounds < 1:
        raise ValueError("Federation requires at least one client and one round")
    if privacy_mode not in {"none", "locality", "dp"}:
        raise ValueError(f"Unknown privacy mode: {privacy_mode}")
    if privacy_mode == "dp" and aggregation in {
        "fed_noise", "fed_class_noise_aware"
    }:
        raise ValueError(
            "Noise-aware aggregation metadata is outside the current DP transcript; "
            "use a separately protected quality mechanism before combining it with DP"
        )
    if privacy_mode == "dp" and (
        not np.isfinite(dp_epsilon) or dp_epsilon <= 0 or
        not 0 < dp_delta < 1 or dp_clip_norm <= 0
    ):
        raise ValueError("DP mode requires finite epsilon > 0, delta in (0,1), clip norm > 0")
    if privacy_mode == "dp" and dp_randomness_mode not in {"simulation", "secure"}:
        raise ValueError("DP requires explicit dp_randomness_mode='simulation' or 'secure'")
    if privacy_mode == "dp" and dp_randomness_mode == "secure":
        if aggregation != "uniform":
            raise ValueError(
                "Secure DP currently requires uniform aggregation so aggregation weights "
                "do not depend on private client counts or class support"
            )
        if checkpoint_every > 0 or resume_from:
            raise ValueError(
                "Secure DP mode forbids checkpoints/resume because they may persist "
                "unprotected validation diagnostics or complicate budget composition"
            )
    if optimizer.lower() != "sgd":
        raise ValueError("Only optimizer='sgd' is currently supported")
    if local_epochs < 1 or learning_rate <= 0:
        raise ValueError("local_epochs and learning_rate must be positive")
    local_epochs_by_client = validate_client_epoch_budgets(
        n_clients, local_epochs_by_client, local_epochs
    )
    participation_schedule = validate_participation_schedule(
        n_clients, n_rounds, participation_schedule
    )
    if regularization is None:
        regularization = 1.0 / max(float(C), 1e-12)
    if regularization < 0:
        raise ValueError("regularization must be non-negative")
    if not np.isfinite(proximal_mu) or proximal_mu < 0:
        raise ValueError("proximal_mu must be finite and non-negative")
    if multiclass_strategy not in {"crammer_singer", "one_vs_rest"}:
        raise ValueError("multiclass_strategy must be crammer_singer or one_vs_rest")
    if min_class_count_to_share < 1:
        raise ValueError("min_class_count_to_share must be at least 1")
    if landmark_source not in {"synthetic", "public_calibration", "train_holdout"}:
        raise ValueError("Unknown landmark_source")
    if landmark_source == "train_holdout" and privacy_mode != "none":
        raise ValueError(
            "train_holdout landmarks expose shared training rows; select privacy_mode=none "
            "for this explicit diagnostic source"
        )
    validation_clients = _partition_evaluation_data(
        X_val_enc, y_val, n_clients, seed + 71
    )
    test_clients = _partition_evaluation_data(
        X_test_enc, y_test, n_clients, seed + 97
    )
    fingerprint_hash = hashlib.sha256()
    fingerprint_arrays = [
        X_train_enc, y_train, X_val_enc, y_val, X_test_enc, y_test,
        X_calibration_enc,
    ]
    for X_client, y_client in client_datasets:
        fingerprint_arrays.extend([X_client, y_client])
    for values in fingerprint_arrays:
        if values is None:
            fingerprint_hash.update(b"none")
            continue
        array = np.ascontiguousarray(values)
        fingerprint_hash.update(str(array.shape).encode("ascii"))
        fingerprint_hash.update(array.dtype.str.encode("ascii"))
        fingerprint_hash.update(array.tobytes())
    dataset_fingerprint = fingerprint_hash.hexdigest()
    checkpoint_config = {
        "n_clients": n_clients,
        "n_rounds": n_rounds,
        "n_qubits": n_qubits,
        "class_names": list(class_names),
        "C": C,
        "aggregation": aggregation,
        "noise_quality_definition": (
            "exp(-relative_frobenius_distortion) * exp(-5*psd_violation) * "
            "exp(-5*symmetry_error) * exp(-4*mean_binomial_shot_standard_error)"
            if aggregation in {"fed_noise", "fed_class_noise_aware"} else None
        ),
        "class_weight_exp": class_weight_exp,
        "noise_weight_exp": noise_weight_exp,
        "optimizer": optimizer,
        "local_epochs": int(local_epochs),
        "local_epochs_by_client": local_epochs_by_client,
        "participation_schedule": participation_schedule,
        "learning_rate": float(learning_rate),
        "regularization": float(regularization),
        "proximal_mu": float(proximal_mu),
        "multiclass_strategy": multiclass_strategy,
        "kernel_subsample": kernel_subsample,
        "max_sv": max_sv,
        "landmark_source": landmark_source,
        "nystrom_ridge": float(nystrom_ridge),
        "nystrom_eigenvalue_relative_tolerance": float(
            nystrom_eigenvalue_relative_tolerance
        ),
        "nystrom_eigenvalue_absolute_tolerance": float(
            nystrom_eigenvalue_absolute_tolerance
        ),
        "min_class_count_to_share": int(min_class_count_to_share),
        "angle_min": float(angle_min),
        "angle_max": float(angle_max),
        "nonfinite_update_fallback_max_gradient_norm": 1e6,
        "seed": seed,
        "privacy_mode": privacy_mode,
        "dp_randomness_mode": dp_randomness_mode if privacy_mode == "dp" else None,
        "implementation_sha256": implementation_fingerprint(),
        "dp_epsilon": dp_epsilon if privacy_mode == "dp" else None,
        "dp_delta": dp_delta if privacy_mode == "dp" else None,
        "dp_clip_norm": dp_clip_norm if privacy_mode == "dp" else None,
        "dp_mechanism": "analytic_gaussian" if privacy_mode == "dp" else None,
        "dp_composition": "basic" if privacy_mode == "dp" else None,
        "dp_privacy_unit": "client_update" if privacy_mode == "dp" else None,
        "dp_clipped_object": "joint_coefficient_and_bias_model_delta" if privacy_mode == "dp" else None,
        "dp_sampling_assumption": "all_clients_every_round_without_subsampling",
        "dp_rounds": int(n_rounds) if privacy_mode == "dp" else None,
        "dp_accountant": "basic_composition" if privacy_mode == "dp" else None,
        "noise_configs": [noise.to_dict() if noise is not None else None
                          for noise in (noise_configs or [None] * n_clients)],
    }

    if noise_configs is None:
        noise_configs = [None] * n_clients

    assert len(noise_configs) == n_clients, "noise_configs must match n_clients"
    experiment_start = time.time()

    # -- Initialize server --
    server = FedQKSVMServer(
        n_clients=n_clients,
        n_qubits=n_qubits,
        C=C,
        aggregation=aggregation,
        class_weight_exp=class_weight_exp,
        noise_weight_exp=noise_weight_exp,
        max_sv=max_sv if max_sv is not None else 40,
        nystrom_ridge=nystrom_ridge,
        nystrom_eigenvalue_relative_tolerance=nystrom_eigenvalue_relative_tolerance,
        nystrom_eigenvalue_absolute_tolerance=nystrom_eigenvalue_absolute_tolerance,
        seed=seed,
    )
    calibration_source = (
        X_calibration_enc if landmark_source == "public_calibration" else None
    )
    global_state = server.initialize(
        X_train_enc if landmark_source == "train_holdout" else None,
        y_train if landmark_source == "train_holdout" else None,
        n_init=max(5, (max_sv or 40) // n_clients),
        n_classes=len(class_names),
        landmark_source=landmark_source,
        X_calibration_enc=calibration_source,
        angle_min=angle_min,
        angle_max=angle_max,
    )
    n_calibration_withheld = 0
    empty_client_rebalances = []
    if landmark_source == "train_holdout":
        client_datasets, n_calibration_withheld = _withhold_calibration_rows(
            client_datasets, global_state.support_vectors, global_state.support_labels
        )
        client_datasets, empty_client_rebalances = _rebalance_empty_clients(client_datasets)
    for move in empty_client_rebalances:
        log.warning(
            "Calibration holdout emptied client %d; moved one private row from client %d",
            move["to_client"], move["from_client"],
        )
    global_state.n_classes = max(global_state.n_classes, len(class_names))
    if global_state.global_coefficients.shape[1] != global_state.n_classes:
        global_state.global_coefficients = np.zeros(
            (global_state.global_coefficients.shape[0], global_state.n_classes), dtype=float
        )
        global_state.global_bias = np.zeros(global_state.n_classes, dtype=float)
    if landmark_source == "train_holdout":
        log.privacy(
            f"  Training-derived calibration landmarks withheld from client partitions: "
            f"{n_calibration_withheld}/{len(global_state.support_vectors)}"
        )
    else:
        log.privacy(
            f"  Shared landmark source={landmark_source}; private training rows withheld: 0"
        )

    # -- Initialize clients --
    clients = []
    for k, (X_k, y_k) in enumerate(client_datasets):
        if not len(y_k):
            raise ValueError(f"Client {k} has no private rows after calibration holdout")
        client = FedQKSVMClient(
            client_id=k,
            X_local_enc=X_k,
            y_local=y_k,
            n_qubits=n_qubits,
            C=C,
            kernel_subsample=kernel_subsample,
            noise_cfg=noise_configs[k],
            privacy_mode=privacy_mode,
            dp_epsilon=dp_epsilon,
            dp_delta=dp_delta,
            dp_clip_norm=dp_clip_norm,
            dp_rounds=n_rounds,
            dp_randomness_mode=dp_randomness_mode,
            class_names=class_names,
            seed=seed + k,
            optimizer=optimizer,
            local_epochs=(local_epochs_by_client[k] if local_epochs_by_client is not None else local_epochs),
            learning_rate=learning_rate,
            regularization=regularization,
            proximal_mu=proximal_mu,
            multiclass_strategy=multiclass_strategy,
            min_class_count_to_share=min_class_count_to_share,
            measure_noise_quality=(aggregation in {
                "fed_noise", "fed_class_noise_aware"
            }),
            X_validation_local=validation_clients[k][0],
            y_validation_local=validation_clients[k][1],
            X_test_local=test_clients[k][0],
            y_test_local=test_clients[k][1],
        )
        clients.append(client)

    all_round_metrics = []
    best_validation_macro_f1 = -1.0
    best_validation_balanced_accuracy = -1.0
    best_validation_round = None
    best_validation_state = None
    start_round = 0
    if resume_from:
        if not os.path.isfile(resume_from):
            raise FileNotFoundError(f"Checkpoint not found: {resume_from}")
        with open(resume_from, "rb") as f:
            checkpoint = pickle.load(f)
        if checkpoint.get("dataset_fingerprint_sha256") != dataset_fingerprint:
            raise ValueError("Checkpoint dataset fingerprint does not match this run")
        if checkpoint.get("config") != checkpoint_config:
            raise ValueError("Checkpoint config does not match this run")
        if "rng_state" not in checkpoint:
            raise ValueError("Checkpoint is missing RNG state and cannot be resumed safely")
        global_state = checkpoint["global_state"]
        server.global_state = global_state
        server.cumulative_upload_bytes = int(checkpoint["cumulative_upload_bytes"])
        server.cumulative_download_bytes = int(checkpoint["cumulative_download_bytes"])
        all_round_metrics = list(checkpoint["round_metrics"])
        start_round = int(checkpoint["round"])
        np.random.set_state(checkpoint["rng_state"]["numpy"])
        random.setstate(checkpoint["rng_state"]["python"])
        if start_round >= n_rounds:
            raise ValueError("Checkpoint already reached the configured n_rounds")
        log.info(f"  Resuming from checkpoint at round {start_round}")

    # -- Federation rounds --
    for r in range(start_round + 1, n_rounds + 1):
        round_start = time.time()
        hash_before = global_state.to_hash()
        selected_clients = list(participation_schedule[r - 1])

        log_round_header(log, r, n_rounds, selected_clients, hash_before)

        # Each client does local round
        contributions = []
        client_training_records = []
        for k in selected_clients:
            client_start = time.time()
            local_contribution = clients[k].local_round(global_state, r)
            local_elapsed = time.time() - client_start
            wire_bytes = local_contribution.serialize_for_server(
                min_class_count_to_share=min_class_count_to_share
            )
            if len(wire_bytes) != local_contribution.upload_bytes:
                raise RuntimeError("Measured upload size differs from serialized client payload")
            server_contribution = ClientContribution.from_wire_payload(
                pickle.loads(wire_bytes), upload_bytes=len(wire_bytes)
            )
            contributions.append(server_contribution)
            client_training_records.append({
                "client_id": int(k),
                "local_epochs": int(clients[k].local_epochs),
                "optimizer_steps": int(clients[k]._last_optimizer_steps),
                "local_training_time_sec": float(local_elapsed),
                "update_norm": float(np.linalg.norm(np.vstack([
                    server_contribution.gradient,
                    server_contribution.bias_gradient[None, :],
                ]))),
                "n_samples": int(len(client_datasets[k][1])),
                "local_kernel_time_sec": float(clients[k]._last_local_kernel_time_sec),
                "nystrom_kernel_time_sec": float(clients[k]._last_nystrom_kernel_time_sec),
                "nystrom_transform_time_sec": float(clients[k]._last_nystrom_transform_time_sec),
                "gradient_subsample_size": int(len(clients[k].y_sub)),
                "gradient_subsample_class_counts": {
                    str(name): int(np.sum(clients[k].y_sub == class_id))
                    for class_id, name in enumerate(clients[k].class_names)
                },
            })
            log_client_info(
                log,
                client_id=server_contribution.client_id,
                n_samples=server_contribution.n_samples,
                class_distribution=server_contribution.class_counts,
                local_macro_f1=server_contribution.local_macro_f1,
                kernel_quality=server_contribution.kernel_quality,
                upload_bytes=server_contribution.upload_bytes,
                aggregation_weight=None,  # logged by the server after normalization
            )

        # Server aggregates
        global_state, round_metrics = server.aggregate(contributions, r)

        # Record local working-set support for transparent diagnostics. These
        # are omitted in DP mode so local class counts do not bypass the update
        # mechanism's privacy boundary.
        if privacy_mode != "dp":
            round_metrics["client_gradient_subsample_class_counts"] = [
                {"client_id": int(client.client_id),
                 "n_gradient_samples": int(len(client.y_sub)),
                 "class_counts": {
                     name: int(count)
                     for name, count in client.gradient_subsample_class_counts.items()
                     if int(count) >= min_class_count_to_share
                 }}
                for client in clients
            ]

        validation_local_reports = [
            clients[k].evaluate_local_split(global_state, "validation")
            for k in selected_clients
        ]
        validation_reports = [
            _evaluation_report_wire_roundtrip(report)
            for report in validation_local_reports
        ]
        validation_confusion = _sum_confusion_matrices(
            validation_reports, len(class_names)
        )
        validation_n = sum(int(r.get("n_examples", 0)) for r in validation_reports)
        validation_loss = (
            sum(float(r["hinge_loss"]) * int(r["n_examples"])
                for r in validation_reports
                if r.get("hinge_loss") is not None and int(r.get("n_examples", 0)) > 0)
            / validation_n
            if validation_n else None
        )
        round_metrics = server.record_local_evaluation(
            round_metrics, "validation", validation_confusion,
            sum(int(r.get("report_upload_bytes", 0)) for r in validation_reports),
            global_loss=validation_loss,
        )
        round_metrics["selected_client_ids"] = list(selected_clients)
        # Per-client sample counts, subsample supports, timings, and update
        # diagnostics are not covered by the update-level DP mechanism. Keep
        # only the aggregate work totals in DP mode; never persist the
        # client-specific training records in returned metrics/checkpoints.
        round_metrics["client_training_records"] = (
            [] if privacy_mode == "dp" else client_training_records
        )
        round_metrics["total_local_epochs"] = int(sum(item["local_epochs"] for item in client_training_records))
        round_metrics["total_optimizer_steps"] = int(sum(item["optimizer_steps"] for item in client_training_records))
        if select_best_validation_checkpoint:
            current_f1 = float(round_metrics.get("global_val_macro_f1", 0.0))
            current_balanced_accuracy = float(
                round_metrics.get("global_val_balanced_accuracy", 0.0)
            )
            improves = validation_checkpoint_is_better(
                current_f1, current_balanced_accuracy,
                best_validation_macro_f1, best_validation_balanced_accuracy,
                tie_break_balanced_accuracy=validation_tiebreak_balanced_accuracy,
            )
            if improves:
                best_validation_macro_f1 = current_f1
                best_validation_balanced_accuracy = current_balanced_accuracy
                best_validation_round = int(r)
                best_validation_state = pickle.loads(pickle.dumps(global_state, protocol=pickle.HIGHEST_PROTOCOL))
                if best_checkpoint_path is not None:
                    selected_hash = best_validation_state.to_hash()
                    checkpoint = {
                        "global_state": best_validation_state,
                        "global_state_hash": selected_hash,
                        "round": int(r),
                        "validation_macro_f1_fixed_9": current_f1,
                        "validation_balanced_accuracy": current_balanced_accuracy,
                        "dataset_fingerprint_sha256": dataset_fingerprint,
                        "config": checkpoint_config,
                        "context": checkpoint_context or {},
                        "landmark_sha256": hashlib.sha256(
                            np.ascontiguousarray(best_validation_state.support_vectors).tobytes()
                        ).hexdigest(),
                        "nystrom_transform_sha256": hashlib.sha256(
                            np.ascontiguousarray(best_validation_state.nystrom_transform).tobytes()
                        ).hexdigest(),
                    }
                    persist_validation_checkpoint(best_checkpoint_path, checkpoint)
        log.metric(
            "  Global validation client-balanced squared-hinge loss: "
            + (f"{validation_loss:.6f}" if validation_loss is not None else "undefined")
        )

        if privacy_mode != "dp":
            client_scores_local = [
                clients[k].evaluate_broadcast_model(global_state) for k in selected_clients
            ]
            client_scores = [
                pickle.loads(pickle.dumps({
                    "client_id": int(item["client_id"]),
                    "macro_f1": float(item["macro_f1"]),
                    "balanced_accuracy": float(item["balanced_accuracy"]),
                }, protocol=pickle.HIGHEST_PROTOCOL))
                for item in client_scores_local
            ]
            round_metrics = server.record_client_scores(round_metrics, client_scores)

        round_metrics["round_time_sec"] = time.time() - round_start
        global_state.round_metrics[-1] = round_metrics

        all_round_metrics.append(round_metrics)

        hash_after = global_state.to_hash()
        log_round_footer(
            log,
            round_num=r,
            global_state_hash_after=hash_after,
            global_val_macro_f1=round_metrics.get("global_val_macro_f1", 0.0),
            worst_client_f1=round_metrics["worst_client_f1"],
            best_client_f1=round_metrics["best_client_f1"],
            cumulative_comm_bytes=round_metrics["total_comm_bytes"],
            round_runtime_sec=round_metrics["round_time_sec"],
            global_state_changed=round_metrics["state_changed"],
        )

        # Checkpoint
        if checkpoint_every > 0 and r % checkpoint_every == 0:
            ckpt_path = os.path.join(results_dir, f"checkpoint_round_{r:02d}.pkl")
            with open(ckpt_path, "wb") as f:
                pickle.dump({
                    "global_state": global_state,
                    "round_metrics": all_round_metrics,
                    "round": r,
                    "dataset_fingerprint_sha256": dataset_fingerprint,
                    "config": checkpoint_config,
                    "cumulative_upload_bytes": server.cumulative_upload_bytes,
                    "cumulative_download_bytes": server.cumulative_download_bytes,
                    "rng_state": {
                        "numpy": np.random.get_state(),
                        "python": random.getstate(),
                    },
                }, f)
            log.info(f"  Checkpoint saved: {ckpt_path}")

    if select_best_validation_checkpoint and best_validation_state is not None:
        global_state = best_validation_state
    selected_validation_state_hash = (
        global_state.to_hash()
        if select_best_validation_checkpoint and best_validation_state is not None
        else None
    )

    # Final held-out TEST evaluation remains on clients; only confusion counts
    # and the serialized report size are aggregated centrally.
    test_local_reports = [
        client.evaluate_local_split(global_state, "test") for client in clients
    ]
    test_reports = [
        _evaluation_report_wire_roundtrip(report) for report in test_local_reports
    ]
    test_confusion = _sum_confusion_matrices(test_reports, len(class_names))
    if test_confusion is None:
        raise ValueError("Federated test evaluation requires non-empty client test shards")
    test_report_metrics: Dict[str, Any] = {}
    test_n = sum(int(r.get("n_examples", 0)) for r in test_reports)
    test_loss = (
        sum(float(r["hinge_loss"]) * int(r["n_examples"])
            for r in test_reports
            if r.get("hinge_loss") is not None and int(r.get("n_examples", 0)) > 0)
        / test_n
        if test_n else None
    )
    server.record_local_evaluation(
        test_report_metrics, "test", test_confusion,
        sum(int(r.get("report_upload_bytes", 0)) for r in test_reports),
        global_loss=test_loss,
    )
    test_kernel_time = float(sum(r["kernel_time_sec"] for r in test_local_reports))
    inference_time = float(sum(r["inference_time_sec"] for r in test_local_reports))
    test_kernel_evaluations = int(sum(r["kernel_evaluations"] for r in test_local_reports))
    from .metrics import evaluate_confusion_matrix
    task_name = "binary" if class_names == ["Benign", "Attack"] else "multiclass"
    n_test_total = int(sum(len(y) for _, y in test_clients if y is not None))
    test_metric_obj = evaluate_confusion_matrix(
        test_confusion,
        class_names=class_names,
        task=task_name,
        model_name="Fed-QKSVM-Nystrom",
        experiment_name="federated_test",
        seed=seed,
        n_train=sum(len(y) for _, y in client_datasets),
        n_test=n_test_total,
        kernel_time_sec=test_kernel_time,
        inference_time_sec=max(inference_time, 0.0),
        privacy_mode=privacy_mode,
        dp_epsilon=dp_epsilon if privacy_mode == "dp" else float("inf"),
        print_report=True,
    )
    test_metric_obj.train_time_sec = float(sum(
        row.get("round_time_sec", 0.0) for row in all_round_metrics
    ))
    test_metric_obj.total_time_sec = float(time.time() - experiment_start)
    test_metric_obj.n_kernel_evaluations = test_kernel_evaluations
    test_metric_obj.n_circuit_executions = test_metric_obj.n_kernel_evaluations
    test_metric_obj.upload_bytes = int(server.cumulative_upload_bytes)
    test_metric_obj.download_bytes = int(server.cumulative_download_bytes)
    test_metric_obj.total_comm_bytes = (
        test_metric_obj.upload_bytes + test_metric_obj.download_bytes
    )
    # This is the held-out metric of the final global model. Keep the
    # federated-specific field populated instead of leaving its dataclass
    # default at zero in CSV/JSON exports.
    test_metric_obj.global_macro_f1 = float(test_metric_obj.macro_f1)
    test_metrics = test_metric_obj.to_flat_dict()
    test_metrics["global_test_loss"] = test_loss
    test_metrics["global_bias_norm"] = float(np.linalg.norm(global_state.global_bias))
    test_metrics["model_type"] = "federated_nystrom_quantum_kernel_svm"
    with open(os.path.join(results_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2, ensure_ascii=False, default=str)
    import pandas as pd
    pd.DataFrame([test_metrics]).to_csv(
        os.path.join(results_dir, "raw_results.csv"), index=False
    )

    total_time = time.time() - experiment_start

    # -- Final summary --
    results = {
        "aggregation": aggregation,
        "n_rounds": n_rounds,
        "n_clients": n_clients,
        "round_metrics": all_round_metrics,
        "final_global_macro_f1": float(test_metric_obj.macro_f1),
        "final_global_test_balanced_accuracy": float(test_metric_obj.balanced_accuracy),
        "final_global_validation_macro_f1": all_round_metrics[-1].get("global_val_macro_f1", 0.0),
        "final_global_validation_loss": all_round_metrics[-1].get("global_validation_loss"),
        "final_worst_client_f1": all_round_metrics[-1]["worst_client_f1"],
        "final_best_client_f1": all_round_metrics[-1]["best_client_f1"],
        "final_fairness_gap": all_round_metrics[-1]["fairness_gap"],
        "total_comm_bytes": server.cumulative_upload_bytes + server.cumulative_download_bytes,
        "total_time_sec": total_time,
        "global_model_info": server.get_global_model_info(),
        "test_metrics": test_metrics,
        "privacy_mode": privacy_mode,
        "dp_randomness_mode": dp_randomness_mode if privacy_mode == "dp" else None,
        "client_participation": {
            "policy": "configured_round_schedule",
            "schedule": participation_schedule,
            "clients_per_round": (
                int(n_clients)
                if all(len(selected) == n_clients for selected in participation_schedule)
                else None
            ),
            "clients_per_round_by_round": [len(selected) for selected in participation_schedule],
            "sampling_amplification_used": False,
        },
        "local_epochs_by_client": local_epochs_by_client or [int(local_epochs)] * n_clients,
        "best_validation_round": best_validation_round,
        "best_validation_macro_f1": (float(best_validation_macro_f1) if best_validation_round is not None else None),
        "best_validation_balanced_accuracy": (
            float(best_validation_balanced_accuracy)
            if best_validation_round is not None else None
        ),
        "calibration_rows_withheld": int(n_calibration_withheld),
        "landmark_source": landmark_source,
        "landmark_seed": int(seed),
        "landmark_sha256": hashlib.sha256(
            np.ascontiguousarray(global_state.support_vectors).tobytes()
        ).hexdigest(),
        "nystrom_transform_sha256": hashlib.sha256(
            np.ascontiguousarray(global_state.nystrom_transform).tobytes()
        ).hexdigest(),
        "evaluation_protocol": "federated_simulation_client_local_confusion_aggregation",
        "test_report_upload_bytes": int(test_report_metrics.get("test_report_upload_bytes", 0)),
        "empty_client_rebalances": empty_client_rebalances,
        "dp_epsilon": dp_epsilon if privacy_mode == "dp" else None,
        "dp_delta": dp_delta if privacy_mode == "dp" else None,
        "dp_accounting": ({
            "privacy_unit": "client_update",
            "mechanism": "analytic_gaussian",
            "composition": "basic",
            "rounds": int(n_rounds),
            "client_update_steps_total": int(n_rounds * n_clients),
            "per_client_sequential_releases": int(n_rounds),
            "target_epsilon": float(dp_epsilon),
            "target_delta": float(dp_delta),
            "per_round_epsilon": float(dp_epsilon / n_rounds),
            "per_round_delta": float(dp_delta / n_rounds),
            "l2_sensitivity": float(2.0 * dp_clip_norm),
            "clip_norm": float(dp_clip_norm),
            "noise_multiplier_per_round": float(
                calibrate_analytic_gaussian_sigma(
                    dp_epsilon / n_rounds, dp_delta / n_rounds,
                    2.0 * dp_clip_norm,
                ) / (2.0 * dp_clip_norm)
            ),
            "clipped_object": "joint coefficient and bias model delta",
            "sampling_assumption": "all clients participate in every round; no amplification",
            "scope": "each fixed client's clipped/noised model-update transcript only; validation/test summaries and selection are not protected",
            "evaluation_metrics_protected": False,
            "client_participation": "all_clients_every_round",
            "sampling_amplification_used": False,
        } if privacy_mode == "dp" else None),
    }
    # Keep legacy callers' result schema unchanged. The persisted selected-state
    # audit fields are emitted only when the clean-runner explicitly requests it.
    if best_checkpoint_path is not None:
        results["selected_validation_state_hash"] = selected_validation_state_hash
        results["test_model_state_hash"] = global_state.to_hash()

    # Save round metrics CSV
    import pandas as pd
    df_rounds = pd.DataFrame(all_round_metrics)
    df_rounds.to_csv(os.path.join(results_dir, "round_metrics.csv"), index=False)
    log.info(f"  Round metrics saved: {results_dir}/round_metrics.csv")

    manifest = {
        "experiment_id": f"fedqksvm_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": None,
        "dataset_fingerprint_sha256": dataset_fingerprint,
        "implementation_sha256": implementation_fingerprint(),
        "calibration_rows_withheld": int(n_calibration_withheld),
        "landmark_source": landmark_source,
        "landmark_seed": int(seed),
        "landmark_sha256": hashlib.sha256(
            np.ascontiguousarray(global_state.support_vectors).tobytes()
        ).hexdigest(),
        "nystrom_transform_sha256": hashlib.sha256(
            np.ascontiguousarray(global_state.nystrom_transform).tobytes()
        ).hexdigest(),
        "evaluation_protocol": "federated_simulation_client_local_confusion_aggregation",
        "empty_client_rebalances": empty_client_rebalances,
        "config": checkpoint_config,
        "noise_model_semantics": {
            "backend": "PennyLane default.mixed simulator",
            "quantity": "P(0000) after the overlap circuit U_noise(x1)^dagger U_noise(x2)",
            "gate_noise_placement": "configured channels are inserted after represented gates",
            "two_qubit_depolarizing": (
                "approximated by independent single-qubit depolarizing channels "
                "on both wires; not a calibrated two-qubit channel"
            ),
            "readout": "independent symmetric bit flips applied analytically to outcome probabilities",
            "finite_shots": "binomial sampling of the measured all-zero event",
            "symmetric_matrix_policy": (
                "upper triangle evaluated once and mirrored; symmetry is by construction, "
                "not proof that the underlying noisy pair function is symmetric"
            ),
            "psd_guarantee": False,
            "hardware_calibrated": False,
        },
        "dp_accounting": results["dp_accounting"],
        "client_participation": results["client_participation"],
        "resumed_from": resume_from,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "runtime_sec": total_time,
        "output_files": [
            "round_metrics.csv", "test_metrics.json", "raw_results.csv",
        ] + sorted(name for name in os.listdir(results_dir)
                   if name.startswith("checkpoint_round_")),
        "completion_status": "success",
    }
    with open(os.path.join(results_dir, "experiment_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, default=str)

    return results
