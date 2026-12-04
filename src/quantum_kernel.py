"""
=============================================================================
src/quantum_kernel.py — Quantum Kernel Core
=============================================================================
Project: Privacy-Preserving IIoT IDS via Federated Quantum Kernel SVM

Implements:
  1. 4-qubit IQP/ZZ feature map (2-layer)
  2. Fidelity quantum kernel: K(x,y) = |<ψ(x)|ψ(y)>|²
  3. Clean/noisy kernel matrix computation
  4. Kernel quality metrics (alignment, PSD check, Frobenius distance)
  5. Factory functions for clean and NISQ-noisy kernels

Kernel type: FIXED quantum kernel (not trainable).
             Kernel parameters = data features (not learned).
             This is Quantum Kernel SVM, NOT Quantum Kernel Learning.
=============================================================================
"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pennylane as qml
from tqdm import tqdm

from .logger import get_logger

warnings.filterwarnings("ignore")
log = get_logger()

N_QUBITS = 4  # Fixed architecture


# -----------------------------------------------------------------------------
# 1. Quantum Circuit Building Blocks
# -----------------------------------------------------------------------------

def angle_encoding_layer(x: np.ndarray, n_qubits: int = N_QUBITS) -> None:
    """RY rotation angle encoding: |ψ_enc⟩ = ⊗_i RY(x_i)|0⟩"""
    for i in range(n_qubits):
        qml.RY(x[i], wires=i)


def iqp_entanglement_layer(x: np.ndarray, n_qubits: int = N_QUBITS) -> None:
    """
    IQP-style ZZ entanglement: encodes pairwise feature products.

    RZZ(θ) = exp(-i·θ·Z⊗Z/2)  where θ = x_i · x_{i+1}

    Ring topology: pairs (0,1), (1,2), ..., (n-2,n-1), (n-1,0)
    """
    for i in range(n_qubits - 1):
        qml.IsingZZ(x[i] * x[i + 1], wires=[i, i + 1])
    # Cyclic connection
    qml.IsingZZ(x[n_qubits - 1] * x[0], wires=[n_qubits - 1, 0])


# -----------------------------------------------------------------------------
# 2. Clean Kernel Factory
# -----------------------------------------------------------------------------

def build_clean_kernel_circuit(n_qubits: int = N_QUBITS) -> Callable:
    """
    Build noiseless fidelity quantum kernel circuit.

    Circuit implements:
        K(x1, x2) = |⟨0^n| U†(x1) U(x2) |0^n⟩|²
                  = P(|0...0⟩)

    where U = [RY · IsingZZ]² (2 encoding layers)

    Returns:
        Callable kernel circuit function
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def kernel_circuit(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        # U(x2): apply feature map
        angle_encoding_layer(x2, n_qubits)
        iqp_entanglement_layer(x2, n_qubits)
        angle_encoding_layer(x2, n_qubits)
        iqp_entanglement_layer(x2, n_qubits)

        # U†(x1): REVERSED ORDER adjoint
        qml.adjoint(iqp_entanglement_layer)(x1, n_qubits)
        qml.adjoint(angle_encoding_layer)(x1, n_qubits)
        qml.adjoint(iqp_entanglement_layer)(x1, n_qubits)
        qml.adjoint(angle_encoding_layer)(x1, n_qubits)

        return qml.probs(wires=range(n_qubits))

    return kernel_circuit


def build_feature_state_circuit(n_qubits: int = N_QUBITS) -> Callable:
    """Build the fixed feature map's statevector circuit for exact kernels."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def feature_state(x: np.ndarray) -> np.ndarray:
        angle_encoding_layer(x, n_qubits)
        iqp_entanglement_layer(x, n_qubits)
        angle_encoding_layer(x, n_qubits)
        iqp_entanglement_layer(x, n_qubits)
        return qml.state()

    return feature_state


# -----------------------------------------------------------------------------
# 3. NISQ Noisy Kernel Factory
# -----------------------------------------------------------------------------

@dataclass
class NISQNoiseConfig:
    """
    Configures phenomenological channels in PennyLane's mixed-state simulator.

    The rates are simulation inputs, not hardware-calibrated error rates. In
    particular, the implementation applies PennyLane's single-qubit
    DepolarizingChannel independently to each wire after a two-qubit ZZ gate;
    this is not a calibrated two-qubit depolarizing channel.
    """
    p_depolarizing: float = 0.01
    p_phase_damping: float = 0.005
    p_amplitude_damping: float = 0.0
    p_readout_error: float = 0.01
    n_shots: int = 0
    seed: int = 42

    def __post_init__(self) -> None:
        for attr in ["p_depolarizing", "p_phase_damping",
                     "p_amplitude_damping", "p_readout_error"]:
            val = getattr(self, attr)
            if not np.isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError(f"{attr} must be finite and in [0,1], got {val}")
        if int(self.n_shots) != self.n_shots or self.n_shots < 0:
            raise ValueError("n_shots must be a non-negative integer")

    def to_dict(self) -> Dict:
        return {
            "p_depolarizing": self.p_depolarizing,
            "p_phase_damping": self.p_phase_damping,
            "p_amplitude_damping": self.p_amplitude_damping,
            "p_readout_error": self.p_readout_error,
            "n_shots": self.n_shots,
            "seed": self.seed,
        }


def build_noisy_kernel_circuit(
    noise_cfg: NISQNoiseConfig,
    n_qubits: int = N_QUBITS,
) -> Callable:
    """
    Build NISQ-noisy fidelity quantum kernel circuit.

    In the overlap circuit U_noisy(x1)^† U_noisy(x2), single-qubit
    depolarizing, phase-damping, and amplitude-damping channels follow each
    RY gate. After each IsingZZ gate, independent single-qubit depolarizing
    channels are applied to its two wires. This software parameterization is
    not a calibrated device channel.

    Symmetric bitwise readout errors are folded into P(all-zero) over the full
    outcome distribution. Optional finite shots sample this measured event.

    Args:
        noise_cfg: Noise parameters
        n_qubits: Number of qubits

    Returns:
        Callable noisy kernel circuit
    """
    noisy_dev = qml.device("default.mixed", wires=n_qubits)

    p_d = noise_cfg.p_depolarizing
    p_p = noise_cfg.p_phase_damping
    p_a = noise_cfg.p_amplitude_damping
    p_r = noise_cfg.p_readout_error
    rng = np.random.default_rng(noise_cfg.seed)

    def _apply_single_qubit_noise(wire: int) -> None:
        if p_d > 0:
            qml.DepolarizingChannel(p_d, wires=wire)
        if p_p > 0:
            qml.PhaseDamping(p_p, wires=wire)
        if p_a > 0:
            qml.AmplitudeDamping(p_a, wires=wire)

    def _apply_two_qubit_noise(wire0: int, wire1: int) -> None:
        # Phenomenological approximation: apply independent single-qubit
        # depolarizing channels to both wires. This is not a calibrated
        # two-qubit gate-error channel and does not model a specific device.
        if p_d > 0:
            qml.DepolarizingChannel(min(p_d * 2, 1.0), wires=wire0)
            qml.DepolarizingChannel(min(p_d * 2, 1.0), wires=wire1)

    @qml.qnode(noisy_dev)
    def noisy_kernel_circuit(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        # -- U(x2) with noise --
        # Layer 1: RY encoding
        for i in range(n_qubits):
            qml.RY(x2[i], wires=i)
            _apply_single_qubit_noise(i)

        # Layer 1: ZZ entanglement
        for i in range(n_qubits - 1):
            qml.IsingZZ(x2[i] * x2[i + 1], wires=[i, i + 1])
            _apply_two_qubit_noise(i, i + 1)
        qml.IsingZZ(x2[n_qubits - 1] * x2[0], wires=[n_qubits - 1, 0])
        _apply_two_qubit_noise(n_qubits - 1, 0)

        # Layer 2: RY encoding
        for i in range(n_qubits):
            qml.RY(x2[i], wires=i)
            _apply_single_qubit_noise(i)

        # Layer 2: ZZ entanglement
        for i in range(n_qubits - 1):
            qml.IsingZZ(x2[i] * x2[i + 1], wires=[i, i + 1])
            _apply_two_qubit_noise(i, i + 1)
        qml.IsingZZ(x2[n_qubits - 1] * x2[0], wires=[n_qubits - 1, 0])
        _apply_two_qubit_noise(n_qubits - 1, 0)

        # -- U†(x1) with noise --
        # Adjoint layer 2 ZZ
        for i in range(n_qubits - 1, -1, -1):
            qml.adjoint(qml.IsingZZ)(x1[i] * x1[(i + 1) % n_qubits],
                                      wires=[i, (i + 1) % n_qubits])
            _apply_two_qubit_noise(i, (i + 1) % n_qubits)
        # Adjoint layer 2 RY
        for i in range(n_qubits):
            qml.adjoint(qml.RY)(x1[i], wires=i)
            _apply_single_qubit_noise(i)

        # Adjoint layer 1 ZZ
        for i in range(n_qubits - 1, -1, -1):
            qml.adjoint(qml.IsingZZ)(x1[i] * x1[(i + 1) % n_qubits],
                                      wires=[i, (i + 1) % n_qubits])
            _apply_two_qubit_noise(i, (i + 1) % n_qubits)
        # Adjoint layer 1 RY
        for i in range(n_qubits):
            qml.adjoint(qml.RY)(x1[i], wires=i)
            _apply_single_qubit_noise(i)

        return qml.probs(wires=range(n_qubits))

    def noisy_kernel_with_readout(x1: np.ndarray, x2: np.ndarray) -> float:
        """Apply bitwise readout errors and optional finite-shot sampling."""
        probs = noisy_kernel_circuit(x1, x2)
        # Probability that independent symmetric readout flips produce the
        # observed all-zero bitstring. Include every ideal output bitstring.
        if p_r > 0:
            indices = np.arange(len(probs), dtype=np.uint64)
            hamming_weights = np.fromiter(
                (int(index).bit_count() for index in indices),
                dtype=np.int64, count=len(indices),
            )
            readout_likelihood = (
                np.power(p_r, hamming_weights)
                * np.power(1.0 - p_r, n_qubits - hamming_weights)
            )
            p0 = float(np.dot(np.asarray(probs, dtype=float), readout_likelihood))
        else:
            p0 = float(probs[0])
        if noise_cfg.n_shots:
            p0 = float(np.clip(p0, 0.0, 1.0))
            p0 = float(rng.binomial(noise_cfg.n_shots, p0) / noise_cfg.n_shots)
        return p0

    return noisy_kernel_with_readout


# -----------------------------------------------------------------------------
# 4. Kernel Matrix Computation
# -----------------------------------------------------------------------------

def compute_kernel_matrix(
    X1: np.ndarray,
    X2: Optional[np.ndarray] = None,
    kernel_fn: Optional[Callable] = None,
    n_qubits: int = N_QUBITS,
    noise_cfg: Optional[NISQNoiseConfig] = None,
    show_progress: bool = True,
    desc: str = "Kernel",
) -> Tuple[np.ndarray, float]:
    """
    Compute quantum kernel matrix K[i,j] = K(X1[i], X2[j]).

    Symmetric if X2 is None (X1 × X1), rectangular otherwise.

    Args:
        X1: Feature matrix [N1, n_qubits]
        X2: Feature matrix [N2, n_qubits] (None -> symmetric X1×X1)
        kernel_fn: Pre-built kernel circuit function
        n_qubits: Number of qubits
        noise_cfg: If provided, build noisy kernel
        show_progress: Show tqdm bar
        desc: Progress bar description

    Returns:
        K: Kernel matrix [N1, N2]
        elapsed_sec: Computation time in seconds
    """
    has_noise = noise_cfg is not None and any((
        noise_cfg.p_depolarizing > 0,
        noise_cfg.p_phase_damping > 0,
        noise_cfg.p_amplitude_damping > 0,
        noise_cfg.p_readout_error > 0,
        noise_cfg.n_shots > 0,
    ))
    symmetric = X2 is None
    if symmetric:
        X2 = X1

    # For the exact fixed map, prepare each state once and form all fidelities
    # with a vectorized inner product. This is algebraically identical to the
    # overlap circuit U(x1)^dagger U(x2), while avoiding two state preparations
    # for every matrix element.
    if kernel_fn is None and not has_noise:
        state_fn = build_feature_state_circuit(n_qubits)
        X1_arr = np.asarray(X1)
        X2_arr = np.asarray(X2)
        t0 = time.time()
        state_count = len(X1_arr) if symmetric else len(X1_arr) + len(X2_arr)
        iterator = range(state_count)
        if show_progress:
            iterator = tqdm(iterator, desc=f"{desc} statevectors", total=state_count)
        computed_states = []
        for i in iterator:
            if symmetric or i < len(X1_arr):
                computed_states.append(state_fn(X1_arr[i]))
            else:
                computed_states.append(state_fn(X2_arr[i - len(X1_arr)]))
        if symmetric:
            states1 = np.stack(computed_states)
            states2 = states1
        else:
            states1 = np.stack(computed_states[:len(X1_arr)])
            states2 = np.stack(computed_states[len(X1_arr):])
        K = np.abs(states1.conj() @ states2.T) ** 2
        if symmetric:
            K = (K + K.T) / 2.0
            np.fill_diagonal(K, 1.0)
        return K.real, time.time() - t0

    # Build kernel function if not provided
    if kernel_fn is None:
        if has_noise:
            kernel_fn = build_noisy_kernel_circuit(noise_cfg, n_qubits)
        else:
            clean_circuit = build_clean_kernel_circuit(n_qubits)
            kernel_fn = lambda x1, x2: float(clean_circuit(x1, x2)[0])

    if kernel_fn is None:
        raise RuntimeError("Kernel function could not be constructed")

    N1, N2 = len(X1), len(X2)
    K = np.zeros((N1, N2))

    # Build pair list
    pairs = []
    if symmetric:
        for i in range(N1):
            for j in range(i, N2):
                pairs.append((i, j))
    else:
        for i in range(N1):
            for j in range(N2):
                pairs.append((i, j))

    t0 = time.time()
    iterator = tqdm(pairs, desc=desc, total=len(pairs)) if show_progress else pairs

    for (i, j) in iterator:
        k_val = kernel_fn(X1[i], X2[j])
        K[i, j] = k_val
        if symmetric and i != j:
            K[j, i] = k_val

    elapsed = time.time() - t0

    # Only ideal statevector fidelity has exactly unit diagonal. Noisy/readout/
    # finite-shot estimates must retain their measured diagonal values.
    if symmetric and not (noise_cfg and any((
        noise_cfg.p_depolarizing > 0,
        noise_cfg.p_phase_damping > 0,
        noise_cfg.p_amplitude_damping > 0,
        noise_cfg.p_readout_error > 0,
        noise_cfg.n_shots > 0,
    ))):
        np.fill_diagonal(K, 1.0)

    return K, elapsed


def validate_kernel_matrix(K: np.ndarray, label: str = "") -> Dict:
    """
    Validate kernel matrix properties.

    Checks:
    - Symmetry
    - Diagonal ≈ 1.0
    - PSD (positive semi-definite)
    - No NaN/Inf

    Args:
        K: Square kernel matrix [N, N]
        label: For error messages

    Returns:
        validation_info dict
    """
    info = {}

    # NaN/Inf check
    if np.any(np.isnan(K)) or np.any(np.isinf(K)):
        raise ValueError(f"[{label}] Kernel matrix contains NaN or Inf values!")
    info["has_nan_inf"] = False

    # Symmetry check
    sym_error = np.max(np.abs(K - K.T))
    info["symmetry_error"] = float(sym_error)
    if sym_error > 1e-6:
        log.warning(f"  [{label}] Kernel not symmetric! max|K-K^T|={sym_error:.2e}")
    else:
        info["is_symmetric"] = True

    # Diagonal check
    diag = np.diag(K)
    info["diag_min"] = float(diag.min())
    info["diag_max"] = float(diag.max())
    info["diag_mean"] = float(diag.mean())
    if diag.min() < 0.9 or diag.max() > 1.1:
        log.warning(f"  [{label}] Diagonal values outside [0.9, 1.1]: "
                    f"min={diag.min():.4f}, max={diag.max():.4f}")

    # PSD check via eigenvalues
    try:
        K_sym = (K + K.T) / 2
        eigenvalues = np.linalg.eigvalsh(K_sym)
        info["eigenvalue_min"] = float(eigenvalues.min())
        info["eigenvalue_max"] = float(eigenvalues.max())
        info["n_negative_eigenvalues"] = int((eigenvalues < -1e-8).sum())
        if info["n_negative_eigenvalues"] > 0:
            log.warning(f"  [{label}] PSD violated: {info['n_negative_eigenvalues']} "
                        f"negative eigenvalues (min={eigenvalues.min():.4e})")
        else:
            info["is_psd"] = True
    except Exception as e:
        log.warning(f"  [{label}] Eigenvalue computation failed: {e}")

    return info


# -----------------------------------------------------------------------------
# 5. Kernel Quality Metrics
# -----------------------------------------------------------------------------

def compute_kernel_target_alignment(
    K: np.ndarray,
    y: np.ndarray,
) -> float:
    """
    Compute Kernel-Target Alignment (KTA).

    KTA(K, y) = ⟨K, yy^T⟩_F / (‖K‖_F · ‖yy^T‖_F)

    Higher KTA -> kernel better separates classes.

    Args:
        K: Kernel matrix [N, N]
        y: Labels [N] (integer or ±1)

    Returns:
        KTA value ∈ [-1, 1]
    """
    # Convert labels to ±1
    classes = np.unique(y)
    if len(classes) == 2:
        y_pm = np.where(y == classes[0], -1.0, 1.0)
    else:
        # Multiclass: use one-vs-rest OvR
        # Return average KTA across all classes
        kta_sum = 0.0
        for c in classes:
            y_c = np.where(y == c, 1.0, -1.0)
            kta_sum += compute_kernel_target_alignment(K, (y == c).astype(int))
        return kta_sum / len(classes)

    Y = np.outer(y_pm, y_pm)  # Target kernel
    num = np.sum(K * Y)
    denom = np.sqrt(np.sum(K * K) * np.sum(Y * Y))
    return float(num / (denom + 1e-10))


def compute_kernel_metrics(
    K_clean: np.ndarray,
    K_noisy: Optional[np.ndarray],
    y: np.ndarray,
    label: str = "",
) -> Dict:
    """
    Compute comprehensive quantum kernel quality metrics.

    Args:
        K_clean: Clean (noiseless) kernel matrix
        K_noisy: Noisy kernel matrix (None if not applicable)
        y: Labels for KTA computation

    Returns:
        Dict of kernel metrics
    """
    metrics = {}

    # Basic stats
    metrics["kernel_mean"] = float(K_clean.mean())
    metrics["kernel_std"] = float(K_clean.std())
    off_diag = K_clean[~np.eye(K_clean.shape[0], dtype=bool)]
    metrics["off_diag_mean"] = float(off_diag.mean())
    metrics["off_diag_std"] = float(off_diag.std())

    # Frobenius norm
    metrics["frobenius_norm"] = float(np.linalg.norm(K_clean, "fro"))

    # KTA
    metrics["kernel_target_alignment"] = compute_kernel_target_alignment(K_clean, y)

    # Validation
    val_info = validate_kernel_matrix(K_clean, label=label)
    metrics.update(val_info)

    # Noise comparison
    if K_noisy is not None:
        noisy_validation = validate_kernel_matrix(K_noisy, label=f"{label} noisy")
        metrics["noisy_kernel_mean"] = float(K_noisy.mean())
        metrics["noisy_kernel_std"] = float(K_noisy.std())
        metrics["noisy_eigenvalue_min"] = noisy_validation.get("eigenvalue_min", float("nan"))
        metrics["noisy_eigenvalue_max"] = noisy_validation.get("eigenvalue_max", float("nan"))
        metrics["noisy_n_negative_eigenvalues"] = noisy_validation.get(
            "n_negative_eigenvalues", 0
        )
        metrics["noisy_is_psd"] = noisy_validation.get("is_psd", False)
        frob_dist = float(np.linalg.norm(K_clean - K_noisy, "fro"))
        metrics["noise_frobenius_distance"] = frob_dist
        metrics["noise_relative_distortion"] = frob_dist / (metrics["frobenius_norm"] + 1e-10)
        denominator = (np.linalg.norm(K_clean, "fro")
                       * np.linalg.norm(K_noisy, "fro") + 1e-10)
        metrics["kernel_similarity"] = float(
            np.sum(K_clean * K_noisy) / denominator
        )

        # Element-wise fidelity (similarity)
        kta_noisy = compute_kernel_target_alignment(K_noisy, y)
        metrics["noisy_kernel_target_alignment"] = kta_noisy
        metrics["kta_degradation"] = metrics["kernel_target_alignment"] - kta_noisy

    return metrics


# -----------------------------------------------------------------------------
# 6. Kernel Self-Test
# -----------------------------------------------------------------------------

def validate_kernel_circuit(n_qubits: int = N_QUBITS, seed: int = 42) -> bool:
    """
    Validate quantum kernel circuit correctness.

    Tests:
    1. K(x, x) ≈ 1.0 (self-fidelity)
    2. K(x1, x2) ≈ K(x2, x1) (symmetry)
    3. 0 ≤ K(x1, x2) ≤ 1 (fidelity bounds)

    Returns:
        True if all tests pass, raises AssertionError otherwise.
    """
    rng = np.random.default_rng(seed)
    circuit = build_clean_kernel_circuit(n_qubits)

    def k(x1, x2):
        return float(circuit(x1, x2)[0])

    x1 = rng.uniform(0, np.pi, n_qubits)
    x2 = rng.uniform(0, np.pi, n_qubits)

    k_self = k(x1, x1)
    assert k_self > 0.95, f"K(x,x) = {k_self:.4f}, expected ≈ 1.0"

    k12 = k(x1, x2)
    k21 = k(x2, x1)
    assert abs(k12 - k21) < 1e-6, f"Symmetry violated: K(x1,x2)={k12:.4f}, K(x2,x1)={k21:.4f}"

    assert 0.0 <= k12 <= 1.0, f"Kernel out of [0,1]: K={k12:.4f}"

    log.info(f"[Kernel Validation] K(x,x)={k_self:.6f}, "
             f"K(x1,x2)={k12:.4f}, K(x2,x1)={k21:.4f} — PASS")
    return True
