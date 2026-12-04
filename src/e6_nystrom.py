"""Utilities for the controlled E6 circuit-noise Nyström pilot."""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np


def nystrom_features(
    X: np.ndarray,
    landmarks: np.ndarray,
    kernel: Callable[[np.ndarray, np.ndarray], float],
    *,
    relative_tolerance: float = 1e-8,
    absolute_tolerance: float = 1e-10,
) -> Tuple[np.ndarray, Dict]:
    """Create Nyström features from fixed landmarks, stabilizing K_mm only.

    The landmark matrix is symmetrized, eigenvalues below the documented
    tolerance are discarded, and the remaining spectrum is whitened. No
    evaluation rows are used to fit/select landmarks or this transform.
    """
    X = np.asarray(X, dtype=float)
    landmarks = np.asarray(landmarks, dtype=float)
    if X.ndim != 2 or landmarks.ndim != 2 or X.shape[1] != landmarks.shape[1]:
        raise ValueError("X and landmarks must be 2D arrays with matching features")
    if not np.isfinite(X).all() or not np.isfinite(landmarks).all():
        raise ValueError("X and landmarks must be finite")

    m = len(landmarks)
    K_mm = np.empty((m, m), dtype=float)
    symmetry_error = 0.0
    for i in range(m):
        K_mm[i, i] = float(kernel(landmarks[i], landmarks[i]))
        for j in range(i + 1, m):
            forward = float(kernel(landmarks[i], landmarks[j]))
            reverse = float(kernel(landmarks[j], landmarks[i]))
            symmetry_error = max(symmetry_error, abs(forward - reverse))
            K_mm[i, j] = K_mm[j, i] = (forward + reverse) * 0.5
    eigenvalues, eigenvectors = np.linalg.eigh(K_mm)
    threshold = max(absolute_tolerance,
                    relative_tolerance * max(float(eigenvalues[-1]), 0.0))
    retained = eigenvalues > threshold
    if not np.any(retained):
        raise ValueError("Nyström landmark kernel has no positive eigenvalues")
    transform = (eigenvectors[:, retained] / np.sqrt(eigenvalues[retained])) @ eigenvectors[:, retained].T

    cross = np.empty((len(X), m), dtype=float)
    for i, x in enumerate(X):
        for j, landmark in enumerate(landmarks):
            forward = float(kernel(x, landmark))
            reverse = float(kernel(landmark, x))
            cross[i, j] = (forward + reverse) * 0.5
    features = cross @ transform
    info = {
        "landmark_count": int(m),
        "effective_rank": int(retained.sum()),
        "eigenvalue_min": float(eigenvalues[0]),
        "eigenvalue_max": float(eigenvalues[-1]),
        "negative_eigenvalue_count": int(np.sum(eigenvalues < -threshold)),
        "discarded_eigenvalue_count": int(np.sum(~retained)),
        "eigenvalue_threshold": float(threshold),
        "symmetry_error": symmetry_error,
        "diagonal_min": float(np.diag(K_mm).min()),
        "diagonal_max": float(np.diag(K_mm).max()),
        "K_mm": K_mm,
        "transform": transform,
    }
    return features, info


def effective_rank(matrix: np.ndarray) -> float:
    """Entropy effective rank of the positive spectrum of a symmetric matrix."""
    values = np.linalg.eigvalsh((np.asarray(matrix) + np.asarray(matrix).T) * 0.5)
    positive = np.clip(values, 0.0, None)
    total = float(positive.sum())
    if total <= 0:
        return 0.0
    p = positive[positive > 0] / total
    return float(np.exp(-np.sum(p * np.log(p))))


def feature_map_unitary(x: np.ndarray, n_qubits: int = 4) -> np.ndarray:
    """Dense unitary for the project's two-layer RY/ring-IsingZZ feature map."""
    x = np.asarray(x, dtype=float)
    if x.shape != (n_qubits,) or not np.isfinite(x).all():
        raise ValueError("x must be a finite feature vector matching n_qubits")
    dim = 1 << n_qubits
    unitary = np.eye(dim, dtype=complex)

    def apply_ry(angle: float, wire: int) -> None:
        nonlocal unitary
        c, s = np.cos(angle / 2.0), np.sin(angle / 2.0)
        bit = n_qubits - 1 - wire
        gate = np.eye(dim, dtype=complex)
        for state in range(dim):
            if ((state >> bit) & 1) == 0:
                other = state | (1 << bit)
                gate[state, state] = c
                gate[state, other] = -s
                gate[other, state] = s
                gate[other, other] = c
        unitary = gate @ unitary

    def apply_zz(theta: float, wire_a: int, wire_b: int) -> None:
        nonlocal unitary
        bit_a, bit_b = n_qubits - 1 - wire_a, n_qubits - 1 - wire_b
        phases = np.empty(dim, dtype=complex)
        for state in range(dim):
            z_a = 1 - 2 * ((state >> bit_a) & 1)
            z_b = 1 - 2 * ((state >> bit_b) & 1)
            phases[state] = np.exp(-0.5j * theta * z_a * z_b)
        unitary = phases[:, None] * unitary

    for _ in range(2):
        for wire in range(n_qubits):
            apply_ry(float(x[wire]), wire)
        for wire in range(n_qubits - 1):
            apply_zz(float(x[wire] * x[wire + 1]), wire, wire + 1)
        apply_zz(float(x[-1] * x[0]), n_qubits - 1, 0)
    return unitary


def overlap_outcome_distributions(
    X: np.ndarray, landmarks: np.ndarray, *, n_qubits: int = 4
) -> Tuple[np.ndarray, np.ndarray]:
    """Return direction-symmetrized output distributions for U†(x)U(l)|0>.

    Dense 4-qubit unitaries make this exact analytic evaluation efficient for
    a measurement-readout channel and avoid thousands of simulator launches.
    """
    X = np.asarray(X, dtype=float)
    landmarks = np.asarray(landmarks, dtype=float)
    all_x = np.concatenate([X, landmarks], axis=0)
    unitaries = [feature_map_unitary(row, n_qubits) for row in all_x]
    psi = np.stack([u[:, 0] for u in unitaries])
    n_x, n_lm = len(X), len(landmarks)
    dim = 1 << n_qubits
    forward = np.empty((n_x, n_lm, dim), dtype=float)
    reverse = np.empty_like(forward)
    for i in range(n_x):
        ux = unitaries[i]
        for j in range(n_lm):
            ul_index = n_x + j
            a = ux.conj().T @ psi[ul_index]
            b = unitaries[ul_index].conj().T @ psi[i]
            forward[i, j] = np.abs(a) ** 2
            reverse[i, j] = np.abs(b) ** 2
    return forward, reverse


def readout_likelihood(p_error: float, n_qubits: int = 4) -> np.ndarray:
    """Likelihood of observing all-zero under independent symmetric bit flips."""
    if not np.isfinite(p_error) or not 0 <= p_error <= 1:
        raise ValueError("p_error must be finite and in [0, 1]")
    weights = np.array([i.bit_count() for i in range(1 << n_qubits)])
    return p_error ** weights * (1.0 - p_error) ** (n_qubits - weights)
