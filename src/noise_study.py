"""Utilities for paired homogeneous/heterogeneous simulated-noise studies."""
from __future__ import annotations

import hashlib
import time
from typing import Iterable, Sequence

import numpy as np

from .quantum_kernel import NISQNoiseConfig


HETEROGENEOUS_DEPOLARIZING_LEVELS = (0.005, 0.020, 0.035)
MATCHED_MEAN_DEPOLARIZING_LEVEL = float(np.mean(HETEROGENEOUS_DEPOLARIZING_LEVELS))


def build_client_noise_profiles(scenario: str, seed: int) -> list[NISQNoiseConfig]:
    """Build three profiles using only the same depolarizing channel family.

    The homogeneous level equals the arithmetic mean configured depolarizing
    probability of the low/medium/high heterogeneous profiles. This matches
    nominal channel parameters, not effective kernel distortion.
    """
    if scenario == "homogeneous":
        rates = (MATCHED_MEAN_DEPOLARIZING_LEVEL,) * 3
        seeds = (int(seed),) * 3
    elif scenario == "heterogeneous":
        rates = HETEROGENEOUS_DEPOLARIZING_LEVELS
        seeds = (int(seed), int(seed) + 1, int(seed) + 2)
    else:
        raise ValueError("scenario must be 'homogeneous' or 'heterogeneous'")
    return [NISQNoiseConfig(
        p_depolarizing=float(rate), p_phase_damping=0.0,
        p_amplitude_damping=0.0, p_readout_error=0.0,
        n_shots=0, seed=profile_seed,
    ) for rate, profile_seed in zip(rates, seeds)]


def profile_manifest(profiles: Sequence[NISQNoiseConfig]) -> list[dict]:
    return [profile.to_dict() for profile in profiles]


def array_fingerprint(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for value in arrays:
        arr = np.ascontiguousarray(value)
        digest.update(arr.dtype.str.encode("ascii"))
        digest.update(str(arr.shape).encode("ascii"))
        digest.update(arr.tobytes())
    return digest.hexdigest()


def assert_matched_scenario_artifacts(
    reference: dict, candidate: dict,
    fields: Iterable[str] = (
        "train_fingerprint", "validation_fingerprint", "test_fingerprint",
        "partition_fingerprint", "preprocessing_state_sha256",
        "landmark_sha256", "nystrom_transform_sha256",
    ),
) -> None:
    """Raise if two paired conditions differ on a controlled artifact hash."""
    differences = [
        field for field in fields
        if reference.get(field) != candidate.get(field)
    ]
    if differences:
        raise ValueError("paired scenarios differ in: " + ", ".join(differences))


def compute_depolarizing_kernel_matrix(
    X1: np.ndarray,
    X2: np.ndarray | None,
    noise_cfg: NISQNoiseConfig,
    *,
    chunk_size: int = 128,
) -> tuple[np.ndarray, float]:
    """Vectorized density-matrix simulation of the project's depolarizing circuit.

    This reproduces the gate order in ``build_noisy_kernel_circuit`` for the
    depolarizing-only channel: each RY is followed by p on its wire; each ZZ is
    followed by independent p2=min(2p,1) channels on both wires; the same
    channels follow the adjoint gates. The output is the simulated all-zero
    probability. This is an exact mixed-state channel calculation (not a
    hardware model or a noisy approximation); it exists to make the paired
    3-seed diagnostic tractable. Tests compare it numerically with PennyLane.
    """
    p = float(noise_cfg.p_depolarizing)
    if (noise_cfg.p_phase_damping != 0 or noise_cfg.p_amplitude_damping != 0
            or noise_cfg.p_readout_error != 0 or noise_cfg.n_shots != 0):
        raise ValueError("fast density simulator supports depolarizing-only, analytic channels")
    left = np.asarray(X1, dtype=np.float64)
    right = left if X2 is None else np.asarray(X2, dtype=np.float64)
    if (left.ndim != 2 or right.ndim != 2 or left.shape[1] != 4
            or right.shape[1] != 4 or not np.isfinite(left).all()
            or not np.isfinite(right).all()):
        raise ValueError("X1 and X2 must be finite matrices with exactly four features")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    symmetric = X2 is None
    n, m = len(left), len(right)
    result = np.zeros((n, m), dtype=np.float64)
    if symmetric:
        pair_i, pair_j = np.triu_indices(n)
    else:
        pair_i, pair_j = np.indices((n, m)).reshape(2, -1)
    dim = 16
    basis = np.arange(dim)
    bit_masks = [1 << (3 - wire) for wire in range(4)]
    bits = [((basis & mask) != 0).astype(np.int8) for mask in bit_masks]
    pair0 = [np.flatnonzero(v == 0) for v in bits]
    pair1 = [np.flatnonzero(v == 1) for v in bits]
    perm = [basis ^ mask for mask in bit_masks]
    p2 = min(2.0 * p, 1.0)
    started = time.perf_counter()

    def apply_ry(rho: np.ndarray, wire: int, theta: np.ndarray) -> np.ndarray:
        c = np.cos(theta / 2.0)[:, None, None]
        s = np.sin(theta / 2.0)[:, None, None]
        i0, i1 = pair0[wire], pair1[wire]
        out = np.empty_like(rho)
        r0, r1 = rho[:, i0, :], rho[:, i1, :]
        out[:, i0, :] = c * r0 - s * r1
        out[:, i1, :] = s * r0 + c * r1
        c0, c1 = out[:, :, i0].copy(), out[:, :, i1].copy()
        out[:, :, i0] = c * c0 - s * c1
        out[:, :, i1] = s * c0 + c * c1
        return out

    def apply_depolarizing(rho: np.ndarray, wire: int, rate: float) -> np.ndarray:
        if rate <= 0:
            return rho
        if rate >= 1:
            rate = 1.0
        flipped = rho[:, perm[wire], :][:, :, perm[wire]]
        z = 1.0 - 2.0 * bits[wire]
        zprod = z[:, None] * z[None, :]
        # X rho X, Y rho Y, and Z rho Z in PennyLane's qubit depolarizing channel.
        y_term = zprod[None, :, :] * flipped
        z_term = zprod[None, :, :] * rho
        return (1.0 - rate) * rho + (rate / 3.0) * (flipped + y_term + z_term)

    def apply_zz(rho: np.ndarray, wi: int, wj: int,
                 theta: np.ndarray, adjoint: bool = False) -> np.ndarray:
        zi = 1.0 - 2.0 * bits[wi]
        zj = 1.0 - 2.0 * bits[wj]
        eigen = zi * zj
        sign = 1.0 if adjoint else -1.0
        phase = np.exp((sign * 0.5j) * theta[:, None] * eigen[None, :])
        return rho * phase[:, :, None] * phase.conj()[:, None, :]

    for offset in range(0, len(pair_i), chunk_size):
        pi = pair_i[offset:offset + chunk_size]
        pj = pair_j[offset:offset + chunk_size]
        x1, x2 = left[pi], right[pj]
        rho = np.zeros((len(pi), dim, dim), dtype=np.complex128)
        rho[:, 0, 0] = 1.0
        # U(x2): two [RY layer, ring ZZ layer] blocks.
        for _ in range(2):
            for wire in range(4):
                rho = apply_ry(rho, wire, x2[:, wire])
                rho = apply_depolarizing(rho, wire, p)
            for wire in range(4):
                other = (wire + 1) % 4
                rho = apply_zz(rho, wire, other, x2[:, wire] * x2[:, other])
                rho = apply_depolarizing(rho, wire, p2)
                rho = apply_depolarizing(rho, other, p2)
        # U(x1)^dagger: reverse ring-edge order and negate the rotation angles.
        for _ in range(2):
            for wire in range(3, -1, -1):
                other = (wire + 1) % 4
                rho = apply_zz(
                    rho, wire, other, x1[:, wire] * x1[:, other], adjoint=True
                )
                rho = apply_depolarizing(rho, wire, p2)
                rho = apply_depolarizing(rho, other, p2)
            for wire in range(4):
                rho = apply_ry(rho, wire, -x1[:, wire])
                rho = apply_depolarizing(rho, wire, p)
        values = np.real(rho[:, 0, 0])
        result[pi, pj] = values
        if symmetric:
            result[pj, pi] = values
    return result, time.perf_counter() - started

