import numpy as np
import pytest

from src.e6_nystrom import (effective_rank, feature_map_unitary,
                            nystrom_features, overlap_outcome_distributions)


def test_nystrom_transform_uses_only_fixed_landmarks_and_is_psd():
    landmarks = np.array([[0.0], [1.0], [2.0]])
    X = np.array([[0.25], [1.5]])

    def kernel(a, b):
        return float(np.exp(-((a - b) ** 2).sum()))

    features, info = nystrom_features(X, landmarks, kernel)
    gram = features @ features.T
    assert features.shape == (2, 3)
    assert np.linalg.eigvalsh(gram).min() >= -1e-10
    assert info["landmark_count"] == 3
    assert info["negative_eigenvalue_count"] == 0
    assert effective_rank(gram) <= 2.0 + 1e-9


def test_nystrom_rejects_invalid_or_degenerate_landmarks():
    with pytest.raises(ValueError, match="finite"):
        nystrom_features(np.array([[np.nan]]), np.array([[0.0]]), lambda a, b: 1.0)
    with pytest.raises(ValueError, match="no positive eigenvalues"):
        nystrom_features(np.array([[0.0]]), np.array([[0.0]]), lambda a, b: 0.0)


def test_dense_feature_map_matches_pennylane_overlap_distribution():
    from src.quantum_kernel import build_clean_kernel_circuit

    x = np.array([0.2, 0.7, 1.1, 2.0])
    y = np.array([1.4, 0.1, 2.3, 0.8])
    Ux, Uy = feature_map_unitary(x), feature_map_unitary(y)
    dense = np.abs(Ux.conj().T @ Uy[:, 0]) ** 2
    qnode = build_clean_kernel_circuit()
    expected = np.asarray(qnode(x, y), dtype=float)
    assert np.allclose(dense, expected, atol=1e-9, rtol=1e-8)

    forward, reverse = overlap_outcome_distributions(x[None, :], y[None, :])
    assert np.allclose(forward[0, 0], expected, atol=1e-9, rtol=1e-8)
    assert np.allclose(reverse[0, 0], qnode(y, x), atol=1e-9, rtol=1e-8)
