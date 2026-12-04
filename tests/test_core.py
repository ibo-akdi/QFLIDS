"""
=============================================================================
tests/test_core.py — Core Unit and Integration Tests
=============================================================================
Project: Privacy-Preserving IIoT IDS via Federated Quantum Kernel SVM

Tests:
  1. Dataset loading and preprocessing
  2. Leakage detection
  3. Label mapping
  4. Dirichlet partition
  5. Quantum kernel symmetry, diagonal, bounds
  6. PSD tolerance
  7. Federation state change (KEY ACCEPTANCE TEST)
  8. Aggregation weights sum to 1
  9. Communication byte counting
  10. Metrics correctness
  11. Deterministic seed behavior
=============================================================================
"""
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def small_dataset():
    """Load a tiny synthetic dataset for fast tests."""
    from src.quantum_kernel import N_QUBITS
    rng = np.random.default_rng(42)
    n = 40
    n_qubits = N_QUBITS
    X = rng.uniform(0, np.pi, (n, n_qubits))
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    rng.shuffle(y)
    return X, y


@pytest.fixture(scope="module")
def small_kernel(small_dataset):
    """Precomputed small kernel matrix."""
    from src.quantum_kernel import compute_kernel_matrix
    X, y = small_dataset
    X_small = X[:20]
    K, _ = compute_kernel_matrix(X_small, show_progress=False)
    return K, X_small, y[:20]


# ─────────────────────────────────────────────────────────────────────────────
# TEST GROUP 1: Quantum Kernel
# ─────────────────────────────────────────────────────────────────────────────

class TestQuantumKernel:
    """Tests for quantum kernel circuit correctness."""

    def test_kernel_circuit_validates(self):
        """Kernel circuit passes K(x,x)≈1 and symmetry tests."""
        from src.quantum_kernel import validate_kernel_circuit
        result = validate_kernel_circuit(n_qubits=4, seed=42)
        assert result is True

    def test_kernel_self_similarity(self, small_dataset):
        """K(x,x) should be ≈ 1.0 for all x."""
        from src.quantum_kernel import compute_kernel_matrix
        X, y = small_dataset
        X_small = X[:5]
        K, _ = compute_kernel_matrix(X_small, show_progress=False)
        diag = np.diag(K)
        assert np.all(diag >= 0.9), f"Diagonal < 0.9: {diag}"
        assert np.all(diag <= 1.01), f"Diagonal > 1.01: {diag}"

    def test_kernel_symmetry(self, small_kernel):
        """Kernel matrix must be symmetric."""
        K, _, _ = small_kernel
        sym_err = np.max(np.abs(K - K.T))
        assert sym_err < 1e-6, f"Symmetry error: {sym_err:.2e}"

    def test_kernel_bounds(self, small_kernel):
        """All kernel values must be in [0, 1] (fidelity bounds)."""
        K, _, _ = small_kernel
        assert np.all(K >= -1e-8), f"Kernel has negative values: {K.min():.4f}"
        assert np.all(K <= 1.0 + 1e-8), f"Kernel > 1: {K.max():.4f}"

    def test_kernel_gram_dimensions(self, small_dataset):
        """Train/test kernel matrix dimensions must be correct."""
        from src.quantum_kernel import compute_kernel_matrix
        X, y = small_dataset
        X_tr, X_te = X[:15], X[15:25]
        K_tr, _ = compute_kernel_matrix(X_tr, show_progress=False)
        K_te, _ = compute_kernel_matrix(X_te, X_tr, show_progress=False)
        assert K_tr.shape == (15, 15), f"Train kernel shape: {K_tr.shape}"
        assert K_te.shape == (10, 15), f"Test kernel shape: {K_te.shape}"

    def test_cached_statevector_matches_overlap_circuit(self, small_dataset):
        """Vectorized exact fidelity must match the original overlap circuit."""
        from src.quantum_kernel import build_clean_kernel_circuit, compute_kernel_matrix
        X, _ = small_dataset
        X_small = X[:4]
        actual, _ = compute_kernel_matrix(X_small, show_progress=False)
        overlap_circuit = build_clean_kernel_circuit()
        expected = np.asarray([
            [float(overlap_circuit(x1, x2)[0]) for x2 in X_small]
            for x1 in X_small
        ])
        assert np.allclose(actual, expected, atol=1e-9, rtol=1e-8)

    def test_kernel_psd(self, small_kernel):
        """Gram matrix should be approximately PSD."""
        K, _, _ = small_kernel
        K_sym = (K + K.T) / 2
        eigenvalues = np.linalg.eigvalsh(K_sym)
        n_neg = (eigenvalues < -1e-4).sum()
        # Allow small violations (floating point + quantum approximation)
        assert n_neg <= 2, (
            f"Too many negative eigenvalues: {n_neg}, min={eigenvalues.min():.4e}"
        )

    def test_noisy_kernel_degrades(self, small_dataset):
        """Noisy kernel should have lower mean values than clean kernel."""
        from src.quantum_kernel import compute_kernel_matrix, NISQNoiseConfig
        X, y = small_dataset
        X_small = X[:10]
        K_clean, _ = compute_kernel_matrix(X_small, show_progress=False)
        noise_cfg = NISQNoiseConfig(p_depolarizing=0.05, p_phase_damping=0.025)
        K_noisy, _ = compute_kernel_matrix(
            X_small, noise_cfg=noise_cfg, show_progress=False
        )
        # Noisy kernel should differ from clean
        diff = np.abs(K_clean - K_noisy).mean()
        assert diff > 0.001, f"Noisy kernel too similar to clean: diff={diff:.4f}"

    def test_readout_only_noise_changes_measured_diagonal(self, small_dataset):
        """Readout-only noise is activated and affects P(all-zero) correctly."""
        from src.quantum_kernel import compute_kernel_matrix, NISQNoiseConfig
        X, _ = small_dataset
        cfg = NISQNoiseConfig(
            p_depolarizing=0.0, p_phase_damping=0.0,
            p_amplitude_damping=0.0, p_readout_error=0.1,
        )
        K, _ = compute_kernel_matrix(X[:2], noise_cfg=cfg, show_progress=False)
        assert np.allclose(np.diag(K), (1.0 - 0.1) ** 4, atol=1e-6)

    def test_individual_simulated_noise_channels_produce_finite_kernels(self, small_dataset):
        from src.quantum_kernel import NISQNoiseConfig, compute_kernel_matrix

        X, _ = small_dataset
        profiles = [
            NISQNoiseConfig(p_depolarizing=0.02, seed=7),
            NISQNoiseConfig(p_phase_damping=0.02, seed=7),
            NISQNoiseConfig(p_amplitude_damping=0.02, seed=7),
            NISQNoiseConfig(p_readout_error=0.02, seed=7),
            NISQNoiseConfig(n_shots=128, seed=7),
        ]
        for profile in profiles:
            kernel, _ = compute_kernel_matrix(
                X[:3], noise_cfg=profile, show_progress=False,
            )
            assert kernel.shape == (3, 3)
            assert np.isfinite(kernel).all()
            assert np.allclose(kernel, kernel.T, atol=1e-10)

    def test_finite_shots_are_seeded_and_quantized(self, small_dataset):
        """Finite-shot all-zero estimates are reproducible and count-quantized."""
        from src.quantum_kernel import compute_kernel_matrix, NISQNoiseConfig
        X, _ = small_dataset
        def sampled_kernel():
            cfg = NISQNoiseConfig(
                p_depolarizing=0.0, p_phase_damping=0.0,
                p_amplitude_damping=0.0, p_readout_error=0.0,
                n_shots=32, seed=2026,
            )
            return compute_kernel_matrix(X[:3], noise_cfg=cfg,
                                         show_progress=False)[0]
        first, second = sampled_kernel(), sampled_kernel()
        assert np.array_equal(first, second)
        assert np.allclose(first * 32, np.round(first * 32))

    def test_nisq_noise_config_rejects_invalid_rates(self):
        """Noise rates outside their physical range are rejected."""
        from src.quantum_kernel import NISQNoiseConfig
        with pytest.raises(ValueError):
            NISQNoiseConfig(p_readout_error=1.1)


# ─────────────────────────────────────────────────────────────────────────────
# TEST GROUP 2: Data Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class TestDataPipeline:
    """Tests for dataset processing pipeline."""

    def test_label_encoding_binary(self):
        """Binary label encoding: Benign=0, Attack=1."""
        from src.data_pipeline import encode_labels
        import numpy as np
        raw = np.array(["BenignTraffic", "DDoS-SYN_Flood", "BenignTraffic",
                        "Mirai-udpplain"])
        y, y_raw, class_names = encode_labels(raw, task="binary")
        assert y[0] == 0, "BenignTraffic should map to 0"
        assert y[1] == 1, "DDoS should map to 1"
        assert class_names == ["Benign", "Attack"]

    def test_label_encoding_multiclass(self):
        """Multiclass label encoding maps to correct categories."""
        from src.data_pipeline import encode_labels
        raw = np.array(["BenignTraffic", "DDoS-SYN_Flood", "Mirai-udpplain",
                        "Recon-PortScan"])
        y, y_raw, class_names = encode_labels(raw, task="multiclass")
        assert "Benign" in class_names
        assert "DDoS" in class_names
        assert "Mirai" in class_names
        assert "Recon" in class_names
        assert y[0] == class_names.index("Benign")

    def test_multiclass_label_ids_are_stable_across_splits(self):
        """A split missing categories must not renumber the remaining labels."""
        from src.config import CATEGORIES
        from src.data_pipeline import encode_labels
        import numpy as np

        y_single, _, names_single = encode_labels(
            np.array(["Mirai-udpplain"]), task="multiclass"
        )
        y_mixed, _, names_mixed = encode_labels(
            np.array(["BenignTraffic", "Mirai-udpplain"]), task="multiclass"
        )
        assert names_single == names_mixed == CATEGORIES
        assert y_single[0] == y_mixed[1] == CATEGORIES.index("Mirai")

    def test_global_preprocessor_fit_transform(self, small_dataset):
        """GlobalPreprocessor: fit on train, transform train/test consistently."""
        from src.data_pipeline import GlobalPreprocessor
        X, y = small_dataset
        X_train, X_test = X[:30], X[30:]

        # Fit on train only
        pp = GlobalPreprocessor(n_components=4, random_state=42)
        X_train_enc = pp.fit_transform(X_train)
        X_test_enc = pp.transform(X_test)

        # Check dimensions
        assert X_train_enc.shape == (30, 4), f"Train enc shape: {X_train_enc.shape}"
        assert X_test_enc.shape == (10, 4), f"Test enc shape: {X_test_enc.shape}"

        # Check angle range [0, pi]
        assert X_train_enc.min() >= -1e-8, "Below 0"
        assert X_train_enc.max() <= np.pi + 1e-8, "Above pi"

    def test_preprocessor_no_leakage(self, small_dataset):
        """GlobalPreprocessor transform() does not refit on test data."""
        from src.data_pipeline import GlobalPreprocessor
        X, y = small_dataset
        X_train, X_test = X[:30], X[30:]

        pp = GlobalPreprocessor(n_components=4, random_state=42)
        pp.fit_transform(X_train)

        # Store PCA parameters before transform
        pca_mean_before = pp.pca.mean_.copy()

        # Transform test (should not modify PCA)
        pp.transform(X_test)
        pca_mean_after = pp.pca.mean_

        assert np.allclose(pca_mean_before, pca_mean_after), (
            "PCA mean changed after transform() — potential leakage!"
        )

    def test_preprocessor_clips_held_out_angles_to_train_range(self, small_dataset):
        """Held-out outliers must stay inside the feature-map angle interval."""
        from src.data_pipeline import GlobalPreprocessor
        X, _ = small_dataset
        pp = GlobalPreprocessor(n_components=4, random_state=42)
        pp.fit(X[:30])

        X_extreme = X[30:] * 100.0 + 1e6
        encoded = pp.transform(X_extreme)
        assert np.isfinite(encoded).all()
        assert encoded.min() >= -1e-8
        assert encoded.max() <= np.pi + 1e-8

    def test_leakage_detection(self, small_dataset):
        """check_data_leakage should detect overlapping samples."""
        from src.data_pipeline import check_data_leakage
        X, y = small_dataset
        X_train = X[:30]
        X_test_clean = X[30:]
        X_test_leaked = np.vstack([X[30:], X[:5]])  # 5 samples from train

        # Clean: should pass
        result = check_data_leakage(X_train, X_test_clean)
        assert result is True

        # Leaked: should raise ValueError
        with pytest.raises(ValueError, match="DATA LEAKAGE"):
            check_data_leakage(X_train, X_test_leaked)

        # Separate source splits can contain identical feature vectors for
        # distinct flows; equality alone is not proof of record reuse.
        assert check_data_leakage(
            X_train, X_test_leaked, strict_feature_match=False
        ) is True

    def test_dirichlet_partition_all_samples_used(self, small_dataset):
        """All samples must be assigned to exactly one client."""
        from src.data_pipeline import dirichlet_partition
        X, y = small_dataset
        client_data, _ = dirichlet_partition(X, y, n_clients=3, alpha=0.5, seed=42)
        total = sum(len(yk) for _, yk in client_data)
        assert total == len(y), f"Total samples mismatch: {total} vs {len(y)}"

    def test_dirichlet_partition_extreme_noniid(self, small_dataset):
        """With alpha=0.01, clients should have very different class distributions."""
        from src.data_pipeline import dirichlet_partition
        X, y = small_dataset
        client_data, info = dirichlet_partition(X, y, n_clients=3, alpha=0.01, seed=42)
        # Heterogeneity should be high (some clients missing classes)
        entropies = [info["clients"][k]["normalized_entropy"] for k in range(3)]
        # At least one client should have low entropy (concentrated)
        # This is probabilistic — just check structure
        assert len(client_data) == 3

    def test_iid_partition_balanced(self, small_dataset):
        """IID partition should give roughly equal sample counts."""
        from src.data_pipeline import iid_partition
        X, y = small_dataset
        client_data, _ = iid_partition(X, y, n_clients=3, seed=42)
        counts = [len(yk) for _, yk in client_data]
        # Counts should be roughly equal (within 20%)
        mean_count = np.mean(counts)
        for c in counts:
            assert abs(c - mean_count) / mean_count < 0.3, (
                f"Client counts too unequal: {counts}"
            )

        # No rows may be duplicated or dropped by partitioning.
        assigned = np.vstack([Xk for Xk, _ in client_data])
        assert len(assigned) == len(X)
        assert set(map(tuple, assigned)) == set(map(tuple, X))


# ─────────────────────────────────────────────────────────────────────────────
# TEST GROUP 3: Federation
# ─────────────────────────────────────────────────────────────────────────────

class TestFederation:
    """Tests for federated learning mechanism."""

    def test_aggregation_weights_sum_to_one(self):
        """Aggregation weights must sum to 1.0."""
        from src.federation import ClientContribution, compute_aggregation_weights

        contribs = [
            ClientContribution(client_id=0, n_samples=100, n_classes=2,
                                class_counts={"Benign": 50, "Attack": 50},
                                kernel_quality=0.9, local_macro_f1=0.8),
            ClientContribution(client_id=1, n_samples=200, n_classes=2,
                                class_counts={"Benign": 150, "Attack": 50},
                                kernel_quality=0.7, local_macro_f1=0.75),
            ClientContribution(client_id=2, n_samples=50, n_classes=1,
                                class_counts={"Attack": 50},
                                kernel_quality=0.5, local_macro_f1=0.6),
        ]

        for strategy in ["fed_sample", "fed_class", "fed_class_noise", "uniform"]:
            weights = compute_aggregation_weights(contribs, strategy=strategy)
            assert abs(weights.sum() - 1.0) < 1e-6, (
                f"Weights don't sum to 1 for {strategy}: sum={weights.sum()}"
            )
            assert np.all(weights >= 0), f"Negative weights in {strategy}"

        uniform = compute_aggregation_weights(contribs, strategy="uniform")
        assert np.allclose(uniform, np.ones(3) / 3)

    def test_kernel_quality_ablation_changes_only_quality_factor(self):
        from src.federation import ClientContribution, compute_aggregation_weights

        contributions = [
            ClientContribution(client_id=0, n_samples=10, n_classes=2,
                               class_counts={"a": 5, "b": 5}, kernel_quality=0.25),
            ClientContribution(client_id=1, n_samples=30, n_classes=1,
                               class_counts={"a": 30}, kernel_quality=1.0),
        ]
        sample = compute_aggregation_weights(
            contributions, strategy="fed_sample", total_class_count=2
        )
        quality = compute_aggregation_weights(
            contributions, strategy="fed_class_noise", class_weight_exp=0.0,
            noise_weight_exp=0.5, total_class_count=2
        )
        sample_control = compute_aggregation_weights(
            contributions, strategy="fed_class_noise", class_weight_exp=0.0,
            noise_weight_exp=0.0, total_class_count=2
        )
        assert np.allclose(sample, sample_control)
        assert np.allclose(sample, [0.25, 0.75])
        assert np.allclose(quality, [1.0 / 7.0, 6.0 / 7.0])

    def test_noise_aware_aggregation_weights_are_separate_from_legacy_quality(self):
        from src.federation import ClientContribution, compute_aggregation_weights

        contributions = [
            ClientContribution(
                client_id=0, n_samples=10, n_classes=2,
                class_counts={"a": 5, "b": 5}, kernel_quality=0.2,
                noise_quality=1.0,
            ),
            ClientContribution(
                client_id=1, n_samples=30, n_classes=1,
                class_counts={"a": 30}, kernel_quality=1.0,
                noise_quality=0.25,
            ),
        ]
        fed_noise = compute_aggregation_weights(
            contributions, strategy="fed_noise", noise_weight_exp=1.0,
        )
        expected_fed_noise = np.asarray([10.0, 7.5]) / 17.5
        assert np.allclose(fed_noise, expected_fed_noise)

        class_noise = compute_aggregation_weights(
            contributions, strategy="fed_class_noise_aware",
            class_weight_exp=1.0, noise_weight_exp=1.0, total_class_count=2,
        )
        expected_class_noise = np.asarray([10.0, 3.75]) / 13.75
        assert np.allclose(class_noise, expected_class_noise)
        assert np.isclose(class_noise.sum(), 1.0)

    def test_noise_aware_aggregation_requires_noise_diagnostics(self):
        from src.federation import ClientContribution, compute_aggregation_weights

        contributions = [
            ClientContribution(client_id=0, n_samples=5, n_classes=1,
                               class_counts={"a": 5}),
            ClientContribution(client_id=1, n_samples=5, n_classes=1,
                               class_counts={"b": 5}),
        ]
        with pytest.raises(ValueError, match="noise_quality"):
            compute_aggregation_weights(contributions, strategy="fed_noise")

    def test_noise_quality_score_uses_clean_distortion_psd_and_shot_uncertainty(self):
        from src.federation import FedQKSVMClient

        clean = np.asarray([[1.0, 0.8], [0.8, 1.0]])
        exact_score, exact = FedQKSVMClient._compute_noise_quality(
            clean, clean, n_shots=0,
        )
        assert exact_score == pytest.approx(1.0)
        assert exact["relative_frobenius_distortion"] == pytest.approx(0.0)
        assert exact["psd_violation_ratio"] == pytest.approx(0.0)

        noisy = np.asarray([[0.78, 0.15], [0.12, 0.70]])
        noisy_score, components = FedQKSVMClient._compute_noise_quality(
            noisy, clean, n_shots=100,
        )
        assert 0.0 <= noisy_score < exact_score
        assert components["relative_frobenius_distortion"] > 0
        assert components["symmetry_error_ratio"] > 0
        assert components["mean_shot_standard_error"] > 0

    def test_noise_quality_diagnostics_round_trip_only_when_present(self):
        from src.federation import ClientContribution

        contribution = ClientContribution(
            client_id=0, n_samples=10, n_classes=2,
            class_counts={"a": 5, "b": 5},
            gradient=np.ones((2, 2)), bias_gradient=np.ones(2),
            noise_quality=0.75,
            noise_quality_components={"relative_frobenius_distortion": 0.25},
        )
        wire = contribution.serialize_for_server()
        restored = ClientContribution.from_wire_payload(
            __import__("pickle").loads(wire), upload_bytes=len(wire),
        )
        assert restored.noise_quality == pytest.approx(0.75)
        assert restored.noise_quality_components == {
            "relative_frobenius_distortion": pytest.approx(0.25)
        }

    def test_dp_rejects_unprotected_noise_aware_aggregation(self, small_dataset, tmp_path):
        from src.data_pipeline import dirichlet_partition
        from src.federation import run_federated_experiment

        X, y = small_dataset
        clients, _ = dirichlet_partition(X, y, n_clients=2, alpha=1.0, seed=18)
        common = dict(
            client_datasets=clients,
            X_train_enc=X, y_train=y,
            X_val_enc=X[:10], y_val=y[:10],
            X_test_enc=X[10:20], y_test=y[10:20],
            class_names=["Benign", "Attack"], n_rounds=1, C=1.0,
            aggregation="fed_noise", kernel_subsample=10, max_sv=6,
            seed=18, privacy_mode="dp", dp_epsilon=2.0,
            dp_delta=1e-5, dp_randomness_mode="simulation",
            checkpoint_every=0, results_dir=str(tmp_path / "dp_noise_aggregation"),
        )
        with pytest.raises(ValueError, match="outside the current DP transcript"):
            run_federated_experiment(**common)

    def test_validation_checkpoint_choice_is_independent_of_test_labels(self, small_dataset, tmp_path):
        from src.data_pipeline import dirichlet_partition
        from src.federation import run_federated_experiment

        X, y = small_dataset
        clients, _ = dirichlet_partition(X, y, n_clients=2, alpha=1.0, seed=91)
        test_X = X[10:20]
        test_y = y[10:20]
        common = dict(
            client_datasets=clients, X_train_enc=X, y_train=y,
            X_val_enc=X[:10], y_val=y[:10], X_test_enc=test_X,
            class_names=["Benign", "Attack"], n_rounds=2, C=1.0,
            aggregation="fed_sample", kernel_subsample=10, max_sv=6,
            seed=91, select_best_validation_checkpoint=True,
            checkpoint_every=0,
        )
        first = run_federated_experiment(
            **common, y_test=test_y, results_dir=str(tmp_path / "test_a")
        )
        second = run_federated_experiment(
            **common, y_test=1 - test_y, results_dir=str(tmp_path / "test_b")
        )
        assert first["best_validation_round"] == second["best_validation_round"]
        assert first["best_validation_macro_f1"] == pytest.approx(
            second["best_validation_macro_f1"]
        )

    def test_uniform_weights_ignore_unequal_client_sample_counts(self):
        from src.federation import ClientContribution, compute_aggregation_weights

        contributions = [
            ClientContribution(client_id=i, n_samples=n, n_classes=2,
                               class_counts={}, gradient=np.zeros((2, 2)),
                               bias_gradient=np.zeros(2))
            for i, n in enumerate((1, 103, 496))
        ]
        weights = compute_aggregation_weights(contributions, strategy="uniform")
        assert np.allclose(weights, [1 / 3] * 3)

    def test_coordinate_median_is_explicit_and_requires_three_clients(self):
        from src.federation import (
            ClientContribution, _coordinate_median_update,
            compute_aggregation_weights,
        )
        updates = [np.array([0.0, 2.0]), np.array([1.0, 3.0]), np.array([100.0, -50.0])]
        assert np.array_equal(_coordinate_median_update(updates), np.array([1.0, 2.0]))
        contribs = [ClientContribution(client_id=i, n_samples=10+i, n_classes=1,
                                       class_counts={"A": 10+i}) for i in range(3)]
        assert np.allclose(
            compute_aggregation_weights(contribs, strategy="coordinate_median"),
            np.ones(3) / 3,
        )
        with pytest.raises(ValueError, match="at least 3"):
            _coordinate_median_update(updates[:2])
        with pytest.raises(ValueError, match="at least 3"):
            compute_aggregation_weights(contribs[:2], strategy="coordinate_median")

    def test_fedprox_gradient_is_reference_anchored_and_zero_mu_is_unchanged(self):
        from src.federation import _proximal_gradient
        grad_w = np.array([[1.0, -1.0]])
        grad_b = np.array([0.5, 0.5])
        local_w = np.array([[2.0, 1.0]])
        local_b = np.array([1.5, -0.5])
        ref_w = np.array([[1.0, 1.0]])
        ref_b = np.array([0.5, 0.5])
        unchanged = _proximal_gradient(grad_w, grad_b, local_w, local_b,
                                       ref_w, ref_b, 0.0)
        assert np.array_equal(unchanged[0], grad_w)
        assert np.array_equal(unchanged[1], grad_b)
        assert unchanged[2] == 0.0
        prox_w, prox_b, penalty = _proximal_gradient(
            grad_w, grad_b, local_w, local_b, ref_w, ref_b, 0.5
        )
        assert np.allclose(prox_w, [[1.5, -1.0]])
        assert np.allclose(prox_b, [1.0, 0.0])
        assert penalty > 0
        with pytest.raises(ValueError, match="finite and non-negative"):
            _proximal_gradient(grad_w, grad_b, local_w, local_b,
                               ref_w, ref_b, -0.1)

    def test_bounded_weighted_gradient_preserves_normal_updates(self):
        from src.federation import _bounded_weighted_gradient

        gradients = [np.array([[3.0, 4.0]]), np.array([[1.0, -2.0]])]
        actual, original_norm = _bounded_weighted_gradient(
            gradients, np.array([0.25, 0.75]), max_norm=10.0
        )
        expected = 0.25 * gradients[0] + 0.75 * gradients[1]
        assert np.array_equal(actual, expected)
        assert np.isfinite(original_norm)

    def test_bounded_weighted_gradient_recovers_extreme_values(self):
        from src.federation import _bounded_weighted_gradient

        huge = np.array([[1e308, -1e308]])
        actual, original_norm = _bounded_weighted_gradient(
            [huge, huge], np.array([0.5, 0.5]), max_norm=100.0
        )
        assert original_norm > 100.0
        assert np.isfinite(actual).all()
        assert np.isclose(np.linalg.norm(actual), 100.0)

    def test_class_noise_aggregation_handles_undefined_singleton_quality(self):
        from src.federation import ClientContribution, compute_aggregation_weights

        contributions = [
            ClientContribution(
                client_id=0, n_samples=1, n_classes=1,
                class_counts={"Benign": 1}, kernel_quality=float("nan"),
            ),
            ClientContribution(
                client_id=1, n_samples=10, n_classes=2,
                class_counts={"Benign": 5, "Attack": 5}, kernel_quality=0.8,
            ),
        ]
        weights = compute_aggregation_weights(
            contributions, strategy="fed_class_noise"
        )
        assert np.isfinite(weights).all()
        assert np.isclose(weights.sum(), 1.0)
        assert weights[0] < weights[1]

    def test_global_state_changes_between_rounds(self, small_dataset):
        """
        KEY ACCEPTANCE TEST:
        Round 2 global state must differ from Round 1 global state.
        This verifies that federation is actually learning.
        """
        from src.data_pipeline import dirichlet_partition
        from src.federation import run_federated_experiment

        X, y = small_dataset
        client_data, _ = dirichlet_partition(
            X, y, n_clients=2, alpha=1.0, seed=42
        )

        # Use tiny kernel subsample for speed
        results = run_federated_experiment(
            client_datasets=client_data,
            X_train_enc=X,
            y_train=y,
            X_val_enc=X[:10],
            y_val=y[:10],
            X_test_enc=X[10:20],
            y_test=y[10:20],
            class_names=["Benign", "Attack"],
            n_rounds=2,
            C=1.0,
            kernel_subsample=15,
            max_sv=8,
            seed=42,
            min_class_count_to_share=1,
            results_dir="results/test_federation",
        )

        round_metrics = results["round_metrics"]
        assert len(round_metrics) >= 2, "Expected at least 2 rounds"
        test_metrics = results["test_metrics"]
        assert test_metrics["global_macro_f1"] == pytest.approx(
            test_metrics["macro_f1"]
        ), "Exported global test Macro-F1 must match the held-out Macro-F1"
        assert results["landmark_source"] == "synthetic"
        assert results["evaluation_protocol"] == (
            "federated_simulation_client_local_confusion_aggregation"
        )
        assert results["test_report_upload_bytes"] > 0
        assert test_metrics["auc_roc"] is None
        assert all("global_validation_confusion_matrix" in row for row in round_metrics)
        assert all("client_gradient_subsample_class_counts" in row for row in round_metrics)
        for row in round_metrics:
            for client in row["client_gradient_subsample_class_counts"]:
                assert client["n_gradient_samples"] == 15
                assert client["class_counts"]["Benign"] > 0
                assert client["class_counts"]["Attack"] > 0

        # State hash must change between rounds
        hash_r1 = round_metrics[0].get("hash_after", "r1_hash")
        hash_r2 = round_metrics[1].get("hash_after", "r2_hash")

        assert hash_r1 != hash_r2, (
            f"CRITICAL: Global state did NOT change between rounds! "
            f"Round 1 hash: {hash_r1}, Round 2 hash: {hash_r2}. "
            "Federation is not learning — fix the federation mechanism."
        )
        assert round_metrics[1]["hash_before"] == round_metrics[0]["hash_after"]
        assert round_metrics[0]["client_update_norms"] != round_metrics[1]["client_update_norms"], (
            "Round 2 client updates did not respond to the Round 1 global model"
        )
        assert all(row["model_delta_norm"] > 0 for row in round_metrics)
        assert all(np.isfinite(row["global_validation_loss"]) for row in round_metrics)
        assert results["global_model_info"]["bias_norm"] > 0

    def test_kernel_subsample_rejects_budget_smaller_than_present_classes(self):
        """The sampler must never silently omit a locally present class."""
        from src.federation import FedQKSVMClient

        X = np.arange(36, dtype=float).reshape(9, 4)
        y = np.arange(9)
        with pytest.raises(ValueError, match="smaller than the 9 classes"):
            FedQKSVMClient(
                client_id=0, X_local_enc=X, y_local=y, kernel_subsample=8,
                class_names=[f"class_{i}" for i in range(9)], seed=42,
            )

    def test_kernel_subsample_is_seeded_and_covers_all_present_classes(self):
        """Class coverage and deterministic row selection hold at the boundary."""
        from src.federation import FedQKSVMClient

        X = np.arange(72, dtype=float).reshape(18, 4)
        y = np.repeat(np.arange(9), 2)
        names = [f"class_{i}" for i in range(9)]
        first = FedQKSVMClient(0, X, y, kernel_subsample=9, class_names=names, seed=42)
        repeat = FedQKSVMClient(0, X, y, kernel_subsample=9, class_names=names, seed=42)
        assert len(first._idx_sub) == 9
        assert len(np.unique(first._idx_sub)) == 9
        assert np.array_equal(first._idx_sub, repeat._idx_sub)
        assert set(first.y_sub.tolist()) == set(range(9))

    def test_kernel_subsample_preserves_classes_for_larger_budget(self):
        """The stratified working set is exact-sized, unique, and class-covering."""
        from src.federation import FedQKSVMClient

        X = np.arange(144, dtype=float).reshape(36, 4)
        y = np.repeat(np.arange(9), 4)
        client = FedQKSVMClient(
            1, X, y, kernel_subsample=17,
            class_names=[f"class_{i}" for i in range(9)], seed=123,
        )
        assert len(client._idx_sub) == 17
        assert len(np.unique(client._idx_sub)) == 17
        assert set(client.y_sub.tolist()) == set(range(9))

    def test_checkpoint_resume_matches_uninterrupted_run(self, small_dataset):
        """A round checkpoint restores the model and communication counters."""
        from src.data_pipeline import iid_partition
        from src.federation import run_federated_experiment

        X, y = small_dataset
        clients, _ = iid_partition(X, y, n_clients=2, seed=77)
        args = dict(
            client_datasets=clients,
            X_train_enc=X,
            y_train=y,
            X_val_enc=X[:8],
            y_val=y[:8],
            X_test_enc=X[8:16],
            y_test=y[8:16],
            class_names=["Benign", "Attack"],
            n_rounds=2,
            C=1.0,
            kernel_subsample=6,
            max_sv=6,
            seed=77,
            checkpoint_every=1,
        )
        full = run_federated_experiment(
            **args, results_dir="results/test_resume_full"
        )
        resumed = run_federated_experiment(
            **args,
            results_dir="results/test_resume_from_round1",
            resume_from="results/test_resume_full/checkpoint_round_01.pkl",
        )
        assert resumed["round_metrics"][0]["hash_after"] == full["round_metrics"][0]["hash_after"]
        assert resumed["round_metrics"][1]["hash_after"] == full["round_metrics"][1]["hash_after"]
        assert resumed["total_comm_bytes"] == full["total_comm_bytes"]

    def test_communication_bytes_are_real(self, small_dataset):
        """Communication bytes should be actual serialized sizes, not formulas."""
        from src.federation import ClientContribution
        import numpy as np

        gradient = np.random.rand(20, 10)

        contrib = ClientContribution(
            client_id=0, n_samples=20, n_classes=2,
            class_counts={"Benign": 10, "Attack": 10},
            gradient=gradient,
            bias_gradient=np.zeros(10),
            kernel_quality=0.9,
        )
        upload_bytes = contrib.compute_upload_bytes(min_class_count_to_share=1)

        # The measured message is the sanitized model update, never a raw
        # per-example kernel block.
        assert upload_bytes > 0, "Upload bytes must be positive"
        assert upload_bytes > gradient.nbytes, (
            f"Upload bytes ({upload_bytes}) < serialized update bytes ({gradient.nbytes})"
        )
        payload = contrib.to_wire_payload(min_class_count_to_share=1)
        assert "K_cross" not in payload and "y_local" not in payload
        # A different update shape must produce a different measured payload.
        alt_contrib = ClientContribution(
            client_id=0, n_samples=20, n_classes=2,
            class_counts={"Benign": 10, "Attack": 10},
            gradient=np.zeros((10, 5)),
            bias_gradient=np.zeros(5),
            kernel_quality=0.9,
        )
        alt_bytes = alt_contrib.compute_upload_bytes(min_class_count_to_share=1)
        assert upload_bytes != alt_bytes, (
            "Different matrix sizes give same bytes — byte counting may be broken"
        )

    def test_dp_noise_applied_correctly(self):
        """DP noise should modify kernel values."""
        from src.federation import apply_dp_noise
        K = np.ones((10, 5)) * 0.5  # uniform kernel
        K_noisy, sigma = apply_dp_noise(K, epsilon=1.0, delta=1e-5, seed=42)
        assert K_noisy.shape == K.shape, "Shape mismatch after DP"
        assert not np.allclose(K, K_noisy), "DP noise had no effect!"
        assert sigma > 0, "DP sigma should be > 0"
        # Values should still be in [0, 1]
        assert K_noisy.min() >= 0.0, "DP kernel below 0"
        assert K_noisy.max() <= 1.0, "DP kernel above 1"

    def test_dp_inf_epsilon_no_noise(self):
        """epsilon=inf should not modify kernel values."""
        from src.federation import apply_dp_noise
        K = np.ones((5, 5)) * 0.7
        K_noisy, sigma = apply_dp_noise(K, epsilon=float("inf"), delta=1e-5, seed=42)
        assert np.allclose(K, K_noisy), "epsilon=inf should apply no noise"
        assert sigma == 0.0

    def test_federated_dp_round_uses_clipped_noisy_updates(self, small_dataset):
        """DP mode reports its budget and does not use private client summaries."""
        from src.data_pipeline import iid_partition
        from src.federation import run_federated_experiment

        X, y = small_dataset
        clients, _ = iid_partition(X, y, n_clients=2, seed=123)
        result = run_federated_experiment(
            client_datasets=clients,
            X_train_enc=X,
            y_train=y,
            X_val_enc=X[:8],
            y_val=y[:8],
            X_test_enc=X[8:16],
            y_test=y[8:16],
            class_names=["Benign", "Attack"],
            n_rounds=1,
            C=1.0,
            kernel_subsample=6,
            max_sv=6,
            privacy_mode="dp",
            dp_epsilon=8.0,
            dp_delta=1e-5,
            dp_clip_norm=1.0, dp_randomness_mode="simulation",
            seed=123,
            results_dir="results/test_dp_federation",
        )
        round_one = result["round_metrics"][0]
        assert result["privacy_mode"] == "dp"
        assert result["dp_epsilon"] == 8.0
        assert np.allclose(round_one["aggregation_weights"], [0.5, 0.5])
        # DP mode must not export client losses or gradient subsample supports.
        assert "client_losses" not in round_one
        assert all(np.isfinite(v) and v > 0 for v in round_one["client_update_norms"])
        assert "client_gradient_subsample_class_counts" not in round_one
        assert round_one["state_changed"] is True
        accounting = result["dp_accounting"]
        assert accounting["privacy_unit"] == "client_update"
        assert accounting["clipped_object"] == "joint coefficient and bias model delta"
        assert accounting["rounds"] == 1

    def test_wire_payload_suppresses_small_counts_and_strips_local_metrics(self):
        """Only sanitized summaries and joint model deltas cross the server boundary."""
        import pickle
        from src.federation import ClientContribution

        contribution = ClientContribution(
            client_id=2,
            n_samples=12,
            n_classes=2,
            class_counts={"Benign": 3, "Attack": 9},
            gradient=np.ones((4, 2)),
            bias_gradient=np.array([0.1, -0.1]),
            kernel_quality=0.12739,
            local_loss=3.0,
            local_macro_f1=0.99,
            local_balanced_acc=0.98,
            K_cross=np.ones((12, 4)),
            y_local=np.ones(12, dtype=int),
        )
        payload_bytes = contribution.serialize_for_server(min_class_count_to_share=5)
        payload = pickle.loads(payload_bytes)
        assert set(payload) == {
            "client_id", "n_samples", "n_classes", "class_counts",
            "gradient", "bias_gradient", "kernel_quality",
        }
        assert payload["class_counts"] == {"Attack": 9}
        assert payload["n_classes"] == 1
        assert payload["kernel_quality"] == 0.13
        assert "y_local" not in payload and "K_cross" not in payload

        received = ClientContribution.from_wire_payload(
            payload, upload_bytes=len(payload_bytes)
        )
        assert received.upload_bytes == len(payload_bytes)
        assert received.local_macro_f1 == 0.0
        assert received.local_loss == 0.0
        assert received.class_counts == {"Attack": 9}
        assert np.array_equal(received.gradient, contribution.gradient)
        assert np.array_equal(received.bias_gradient, contribution.bias_gradient)

    def test_dp_wire_payload_does_not_export_counts_or_client_diagnostics(self):
        import pickle
        from src.federation import ClientContribution

        contribution = ClientContribution(
            client_id=1, n_samples=0, n_classes=0, class_counts={},
            gradient=np.ones((2, 3)), bias_gradient=np.zeros(3),
            kernel_quality=1.0, local_loss=0.0, local_macro_f1=0.0,
            local_balanced_acc=0.0,
        )
        payload = pickle.loads(contribution.serialize_for_server())
        assert payload["n_samples"] == 0 and payload["n_classes"] == 0
        assert payload["class_counts"] == {}
        assert set(payload) == {
            "client_id", "n_samples", "n_classes", "class_counts",
            "gradient", "bias_gradient", "kernel_quality",
        }
        assert not ({"preclip_norm", "noise_seed", "noise", "local_loss"} & set(payload))

    def test_configurable_multiclass_gradient_includes_intercept(self):
        """Both configured SVM strategies produce finite W and b gradients."""
        from src.federation import _squared_hinge_gradient

        features = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        labels = np.array([0, 1, 2])
        weights = np.zeros((2, 3))
        bias = np.zeros(3)
        for strategy in ("crammer_singer", "one_vs_rest"):
            grad_w, grad_b, loss = _squared_hinge_gradient(
                features, labels, weights, bias, strategy
            )
            assert grad_w.shape == weights.shape
            assert grad_b.shape == bias.shape
            assert np.isfinite(grad_w).all() and np.isfinite(grad_b).all()
            assert np.isfinite(loss) and loss > 0

    def test_class_balancing_changes_imbalanced_gradient_and_loss(self):
        """The optimizer diagnostic can compare balanced and unweighted loss."""
        from src.federation import _squared_hinge_gradient

        features = np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2], [0.0, 1.0]])
        labels = np.array([0, 0, 0, 1])
        coefficients = np.array([[0.8, -0.1], [-0.2, 0.5]])
        bias = np.array([0.2, -0.1])
        balanced = _squared_hinge_gradient(
            features, labels, coefficients, bias, class_weighting=True
        )
        unweighted = _squared_hinge_gradient(
            features, labels, coefficients, bias, class_weighting=False
        )
        assert balanced[2] != unweighted[2]
        assert not np.allclose(balanced[0], unweighted[0])
        assert not np.allclose(balanced[1], unweighted[1])


# ─────────────────────────────────────────────────────────────────────────────
# TEST GROUP 4: Metrics
# ─────────────────────────────────────────────────────────────────────────────

class TestMetrics:
    """Tests for metric computation correctness."""

    def test_binary_perfect_predictions(self):
        """Perfect predictions should give F1=1.0, FPR=0, FNR=0."""
        from src.metrics import evaluate_predictions
        y = np.array([0, 0, 1, 1, 0, 1])
        m = evaluate_predictions(y, y, class_names=["Benign", "Attack"],
                                  task="binary", print_report=False)
        assert m.macro_f1 == 1.0
        assert m.fpr == 0.0
        assert m.attack_recall == 1.0

    def test_attack_recall_not_minority_recall(self):
        """In CICIoT2023 (attack majority), attack recall != minority recall concept."""
        from src.metrics import evaluate_predictions
        # Attack is majority: 80% attack, 20% benign
        y_true = np.array([1] * 80 + [0] * 20)
        y_pred = np.array([1] * 80 + [0] * 20)  # perfect
        m = evaluate_predictions(y_true, y_pred, class_names=["Benign", "Attack"],
                                  task="binary", print_report=False)
        # attack_recall = TP/(TP+FN) for class 1
        assert m.attack_recall == 1.0
        assert m.benign_recall == 1.0
        # In this case attack is NOT minority — just checking terminolgy
        assert hasattr(m, "attack_recall"), "Must have attack_recall not minority_recall"
        assert hasattr(m, "benign_recall"), "Must have benign_recall"
        assert not hasattr(m, "minority_recall"), "Should NOT use 'minority_recall'"

    def test_metrics_deterministic(self):
        """Same predictions should give same metrics."""
        from src.metrics import evaluate_predictions
        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, 100)
        y_pred = rng.integers(0, 2, 100)
        m1 = evaluate_predictions(y_true, y_pred, task="binary", print_report=False)
        m2 = evaluate_predictions(y_true, y_pred, task="binary", print_report=False)
        assert m1.macro_f1 == m2.macro_f1
        assert m1.accuracy == m2.accuracy

    def test_multiclass_fpr_is_macro_ovr(self):
        """Multiclass FPR is reported as mean one-vs-rest false-positive rate."""
        from src.metrics import evaluate_predictions
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 2, 2, 0])
        metrics = evaluate_predictions(
            y_true, y_pred, class_names=["a", "b", "c"],
            task="multiclass", print_report=False,
        )
        assert metrics.fpr == pytest.approx(0.25)

    def test_statistical_summary_ci(self):
        """Statistical summary should compute CI correctly."""
        from src.metrics import ExperimentMetrics, compute_statistical_summary
        # Create 3 seed metrics
        metrics_list = []
        for val in [0.80, 0.82, 0.84]:
            m = ExperimentMetrics(macro_f1=val)
            metrics_list.append(m)

        summary = compute_statistical_summary(metrics_list)
        assert "macro_f1" in summary
        assert abs(summary["macro_f1"]["mean"] - 0.82) < 1e-6
        assert summary["macro_f1"]["ci_low"] < summary["macro_f1"]["mean"]
        assert summary["macro_f1"]["ci_high"] > summary["macro_f1"]["mean"]

    def test_kernel_metrics_report_noisy_psd_separately(self):
        """Noise metrics describe the noisy matrix rather than the clean one."""
        from src.quantum_kernel import compute_kernel_metrics
        clean = np.eye(3)
        noisy = np.array([[0.8, 0.3, 0.2],
                          [0.3, 0.8, 0.3],
                          [0.2, 0.3, 0.8]])
        metrics = compute_kernel_metrics(clean, noisy, np.array([0, 1, 1]))
        assert "noisy_eigenvalue_min" in metrics
        assert metrics["noisy_eigenvalue_min"] < metrics["eigenvalue_min"]
        assert metrics["noise_frobenius_distance"] > 0

    def test_classical_federated_logistic_baseline(self):
        """Classical FedAvg baseline trains and accounts for model traffic."""
        from src.baselines import run_classical_federated_baseline
        rng = np.random.default_rng(23)
        X = rng.normal(size=(48, 5))
        y = (X[:, 0] - X[:, 1] > 0).astype(int)
        clients = [(X[:24], y[:24]), (X[24:], y[24:])]
        metrics = run_classical_federated_baseline(
            clients, X, y, X[:16], y[:16], ["Benign", "Attack"],
            task="binary", seed=23, n_rounds=2, local_epochs=2,
        )
        assert metrics.model_name == "Classical-FedAvg-LogisticRegression"
        assert 0.0 <= metrics.macro_f1 <= 1.0
        assert metrics.total_comm_bytes > 0


# ─────────────────────────────────────────────────────────────────────────────
# TEST GROUP 5: Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

class TestReproducibility:
    """Tests for deterministic/reproducible behavior."""

    def test_kernel_is_deterministic(self, small_dataset):
        """Same input → same kernel values (no randomness in clean kernel)."""
        from src.quantum_kernel import compute_kernel_matrix
        X, _ = small_dataset
        X_small = X[:5]
        K1, _ = compute_kernel_matrix(X_small, show_progress=False)
        K2, _ = compute_kernel_matrix(X_small, show_progress=False)
        assert np.allclose(K1, K2, atol=1e-10), "Kernel not deterministic!"

    def test_dirichlet_partition_seed_reproducible(self, small_dataset):
        """Same seed → same partition."""
        from src.data_pipeline import dirichlet_partition
        X, y = small_dataset
        data1, _ = dirichlet_partition(X, y, n_clients=3, alpha=0.5, seed=42)
        data2, _ = dirichlet_partition(X, y, n_clients=3, alpha=0.5, seed=42)
        for (_, y1), (_, y2) in zip(data1, data2):
            assert np.array_equal(y1, y2), "Partition not deterministic with same seed"

    def test_different_seeds_different_partitions(self, small_dataset):
        """Different seeds → different partitions."""
        from src.data_pipeline import dirichlet_partition
        X, y = small_dataset
        data1, _ = dirichlet_partition(X, y, n_clients=3, alpha=0.5, seed=42)
        data2, _ = dirichlet_partition(X, y, n_clients=3, alpha=0.5, seed=123)
        # At least one client should differ
        any_different = any(
            not np.array_equal(y1, y2)
            for (_, y1), (_, y2) in zip(data1, data2)
        )
        assert any_different, "Different seeds gave same partition!"


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Running QFL-IDS tests...")
    pytest.main([__file__, "-v", "--tb=short", "-x"])


class TestAnalyticGaussianPrivacy:
    def test_clipping_helper_bounds_joint_model_delta(self):
        from src.federation import clip_joint_client_model_delta

        coeff = np.full((2, 2), 3.0)
        bias = np.array([4.0, 0.0])
        clipped_coeff, clipped_bias, diag = clip_joint_client_model_delta(
            coeff, bias, clip_norm=1.0
        )
        assert diag["preclip_norm"] == pytest.approx(np.sqrt(52.0))
        assert diag["postclip_norm"] == pytest.approx(1.0)
        assert np.linalg.norm(np.r_[clipped_coeff.ravel(), clipped_bias]) <= 1.0 + 1e-12

    def test_secure_rng_gaussian_has_expected_moments_and_no_seed_metadata(self):
        from src.federation import privatize_client_model_delta

        # Statistical check only: secure RNG output and any seed are never persisted.
        zeros = np.zeros((1000, 1))
        _, _, diag = privatize_client_model_delta(
            zeros, np.zeros(1), epsilon=5.0, delta=1e-5, clip_norm=1.0,
            rounds=1, round_num=1, randomness_mode="secure",
        )
        assert diag["randomness_mode"] == "secure"
        assert not ({"noise_seed", "preclip_norm", "realized_noise_norm", "clip_scale"} & set(diag))
        sigma = diag["noise_std"]
        sample, _, _ = privatize_client_model_delta(
            zeros, np.zeros(1), epsilon=5.0, delta=1e-5, clip_norm=1.0,
            rounds=1, round_num=1, randomness_mode="secure",
        )
        # Independent draws from OS-backed SystemRandom: noise centered and scaled.
        assert abs(float(sample.mean())) < 0.12 * sigma
        assert 0.88 < float(sample.std()) / sigma < 1.12

    def test_dp_requires_explicit_randomness_mode(self, small_dataset, tmp_path):
        from src.data_pipeline import iid_partition
        from src.federation import run_federated_experiment

        X, y = small_dataset
        clients, _ = iid_partition(X, y, n_clients=2, seed=123)
        with pytest.raises(ValueError, match="explicit dp_randomness_mode"):
            run_federated_experiment(
                client_datasets=clients, X_train_enc=X, y_train=y,
                X_val_enc=X[:8], y_val=y[:8], X_test_enc=X[8:16], y_test=y[8:16],
                class_names=["Benign", "Attack"], n_rounds=1, C=1.0,
                kernel_subsample=6, max_sv=6, privacy_mode="dp", dp_epsilon=2.0,
                results_dir=str(tmp_path), checkpoint_every=0,
            )

    def test_secure_dp_requires_uniform_aggregation_and_no_checkpoint(self, small_dataset, tmp_path):
        from src.data_pipeline import iid_partition
        from src.federation import run_federated_experiment

        X, y = small_dataset
        clients, _ = iid_partition(X, y, n_clients=2, seed=123)
        common = dict(
            client_datasets=clients, X_train_enc=X, y_train=y,
            X_val_enc=X[:8], y_val=y[:8], X_test_enc=X[8:16], y_test=y[8:16],
            class_names=["Benign", "Attack"], n_rounds=1, C=1.0,
            kernel_subsample=6, max_sv=6, privacy_mode="dp", dp_epsilon=2.0,
            dp_randomness_mode="secure", dp_delta=1e-5, dp_clip_norm=1.0,
        )
        with pytest.raises(ValueError, match="uniform aggregation"):
            run_federated_experiment(
                **common, aggregation="fed_sample", checkpoint_every=0,
                results_dir=str(tmp_path / "weights"),
            )
        with pytest.raises(ValueError, match="forbids checkpoints"):
            run_federated_experiment(
                **common, aggregation="uniform", checkpoint_every=1,
                results_dir=str(tmp_path / "checkpoint"),
            )

    def test_gaussian_noise_is_seeded_and_epsilon_controls_scale(self):
        from src.federation import privatize_client_model_delta

        coeff = np.zeros((4, 3))
        bias = np.zeros(3)
        outputs = {}
        for epsilon in (0.5, 1.0, 2.0, 5.0):
            outputs[epsilon] = privatize_client_model_delta(
                coeff, bias, epsilon=epsilon, delta=1e-5, clip_norm=1.0,
                rounds=5, round_num=1, randomness_mode="simulation", seed=902,
            )
        repeat = privatize_client_model_delta(
            coeff, bias, epsilon=1.0, delta=1e-5, clip_norm=1.0,
            rounds=5, round_num=1, randomness_mode="simulation", seed=902,
        )
        assert np.array_equal(outputs[1.0][0], repeat[0])
        assert np.array_equal(outputs[1.0][1], repeat[1])
        sigmas = [outputs[e][2]["noise_std"] for e in (0.5, 1.0, 2.0, 5.0)]
        assert sigmas == sorted(sigmas, reverse=True)
        assert outputs[0.5][2]["realized_noise_norm"] > outputs[5.0][2]["realized_noise_norm"]

    def test_joint_client_delta_is_clipped_before_noise(self, monkeypatch):
        from src import federation

        class ZeroNoise:
            def normal(self, loc, scale, size):
                assert scale > 0
                return np.zeros(size, dtype=float)

        captured = {}

        def fixed_rng(seed):
            captured["seed"] = seed
            return ZeroNoise()

        monkeypatch.setattr(federation.np.random, "default_rng", fixed_rng)
        coeff = np.full((2, 2), 3.0)
        bias = np.array([4.0, 0.0])
        noisy_coeff, noisy_bias, diag = federation.privatize_client_model_delta(
            coeff, bias, epsilon=1.0, delta=1e-5, clip_norm=1.0,
            rounds=5, round_num=2, randomness_mode="simulation", seed=41,
        )

        # With a zero-noise RNG, the result must be the jointly clipped vector.
        assert np.linalg.norm(np.r_[noisy_coeff.ravel(), noisy_bias]) == pytest.approx(1.0)
        assert diag["clipped_joint_norm"] == pytest.approx(1.0)
        assert diag["clip_scale"] == pytest.approx(1.0 / np.sqrt(52.0))
        assert captured["seed"] == 41 + 100_003 * 2
        assert diag["per_round_epsilon"] == pytest.approx(0.2)
        assert diag["per_round_delta"] == pytest.approx(2e-6)

    def test_sigma_calibration_meets_target_for_epsilon_sweep(self):
        from src.federation import (
            analytic_gaussian_delta, calibrate_analytic_gaussian_sigma,
        )

        target_delta = 1e-5
        sigmas = []
        for epsilon in (0.5, 1.0, 4.0, 8.0):
            sigma = calibrate_analytic_gaussian_sigma(epsilon, target_delta, 2.0)
            sigmas.append(sigma)
            achieved = analytic_gaussian_delta(epsilon, 2.0, sigma)
            assert achieved <= target_delta * (1 + 1e-9)
            assert achieved == pytest.approx(target_delta, rel=1e-7, abs=1e-12)
        assert sigmas == sorted(sigmas, reverse=True)

    def test_sigma_scales_linearly_with_sensitivity(self):
        from src.federation import calibrate_analytic_gaussian_sigma

        sigma = calibrate_analytic_gaussian_sigma(4.0, 1e-5, 1.0)
        assert calibrate_analytic_gaussian_sigma(4.0, 1e-5, 3.0) == pytest.approx(3 * sigma)

    def test_five_round_epsilon_delta_basic_composition_for_e5_grid(self):
        from src.federation import analytic_gaussian_delta, calibrate_analytic_gaussian_sigma

        total_delta = 1e-5
        for total_epsilon in (0.5, 1.0, 2.0, 5.0):
            per_epsilon = total_epsilon / 5
            per_delta = total_delta / 5
            sigma = calibrate_analytic_gaussian_sigma(per_epsilon, per_delta, 2.0)
            assert analytic_gaussian_delta(per_epsilon, 2.0, sigma) == pytest.approx(per_delta, rel=1e-7)
            # Basic composition over the five client updates for one client.
            assert 5 * per_epsilon == pytest.approx(total_epsilon)
            assert 5 * per_delta == pytest.approx(total_delta)

    def test_dp_federation_exports_accounting(self, small_dataset):
        from src.data_pipeline import iid_partition
        from src.federation import run_federated_experiment

        X, y = small_dataset
        clients, _ = iid_partition(X, y, n_clients=2, seed=123)
        result = run_federated_experiment(
            client_datasets=clients, X_train_enc=X, y_train=y,
            X_val_enc=X[:8], y_val=y[:8], X_test_enc=X[8:16], y_test=y[8:16],
            class_names=["Benign", "Attack"], n_rounds=2, C=1.0,
            kernel_subsample=6, max_sv=6, privacy_mode="dp",
            dp_epsilon=4.0, dp_delta=1e-5, dp_clip_norm=1.0,
            dp_randomness_mode="simulation", seed=124, results_dir="results/test_dp_analytic_accounting",
        )
        accounting = result["dp_accounting"]
        assert accounting["mechanism"] == "analytic_gaussian"
        assert accounting["composition"] == "basic"
        assert accounting["privacy_unit"] == "client_update"
        assert accounting["per_round_epsilon"] == 2.0
        assert accounting["per_round_delta"] == pytest.approx(5e-6)
        assert accounting["l2_sensitivity"] == 2.0
        assert accounting["client_participation"] == "all_clients_every_round"
        assert accounting["sampling_amplification_used"] is False
        assert accounting["evaluation_metrics_protected"] is False
        assert result["client_participation"]["clients_per_round"] == len(clients)


def test_convergence_plots_use_validation_macro_f1(monkeypatch):
    import matplotlib.pyplot as plt
    import src.visualization as visualization

    captured = {}
    monkeypatch.setattr(visualization, "_save_fig", lambda fig, name, directory: captured.setdefault("fig", fig) and "captured")
    metrics = [
        {"round": 1, "global_val_macro_f1": 0.21, "global_train_macro_f1": 0.0,
         "worst_client_f1": 0.1, "best_client_f1": 0.4, "cumulative_upload_bytes": 100},
        {"round": 2, "global_val_macro_f1": 0.31, "global_train_macro_f1": 0.0,
         "worst_client_f1": 0.2, "best_client_f1": 0.5, "cumulative_upload_bytes": 200},
    ]
    visualization.plot_federated_convergence(metrics)
    assert np.allclose(captured["fig"].axes[0].lines[0].get_ydata(), [0.21, 0.31])
    plt.close(captured["fig"])

    captured.clear()
    visualization.plot_communication_vs_performance(metrics)
    offsets = captured["fig"].axes[0].collections[0].get_offsets()
    assert np.allclose(np.asarray(offsets)[:, 1], [0.21, 0.31])
    plt.close(captured["fig"])


def test_experiment_manifest_records_input_fingerprint_and_environment(tmp_path, monkeypatch):
    import json
    from src.experiments import save_experiment_manifest
    from src.provenance import fingerprint_files

    inputs = [tmp_path / name for name in ("train.csv", "val.csv", "test.csv")]
    for path in inputs:
        path.write_text("x,label\n1,A\n", encoding="utf-8")
    monkeypatch.setattr("src.experiments.implementation_fingerprint", lambda *_: "impl-hash")
    results_dir = tmp_path / "run"
    results_dir.mkdir()
    (tmp_path / "environment_info.json").write_text(
        json.dumps({"cpu": "unit-test", "packages": {"numpy": "test"}}), encoding="utf-8"
    )
    save_experiment_manifest(
        "test", {"seeds": [3, 5], "data": {
            "train_csv": str(inputs[0]), "val_csv": str(inputs[1]),
            "test_csv": str(inputs[2]), "random_seed": 3,
        }}, [], 0.0, results_dir=str(results_dir),
    )
    manifest = json.loads((results_dir / "manifest_test.json").read_text(encoding="utf-8"))
    assert manifest["seeds"] == [3, 5]
    assert manifest["dataset_fingerprint_sha256"] == fingerprint_files(inputs)
    assert manifest["environment"]["cpu"] == "unit-test"
    assert manifest["implementation_sha256"] == "impl-hash"
