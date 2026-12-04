import numpy as np
import pytest

from src.data_pipeline import dirichlet_partition
from src.federated_preprocessing import prepare_federated_preprocessor
from src.federation import (
    ClientContribution, FedQKSVMClient, compute_aggregation_weights,
)
from src.noise_study import (
    HETEROGENEOUS_DEPOLARIZING_LEVELS,
    MATCHED_MEAN_DEPOLARIZING_LEVEL,
    array_fingerprint,
    assert_matched_scenario_artifacts,
    build_client_noise_profiles,
    compute_depolarizing_kernel_matrix,
    profile_manifest,
)
from src.quantum_kernel import NISQNoiseConfig, compute_kernel_matrix


def test_homogeneous_profiles_are_identical_and_use_same_channel_family():
    profiles = build_client_noise_profiles("homogeneous", 42)
    assert len(profiles) == 3
    assert profile_manifest(profiles)[0] == profile_manifest(profiles)[1]
    assert profile_manifest(profiles)[1] == profile_manifest(profiles)[2]
    assert [p.p_depolarizing for p in profiles] == pytest.approx([0.02] * 3)
    assert all(p.p_phase_damping == p.p_amplitude_damping == p.p_readout_error == 0 for p in profiles)
    assert all(p.n_shots == 0 for p in profiles)


def test_heterogeneous_profiles_are_distinct_and_nominal_mean_matched():
    profiles = build_client_noise_profiles("heterogeneous", 42)
    rates = [p.p_depolarizing for p in profiles]
    assert rates == pytest.approx(HETEROGENEOUS_DEPOLARIZING_LEVELS)
    assert len(set(rates)) == 3
    assert np.mean(rates) == pytest.approx(MATCHED_MEAN_DEPOLARIZING_LEVEL)
    assert MATCHED_MEAN_DEPOLARIZING_LEVEL == pytest.approx(0.02)
    assert all(p.p_phase_damping == p.p_amplitude_damping == p.p_readout_error == 0 for p in profiles)
    assert all(p.n_shots == 0 for p in profiles)


def test_profiles_and_dirichlet_client_partition_are_deterministic_for_seed():
    p1 = profile_manifest(build_client_noise_profiles("heterogeneous", 123))
    p2 = profile_manifest(build_client_noise_profiles("heterogeneous", 123))
    assert p1 == p2
    rng = np.random.default_rng(8)
    X = rng.normal(size=(90, 4))
    y = np.repeat(np.arange(3), 30)
    _, part1 = dirichlet_partition(X, y, 3, alpha=1.0, seed=123,
                                   class_names=["A", "B", "C"])
    _, part2 = dirichlet_partition(X, y, 3, alpha=1.0, seed=123,
                                   class_names=["A", "B", "C"])
    assert part1["indices_by_client"] == part2["indices_by_client"]


def test_paired_hash_audit_accepts_matching_and_rejects_different_preprocessing():
    reference = {
        "train_fingerprint": "train", "validation_fingerprint": "val",
        "test_fingerprint": "test", "partition_fingerprint": "part",
        "preprocessing_state_sha256": "prep", "landmark_sha256": "landmark",
        "nystrom_transform_sha256": "nystrom",
    }
    assert_matched_scenario_artifacts(reference, dict(reference))
    mismatched = dict(reference, preprocessing_state_sha256="different")
    with pytest.raises(ValueError, match="preprocessing_state_sha256"):
        assert_matched_scenario_artifacts(reference, mismatched)


def test_same_train_partition_produces_same_federated_preprocessing_state():
    rng = np.random.default_rng(65)
    X = rng.normal(size=(72, 8))
    y = np.repeat(np.arange(3), 24)
    clients_a, part_a = dirichlet_partition(X, y, 3, alpha=1.0, seed=65,
                                            class_names=["A", "B", "C"])
    clients_b, part_b = dirichlet_partition(X, y, 3, alpha=1.0, seed=65,
                                            class_names=["A", "B", "C"])
    assert part_a["indices_by_client"] == part_b["indices_by_client"]
    state_a, _, _ = prepare_federated_preprocessor(
        [cx for cx, _ in clients_a], n_components=4,
        feature_names=[f"x{i}" for i in range(8)],
    )
    state_b, _, _ = prepare_federated_preprocessor(
        [cx for cx, _ in clients_b], n_components=4,
        feature_names=[f"x{i}" for i in range(8)],
    )
    assert state_a.state_sha256() == state_b.state_sha256()
    assert array_fingerprint(X, y) == array_fingerprint(X.copy(), y.copy())


def test_validation_and_test_changes_cannot_change_train_only_preprocessing():
    rng = np.random.default_rng(66)
    X_train = rng.normal(size=(60, 7))
    y = np.repeat(np.arange(3), 20)
    clients, _ = dirichlet_partition(X_train, y, 3, alpha=1.0, seed=66,
                                     class_names=["A", "B", "C"])
    state_a, _, _ = prepare_federated_preprocessor(
        [x for x, _ in clients], n_components=4,
        feature_names=[f"f{i}" for i in range(7)],
    )
    # Held-out data are only transformed. Replacing them cannot enter the fit API.
    X_heldout = rng.normal(size=(20, 7))
    _ = state_a.transform(X_heldout)
    changed_heldout = X_heldout + 1000.0
    _ = state_a.transform(changed_heldout)
    state_b, _, _ = prepare_federated_preprocessor(
        [x for x, _ in clients], n_components=4,
        feature_names=[f"f{i}" for i in range(7)],
    )
    assert state_a.state_sha256() == state_b.state_sha256()


def test_noise_rates_change_the_actual_pennylane_kernel_simulation():
    X = np.array([
        [0.1, 0.3, 0.7, 1.1], [0.5, 0.8, 1.2, 1.5],
        [1.2, 0.2, 0.3, 0.4],
    ])
    clean, _ = compute_kernel_matrix(X, show_progress=False)
    noisy, _ = compute_kernel_matrix(
        X,
        noise_cfg=NISQNoiseConfig(
            p_depolarizing=0.2, p_phase_damping=0,
            p_amplitude_damping=0, p_readout_error=0, n_shots=0,
        ),
        show_progress=False,
    )
    assert np.isfinite(noisy).all()
    assert np.linalg.norm(clean - noisy, ord="fro") > 0.1


@pytest.mark.parametrize("rate", [0.005, 0.020, 0.035])
def test_vectorized_density_kernel_matches_pennylane_default_mixed(rate):
    X1 = np.random.default_rng(77).uniform(0.0, np.pi, size=(3, 4))
    X2 = np.random.default_rng(78).uniform(0.0, np.pi, size=(2, 4))
    cfg = NISQNoiseConfig(
        p_depolarizing=rate, p_phase_damping=0.0,
        p_amplitude_damping=0.0, p_readout_error=0.0, n_shots=0,
    )
    fast, _ = compute_depolarizing_kernel_matrix(X1, X2, cfg, chunk_size=2)
    reference, _ = compute_kernel_matrix(
        X1, X2, noise_cfg=cfg, show_progress=False,
    )
    assert np.allclose(fast, reference, atol=1e-10, rtol=1e-10)


def test_vectorized_density_symmetric_kernel_mirrors_without_forcing_noisy_diagonal():
    X = np.random.default_rng(79).uniform(0.0, np.pi, size=(4, 4))
    cfg = NISQNoiseConfig(
        p_depolarizing=0.02, p_phase_damping=0.0,
        p_amplitude_damping=0.0, p_readout_error=0.0, n_shots=0,
    )
    fast, _ = compute_depolarizing_kernel_matrix(X, None, cfg, chunk_size=3)
    reference, _ = compute_kernel_matrix(X, noise_cfg=cfg, show_progress=False)
    assert np.allclose(fast, fast.T, atol=0, rtol=0)
    assert np.allclose(fast, reference, atol=1e-10, rtol=1e-10)
    assert not np.allclose(np.diag(fast), 1.0)


def test_aggregation_weights_are_normalized_for_all_four_methods():
    contributions = [
        ClientContribution(
            client_id=i, n_samples=n, n_classes=classes,
            class_counts={"A": n - 1, "B": 1},
            gradient=np.zeros((2, 2)), bias_gradient=np.zeros(2),
            kernel_quality=quality, noise_quality=noise,
        )
        for i, (n, classes, quality, noise) in enumerate([
            (10, 2, 0.7, 0.9), (20, 1, 0.6, 0.6), (30, 2, 0.5, 0.3),
        ])
    ]
    for strategy in ("fed_sample", "fed_class", "fed_noise", "fed_class_noise_aware"):
        weights = compute_aggregation_weights(
            contributions, strategy, class_weight_exp=0.5, noise_weight_exp=0.5,
            total_class_count=2,
        )
        assert np.all(np.isfinite(weights))
        assert np.all(weights >= 0)
        assert weights.sum() == pytest.approx(1.0)


def test_noise_aware_weights_follow_quality_measured_from_actual_noisy_kernels():
    X = np.array([
        [0.1, 0.3, 0.7, 1.1], [0.5, 0.8, 1.2, 1.5],
        [1.2, 0.2, 0.3, 0.4], [2.0, 1.0, 0.8, 0.3],
    ])
    clean, _ = compute_kernel_matrix(X, show_progress=False)
    qualities = []
    for rate in HETEROGENEOUS_DEPOLARIZING_LEVELS:
        noisy, _ = compute_kernel_matrix(
            X,
            noise_cfg=NISQNoiseConfig(
                p_depolarizing=rate, p_phase_damping=0,
                p_amplitude_damping=0, p_readout_error=0, n_shots=0,
            ),
            show_progress=False,
        )
        quality, components = FedQKSVMClient._compute_noise_quality(noisy, clean)
        assert components["relative_frobenius_distortion"] >= 0
        qualities.append(quality)
    assert qualities[0] > qualities[1] > qualities[2]
    contributions = [
        ClientContribution(
            client_id=i, n_samples=10, n_classes=2,
            class_counts={"A": 5, "B": 5},
            gradient=np.zeros((2, 2)), bias_gradient=np.zeros(2),
            noise_quality=quality,
        ) for i, quality in enumerate(qualities)
    ]
    weights = compute_aggregation_weights(
        contributions, "fed_noise", noise_weight_exp=0.5,
        total_class_count=2,
    )
    assert weights[0] > weights[1] > weights[2]

