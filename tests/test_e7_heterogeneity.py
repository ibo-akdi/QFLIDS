import numpy as np
import pytest

from src.federation import (
    ClientContribution,
    FedQKSVMClient,
    GlobalState,
    compute_aggregation_weights,
    validate_client_epoch_budgets,
    validate_participation_schedule,
)


def test_participation_schedule_is_validated_and_preserves_round_order():
    schedule = [[0, 1, 2], [0, 2], [1]]
    assert validate_participation_schedule(3, 3, schedule) == schedule
    with pytest.raises(ValueError, match="one client list per round"):
        validate_participation_schedule(3, 2, schedule)
    with pytest.raises(ValueError, match="non-empty"):
        validate_participation_schedule(3, 3, [[0, 1, 2], [], [0]])
    with pytest.raises(ValueError, match="unique"):
        validate_participation_schedule(3, 1, [[0, 0]])
    with pytest.raises(ValueError, match="invalid client"):
        validate_participation_schedule(3, 1, [[3]])


def test_client_epoch_budgets_are_validated():
    assert validate_client_epoch_budgets(3, [1, 2, 3], 3) == [1, 2, 3]
    assert validate_client_epoch_budgets(3, None, 3) is None
    with pytest.raises(ValueError, match="one positive epoch budget"):
        validate_client_epoch_budgets(3, [1, 2], 3)
    with pytest.raises(ValueError, match="one positive epoch budget"):
        validate_client_epoch_budgets(3, [1, 0, 3], 3)


def test_fedavg_weights_renormalize_over_participating_clients_only():
    active = [
        ClientContribution(client_id=0, n_samples=103, n_classes=2,
                           gradient=np.zeros((2, 2)), bias_gradient=np.zeros(2)),
        ClientContribution(client_id=1, n_samples=215, n_classes=2,
                           gradient=np.zeros((2, 2)), bias_gradient=np.zeros(2)),
    ]
    weights = compute_aggregation_weights(active, strategy="fed_sample")
    assert np.allclose(weights, [103 / 318, 215 / 318])
    assert weights.sum() == pytest.approx(1.0)


def test_e7_protocol_has_nonempty_clients_each_round_and_unequal_compute_budgets():
    schedule = validate_participation_schedule(
        3, 5, [[0, 1, 2], [0, 1, 2], [0, 1], [0, 1, 2], [0, 1]]
    )
    assert all(schedule)
    assert [len(round_clients) for round_clients in schedule] == [3, 3, 2, 3, 2]
    assert validate_client_epoch_budgets(3, [1, 2, 3], 3) == [1, 2, 3]
    assert sum([1, 2, 3]) < sum([3, 3, 3])


def test_budget_matched_epoch_profiles_have_equal_total_steps():
    homogeneous = validate_client_epoch_budgets(3, [2, 2, 2], 3)
    heterogeneous = validate_client_epoch_budgets(3, [1, 2, 3], 3)
    assert sum(homogeneous) == sum(heterogeneous) == 6
    assert 5 * sum(homogeneous) == 5 * sum(heterogeneous) == 30


def test_client_records_optimizer_steps_actually_executed(monkeypatch):
    import src.federation as federation

    def deterministic_kernel(X, Y=None, **kwargs):
        Y = X if Y is None else Y
        distances = np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=2)
        return np.exp(-distances), 0.0

    monkeypatch.setattr(federation, "compute_kernel_matrix", deterministic_kernel)
    X = np.array([[0., 0., 0., 0.], [0.2, 0., 0., 0.],
                  [1., 1., 1., 1.], [1.2, 1., 1., 1.]])
    y = np.array([0, 0, 1, 1])
    client = FedQKSVMClient(
        client_id=0, X_local_enc=X, y_local=y, kernel_subsample=4,
        class_names=["A", "B"], local_epochs=2, learning_rate=0.1,
        privacy_mode="none", seed=7,
    )
    state = GlobalState(
        support_vectors=X[:2].copy(), nystrom_transform=np.eye(2),
        global_coefficients=np.zeros((2, 2)), global_bias=np.zeros(2), n_classes=2,
    )
    client.local_round(state, round_num=1)
    assert client._last_optimizer_steps == 2


def test_federated_noise_quality_path_uses_per_client_profiles(tmp_path):
    import json
    from src.data_pipeline import dirichlet_partition
    from src.federation import NISQNoiseConfig, run_federated_experiment

    rng = np.random.default_rng(73)
    X = np.vstack([
        rng.normal(0.4, 0.1, size=(20, 4)),
        rng.normal(2.2, 0.1, size=(20, 4)),
    ])
    X = np.clip(X, 0.0, np.pi)
    y = np.asarray([0] * 20 + [1] * 20, dtype=int)
    clients, _ = dirichlet_partition(X, y, n_clients=2, alpha=1.0, seed=73)
    profiles = [
        NISQNoiseConfig(p_depolarizing=0.02, seed=73),
        NISQNoiseConfig(p_readout_error=0.04, seed=74),
    ]
    output = tmp_path / "heterogeneous_noise"
    result = run_federated_experiment(
        client_datasets=clients,
        X_train_enc=X, y_train=y,
        X_val_enc=X[:12], y_val=y[:12],
        X_test_enc=X[12:24], y_test=y[12:24],
        class_names=["Benign", "Attack"],
        n_rounds=1, C=1.0, aggregation="fed_class_noise_aware",
        class_weight_exp=0.5, noise_weight_exp=0.5,
        noise_configs=profiles, privacy_mode="locality",
        kernel_subsample=8, max_sv=4, seed=73,
        checkpoint_every=0, results_dir=str(output),
    )
    round_metrics = result["round_metrics"][0]
    assert len(round_metrics["client_noise_quality"]) == 2
    assert len(round_metrics["client_noise_quality_components"]) == 2
    assert np.isclose(sum(round_metrics["aggregation_weights"]), 1.0)
    assert all(
        "relative_frobenius_distortion" in item
        and "psd_violation_ratio" in item
        and "mean_shot_standard_error" in item
        for item in round_metrics["client_noise_quality_components"]
    )
    manifest = json.loads((output / "experiment_manifest.json").read_text(encoding="utf8"))
    assert manifest["config"]["noise_configs"] == [
        profile.to_dict() for profile in profiles
    ]
    assert "relative_frobenius_distortion" in manifest["config"]["noise_quality_definition"]
    assert manifest["noise_model_semantics"]["hardware_calibrated"] is False
    assert manifest["noise_model_semantics"]["psd_guarantee"] is False
    assert "upper triangle evaluated once" in manifest["noise_model_semantics"][
        "symmetric_matrix_policy"
    ]
