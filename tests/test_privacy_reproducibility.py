"""Data-flow regression checks for the simulated client/server protocol.

These tests validate the serialized boundary and also make the lack of OS
process isolation explicit; they are not a privacy certification.
"""
import os
import pickle

import numpy as np
import pytest

import src.federation as federation
from src.federated_preprocessing import (
    ClientPreprocessingStats,
    prepare_federated_preprocessor,
)


def _rbf_kernel(x1, x2=None, **kwargs):
    x1 = np.asarray(x1, dtype=float)
    x2 = x1 if x2 is None else np.asarray(x2, dtype=float)
    distances = np.sum((x1[:, None, :] - x2[None, :, :]) ** 2, axis=2)
    return np.exp(-distances), 0.0


def _initialized_state():
    return federation.GlobalState(
        support_vectors=np.array([
            [0.05, 0.15, 0.25, 0.35],
            [0.65, 0.75, 0.85, 0.95],
        ]),
        nystrom_transform=np.eye(2),
        global_coefficients=np.zeros((2, 2)),
        global_bias=np.zeros(2),
        n_classes=2,
    )


def _run_one_client_round(monkeypatch, privacy_mode):
    monkeypatch.setattr(federation, "compute_kernel_matrix", _rbf_kernel)
    x = np.array([
        [101.125, 102.25, 103.5, 104.75],
        [105.125, 106.25, 107.5, 108.75],
        [111.125, 112.25, 113.5, 114.75],
        [115.125, 116.25, 117.5, 118.75],
    ])
    y = np.array([0, 0, 1, 1], dtype=int)
    client = federation.FedQKSVMClient(
        client_id=7,
        X_local_enc=x,
        y_local=y,
        kernel_subsample=4,
        class_names=["Benign", "Attack"],
        seed=42,
        privacy_mode=privacy_mode,
        dp_epsilon=100.0,
        dp_delta=1e-5,
        dp_clip_norm=1.0,
        dp_rounds=1,
        dp_randomness_mode="simulation" if privacy_mode == "dp" else None,
        min_class_count_to_share=1,
    )
    contribution = client.local_round(_initialized_state(), round_num=1)
    wire = contribution.serialize_for_server(min_class_count_to_share=1)
    return x, y, contribution, wire, pickle.loads(wire)


@pytest.mark.parametrize("privacy_mode", ["locality", "dp"])
def test_actual_client_round_wire_omits_raw_feature_rows_and_label_vector(
    monkeypatch, privacy_mode
):
    x, y, contribution, wire, payload = _run_one_client_round(
        monkeypatch, privacy_mode
    )
    assert contribution.K_cross is None
    assert contribution.y_local is None
    assert "X_local" not in payload and "y_local" not in payload
    assert x[0].tobytes() not in wire
    assert y.tobytes() not in wire
    # The server boundary still exposes a stable client identifier.
    assert payload["client_id"] == 7
    if privacy_mode == "dp":
        assert payload["n_samples"] == 0
        assert payload["class_counts"] == {}
        assert payload["n_classes"] == 0
    else:
        # Locality mode reveals exact totals and class summaries by design.
        assert payload["n_samples"] == len(y)
        assert payload["class_counts"] == {"Benign": 2, "Attack": 2}


def test_preprocessing_wire_contains_aggregate_moments_not_rows_or_labels():
    train = np.array([[201.1, 202.2], [203.3, 204.4], [205.5, 206.6]])
    payload = ClientPreprocessingStats.from_training_rows(
        train, ["f0", "f1"]
    ).to_wire_payload()
    encoded = pickle.dumps(payload)
    assert train[0].tobytes() not in encoded
    assert set(payload) == {
        "n", "feature_schema_sha256", "feature_sum", "feature_square_sum",
        "cross_product_sum", "local_mean", "centered_cross_product",
    }
    # The count and moments are still exact, sensitive client-derived outputs.
    assert payload["n"] == 3
    np.testing.assert_allclose(payload["feature_sum"], train.sum(axis=0))


def test_validation_and_test_transforms_do_not_change_train_fitted_state():
    rng = np.random.default_rng(901)
    train = rng.normal(size=(60, 7))
    train[:, -1] = 4.0
    client_rows = np.array_split(train, 3)
    state, _, _ = prepare_federated_preprocessor(
        client_rows, n_components=4,
        feature_names=[f"f{i}" for i in range(train.shape[1])],
    )
    before = state.state_sha256()
    assert state.n_samples_fit == len(train)
    state.transform(rng.normal(size=(13, 7)))
    state.transform(rng.normal(size=(17, 7)) + 1e5)
    assert state.state_sha256() == before


def test_landmark_provenance_distinguishes_synthetic_from_private_train_rows(
    monkeypatch,
):
    monkeypatch.setattr(federation, "compute_kernel_matrix", _rbf_kernel)
    private_train = np.array([
        [0.11, 0.12, 0.13, 0.14], [0.21, 0.22, 0.23, 0.24],
        [0.31, 0.32, 0.33, 0.34], [0.41, 0.42, 0.43, 0.44],
        [0.51, 0.52, 0.53, 0.54], [0.61, 0.62, 0.63, 0.64],
    ])
    labels = np.array([0, 0, 0, 1, 1, 1])
    synthetic = federation.FedQKSVMServer(
        n_clients=2, n_qubits=4, max_sv=4, seed=71
    ).initialize(None, None, n_classes=2, landmark_source="synthetic")
    assert synthetic.landmark_source == "synthetic"
    assert not any(np.array_equal(row, private_train, equal_nan=True)
                   for row in synthetic.support_vectors)

    train_holdout = federation.FedQKSVMServer(
        n_clients=2, n_qubits=4, max_sv=3, seed=71
    ).initialize(private_train, labels, n_classes=2,
                 landmark_source="train_holdout")
    assert train_holdout.landmark_source == "train_holdout"
    assert all(any(np.array_equal(anchor, row) for row in private_train)
               for anchor in train_holdout.support_vectors)
    assert train_holdout.support_labels is not None


def test_dp_round_results_omit_client_training_support_records_and_run_in_one_process(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(federation, "compute_kernel_matrix", _rbf_kernel)
    observed_pids = []
    original_local_round = federation.FedQKSVMClient.local_round

    def local_round_spy(self, *args, **kwargs):
        observed_pids.append(os.getpid())
        return original_local_round(self, *args, **kwargs)

    monkeypatch.setattr(federation.FedQKSVMClient, "local_round", local_round_spy)
    rng = np.random.default_rng(73)
    x = rng.uniform(0.0, 1.0, size=(12, 4))
    y = np.array([0, 1] * 6)
    clients = [(x[:6].copy(), y[:6].copy()), (x[6:].copy(), y[6:].copy())]
    result = federation.run_federated_experiment(
        client_datasets=clients,
        X_train_enc=x, y_train=y,
        X_val_enc=x, y_val=y,
        X_test_enc=x, y_test=y,
        class_names=["Benign", "Attack"],
        n_rounds=1, C=1.0, aggregation="uniform",
        privacy_mode="dp", dp_epsilon=100.0, dp_delta=1e-5,
        dp_clip_norm=1.0, dp_randomness_mode="simulation",
        kernel_subsample=6, max_sv=4, local_epochs=1,
        seed=73, checkpoint_every=0, select_best_validation_checkpoint=True,
        results_dir=str(tmp_path), landmark_source="synthetic",
    )
    round_metrics = result["round_metrics"][0]
    assert round_metrics["client_training_records"] == []
    assert round_metrics["total_optimizer_steps"] == 2
    assert "client_gradient_subsample_class_counts" not in round_metrics
    assert len(observed_pids) == 2 and set(observed_pids) == {os.getpid()}
    # Evaluation remains outside the update-DP transcript and is still exposed
    # as aggregate validation/test metrics in this simulation.
    assert result["test_metrics"]

