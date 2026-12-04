import numpy as np
import pytest

from src import federation


def test_calibration_reserves_rare_class_private_row(monkeypatch):
    rng = np.random.default_rng(7)
    X = rng.uniform(0, np.pi, size=(15, 4))
    y = np.asarray([0] * 3 + [1] * 12)
    monkeypatch.setattr(
        federation, "compute_kernel_matrix",
        lambda values, **kwargs: (np.eye(len(values)), 0.0),
    )

    server = federation.FedQKSVMServer(n_clients=3, max_sv=10, seed=7)
    state = server.initialize(
        X, y, n_init=10, n_classes=2, landmark_source="train_holdout"
    )

    assert np.count_nonzero(state.support_labels == 0) <= 2
    assert np.count_nonzero(y == 0) - np.count_nonzero(state.support_labels == 0) >= 1


def test_calibration_rebalance_preserves_rows_without_duplication():
    X = np.arange(10, dtype=float).reshape(5, 2)
    y = np.asarray([0, 0, 1, 1, 1])
    clients = [
        (np.empty((0, 2)), np.empty((0,), dtype=int)),
        (X[:3], y[:3]),
        (X[3:], y[3:]),
    ]

    adjusted, moves = federation._rebalance_empty_clients(clients)

    assert [len(client_y) for _, client_y in adjusted] == [1, 2, 2]
    assert len(moves) == 1
    assigned = np.vstack([client_X for client_X, _ in adjusted])
    assert len(assigned) == len(X)
    assert set(map(tuple, assigned)) == set(map(tuple, X))


def test_synthetic_landmarks_need_no_training_rows(monkeypatch):
    monkeypatch.setattr(
        federation, "compute_kernel_matrix",
        lambda values, **kwargs: (np.eye(len(values)), 0.0),
    )
    server = federation.FedQKSVMServer(n_clients=2, max_sv=7, seed=23)
    state = server.initialize(
        None, None, n_classes=3, landmark_source="synthetic",
        angle_min=0.0, angle_max=np.pi,
    )

    assert state.support_vectors.shape == (7, 4)
    assert state.support_labels is None
    assert state.landmark_source == "synthetic"
    assert state.landmark_seed == 23
    assert np.all((state.support_vectors >= 0.0) & (state.support_vectors <= np.pi))


def test_public_calibration_landmarks_come_only_from_supplied_pool(monkeypatch):
    rng = np.random.default_rng(17)
    public_pool = rng.uniform(0, np.pi, size=(12, 4))
    monkeypatch.setattr(
        federation, "compute_kernel_matrix",
        lambda values, **kwargs: (np.eye(len(values)), 0.0),
    )
    server = federation.FedQKSVMServer(n_clients=2, max_sv=6, seed=17)
    state = server.initialize(
        None, None, n_classes=2, landmark_source="public_calibration",
        X_calibration_enc=public_pool,
    )

    assert state.landmark_source == "public_calibration"
    assert state.support_labels is None
    assert set(map(tuple, state.support_vectors)).issubset(set(map(tuple, public_pool)))


def test_evaluation_shards_keep_rows_client_local_and_cover_split_once():
    X = np.arange(80, dtype=float).reshape(40, 2)
    y = np.asarray([0] * 20 + [1] * 20)
    shards = federation._partition_evaluation_data(X, y, n_clients=3, seed=11)

    observed = np.vstack([part_X for part_X, _ in shards])
    observed_labels = np.concatenate([part_y for _, part_y in shards])
    assert len(observed) == len(X)
    assert set(map(tuple, observed)) == set(map(tuple, X))
    assert np.array_equal(np.sort(observed_labels), np.sort(y))
    assert all(part_X is not X for part_X, _ in shards)


def test_aggregated_confusion_metrics_match_row_metrics():
    from src.metrics import evaluate_confusion_matrix, evaluate_predictions

    y_true = np.asarray([0, 0, 1, 1, 1, 0])
    y_pred = np.asarray([0, 1, 1, 1, 0, 0])
    cm = federation.confusion_matrix(y_true, y_pred, labels=[0, 1])
    row_metrics = evaluate_predictions(
        y_true, y_pred, class_names=["Benign", "Attack"],
        task="binary", print_report=False,
    )
    aggregate_metrics = evaluate_confusion_matrix(
        cm, class_names=["Benign", "Attack"],
        task="binary", print_report=False,
    )

    assert aggregate_metrics.accuracy == row_metrics.accuracy
    assert aggregate_metrics.macro_precision == row_metrics.macro_precision
    assert aggregate_metrics.macro_recall == row_metrics.macro_recall
    assert aggregate_metrics.macro_f1 == row_metrics.macro_f1
    assert aggregate_metrics.balanced_accuracy == row_metrics.balanced_accuracy
    assert aggregate_metrics.weighted_f1 == row_metrics.weighted_f1
    assert aggregate_metrics.confusion_matrix == cm.tolist()
    assert aggregate_metrics.auc_roc is None


def test_multiclass_metrics_include_predicted_only_classes_and_fixed_label_fpr():
    from src.metrics import evaluate_confusion_matrix, evaluate_predictions

    y_true = np.asarray([0, 0, 1, 1])
    y_pred = np.asarray([0, 2, 1, 1])
    names = ["A", "B", "C", "D"]
    cm = np.asarray([
        [1, 0, 1, 0],
        [0, 2, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ])
    row_metrics = evaluate_predictions(
        y_true, y_pred, class_names=names, task="multiclass", print_report=False,
    )
    count_metrics = evaluate_confusion_matrix(
        cm, class_names=names, task="multiclass", print_report=False,
    )

    assert row_metrics.confusion_matrix == cm.tolist()
    assert row_metrics.per_class_support["C"] == 0
    assert row_metrics.per_class_f1["C"] == 0.0
    assert row_metrics.per_class_support["D"] == 0
    assert row_metrics.per_class_f1["D"] is None
    assert row_metrics.fpr == pytest.approx(0.0625)
    assert count_metrics.fpr == pytest.approx(row_metrics.fpr)
    assert count_metrics.macro_f1 == pytest.approx(row_metrics.macro_f1)
    assert count_metrics.balanced_accuracy == pytest.approx(row_metrics.balanced_accuracy)


def test_multiclass_auc_is_macro_ovr_over_supported_test_classes():
    import numpy as np
    from src.metrics import evaluate_predictions

    y_true = np.asarray([0, 1, 0, 1])  # class C has zero test support
    y_pred = np.asarray([0, 1, 1, 1])
    probabilities = np.asarray([
        [0.8, 0.2, 0.0],
        [0.2, 0.8, 0.0],
        [0.4, 0.6, 0.0],
        [0.1, 0.9, 0.0],
    ])
    metrics = evaluate_predictions(
        y_true, y_pred, y_proba=probabilities,
        class_names=["A", "B", "C"], task="multiclass", print_report=False,
    )
    unavailable = evaluate_predictions(
        y_true, y_pred, y_proba=None,
        class_names=["A", "B", "C"], task="multiclass", print_report=False,
    )

    assert metrics.auc_roc == pytest.approx(1.0)
    assert metrics.auc_pr is not None and metrics.auc_pr > 0
    assert unavailable.auc_roc is None
    assert unavailable.auc_pr is None
