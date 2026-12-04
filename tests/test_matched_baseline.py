import numpy as np
import pytest


def test_matched_objective_gradient_equals_sample_weighted_client_gradients():
    from src.baselines import _matched_federated_objective_gradient
    from src.federation import _squared_hinge_gradient

    rng = np.random.default_rng(12)
    X = rng.normal(size=(12, 5))
    y = np.asarray([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])
    partitions = [np.arange(0, 6), np.arange(6, 12)]
    W = rng.normal(size=(5, 3))
    b = rng.normal(size=3)
    central_w, central_b, central_loss = _matched_federated_objective_gradient(
        X, y, W, b, partitions, "crammer_singer"
    )

    expected_w = np.zeros_like(W)
    expected_b = np.zeros_like(b)
    expected_loss = 0.0
    for indices in partitions:
        grad_w, grad_b, loss = _squared_hinge_gradient(
            X[indices], y[indices], W, b, "crammer_singer"
        )
        weight = len(indices) / len(y)
        expected_w += weight * grad_w
        expected_b += weight * grad_b
        expected_loss += weight * loss
    assert central_w == pytest.approx(expected_w)
    assert central_b == pytest.approx(expected_b)
    assert central_loss == pytest.approx(expected_loss)


def test_matched_central_baseline_selects_checkpoint_on_validation_only():
    from src.baselines import run_matched_objective_centralized_baseline

    rng = np.random.default_rng(21)
    X_train = rng.normal(size=(12, 4))
    y_train = np.asarray([0, 1] * 6)
    partitions = [np.arange(0, 6), np.arange(6, 12)]
    X_val = rng.normal(size=(8, 4))
    y_val = np.asarray([0, 1] * 4)
    X_test = rng.normal(size=(6, 4))
    common = dict(
        X_train_features=X_train, y_train=y_train, client_indices=partitions,
        X_validation_features=X_val, y_validation=y_val,
        X_test_features=X_test, class_names=["Benign", "Attack"],
        learning_rate=0.05, regularization=0.1, total_steps=4,
    )
    first = run_matched_objective_centralized_baseline(
        **common, y_test=np.asarray([0, 1] * 3)
    )
    second = run_matched_objective_centralized_baseline(
        **common, y_test=np.asarray([1, 0] * 3)
    )
    assert first["best_step"] == second["best_step"]
    assert first["best_validation_macro_f1"] == second["best_validation_macro_f1"]
    assert "macro_f1" in first and "macro_f1" in second
