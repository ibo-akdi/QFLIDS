import numpy as np
import pytest

from src.data_pipeline import dirichlet_partition
from src.federation import FedQKSVMClient
from src.scalability import (
    audit_split_content,
    communication_total,
    nested_stratified_indices,
    validate_shared_reference,
    validate_nested_subsets,
    validate_partition_indices,
)


def test_nested_scale_rows_are_reproducible_unique_and_nested():
    labels = np.repeat(np.arange(4), [80, 60, 40, 20])
    first = nested_stratified_indices(labels, [50, 100, 200], seed=42)
    again = nested_stratified_indices(labels, [50, 100, 200], seed=42)
    assert all(np.array_equal(first[size], again[size]) for size in first)
    assert validate_nested_subsets(first)
    assert len(np.unique(first[50])) == 50
    assert set(labels[first[50]]) == set(range(4))
    with pytest.raises(ValueError, match="not nested"):
        validate_nested_subsets({2: np.array([0, 1]), 3: np.array([1, 2, 3])})


def test_dirichlet_partition_exposes_disjoint_row_indices_and_preserves_rows():
    X = np.arange(240 * 4, dtype=float).reshape(240, 4)
    y = np.repeat(np.arange(4), 60)
    _, info = dirichlet_partition(X, y, n_clients=8, alpha=1.0, seed=42,
                                  class_names=["A", "B", "C", "D"])
    indices = info["indices_by_client"]
    assert validate_partition_indices(indices, len(y))
    assert sum(len(rows) for rows in indices) == len(y)
    assert [len(rows) for rows in indices] == [
        info["clients"][k]["n_samples"] for k in range(len(indices))
    ]
    assert all(len(rows) > 0 for rows in indices)
    assert isinstance(info["forced_rebalance"], list)


@pytest.mark.parametrize("n_clients", [3, 5, 8])
def test_client_count_scaling_preserves_every_training_row_once(n_clients):
    X = np.arange(600 * 4, dtype=float).reshape(600, 4)
    y = np.repeat(np.arange(9), [20, 300, 120, 60, 35, 20, 30, 8, 7])
    _, info = dirichlet_partition(
        X, y, n_clients=n_clients, alpha=1.0, seed=42,
        class_names=[str(i) for i in range(9)],
    )
    assert validate_partition_indices(info["indices_by_client"], len(y))
    assert len(info["indices_by_client"]) == n_clients
    assert all(client["n_samples"] > 0 for client in info["clients"].values())


def test_small_client_uses_available_rows_without_oversampling():
    X = np.arange(20 * 4, dtype=float).reshape(20, 4)
    y = np.array([0] * 12 + [1] * 8)
    client = FedQKSVMClient(
        client_id=0, X_local_enc=X, y_local=y, kernel_subsample=64,
        class_names=["A", "B"], seed=3, privacy_mode="none",
    )
    assert len(client._idx_sub) == len(y)
    assert len(np.unique(client._idx_sub)) == len(y)
    assert set(client.y_sub.tolist()) == {0, 1}


def test_communication_total_matches_uploaded_and_downloaded_payloads():
    assert communication_total(1234, 4321) == 5555
    with pytest.raises(ValueError, match="non-negative"):
        communication_total(-1, 10)


def test_content_audit_separates_feature_only_from_full_record_matches():
    train_X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    train_y = np.array([0, 1, 1])
    val_X = np.array([[1.0, 2.0], [7.0, 8.0]])
    val_y = np.array([1, 0])
    audit = audit_split_content({"train": (train_X, train_y), "val": (val_X, val_y)})
    pair = audit["cross_split"]["train__val"]
    assert audit["within_split"]["train"]["rows"] == 3
    assert pair["feature_match_pair_count"] == 1
    assert pair["feature_label_match_pair_count"] == 0
    assert pair["feature_match_different_label_pair_count"] == 1


def test_shared_reference_requires_exact_rows_and_labels():
    reference = {"Xtr": np.array([[1.0], [2.0]]), "ytr": np.array([0, 1])}
    assert validate_shared_reference(reference, {k: v.copy() for k, v in reference.items()},
                                     keys=("Xtr", "ytr"))
    changed = {"Xtr": reference["Xtr"].copy(), "ytr": reference["ytr"].copy()}
    changed["Xtr"][0, 0] += 1e-9
    with pytest.raises(ValueError, match="Xtr differs"):
        validate_shared_reference(reference, changed, keys=("Xtr", "ytr"))
