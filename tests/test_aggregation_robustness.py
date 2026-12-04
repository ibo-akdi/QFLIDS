import numpy as np
import pytest

from src.aggregation_robustness import (
    PARTITIONS, arrays_sha256, build_partition_indices,
    label_support, map_task_labels, verify_paired_artifacts,
)
from src.data_pipeline import CATEGORIES
from src.federated_preprocessing import prepare_federated_preprocessor
from src.federation import ClientContribution, compute_aggregation_weights
from scripts.run_aggregation_robustness import expected_run_count


def test_runner_expected_row_counts_match_smoke_and_full_design():
    assert expected_run_count(smoke=True) == 16
    assert expected_run_count(smoke=False) == 96


def test_binary_label_mapping_is_benign_vs_all_attack_categories():
    y = np.arange(len(CATEGORIES), dtype=int)
    binary, names = map_task_labels(y, CATEGORIES, "binary")
    assert names == ["Benign", "Attack"]
    assert binary.tolist() == [0] + [1] * (len(CATEGORIES) - 1)


def test_multiclass_label_mapping_preserves_nine_group_ids():
    y = np.arange(len(CATEGORIES), dtype=int)
    mapped, names = map_task_labels(y, CATEGORIES, "multiclass")
    assert names == list(CATEGORIES)
    assert np.array_equal(mapped, y)


def test_label_support_accounts_for_absent_rare_class():
    y = np.array([0, 0, 1, 2, 2])
    support = label_support(y, ["Benign", "DDoS", "Malware", "Web"])
    assert support == {"Benign": 2, "DDoS": 1, "Malware": 2, "Web": 0}


@pytest.mark.parametrize("partition", list(PARTITIONS))
def test_partition_is_reproducible_and_assigns_each_row_once(partition):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(180, 5))
    y = np.repeat(np.arange(3), 60)
    kw = dict(class_names=["Benign", "DDoS", "Web"], partition=partition,
              seed=73, n_clients=3)
    a, info_a = build_partition_indices(X, y, **kw)
    b, info_b = build_partition_indices(X, y, **kw)
    assert [x.tolist() for x in a] == [x.tolist() for x in b]
    assert info_a["indices_by_client"] == info_b["indices_by_client"]
    assert sorted(np.concatenate(a).tolist()) == list(range(len(y)))


def test_aggregation_weights_normalize_for_all_four_methods():
    contributions = [
        ClientContribution(client_id=i, n_samples=n, n_classes=classes,
            class_counts=counts, gradient=np.zeros((2, 2)),
            bias_gradient=np.zeros(2), noise_quality=q)
        for i, (n, classes, counts, q) in enumerate([
            (30, 2, {"Benign": 20, "Attack": 10}, 0.9),
            (50, 1, {"Attack": 50}, 0.6),
            (40, 2, {"Benign": 10, "Attack": 30}, 0.3),
        ])
    ]
    for strategy in ("fed_sample", "fed_class", "fed_noise", "fed_class_noise_aware"):
        w = compute_aggregation_weights(contributions, strategy,
                class_weight_exp=0.5, noise_weight_exp=0.5, total_class_count=2)
        assert np.isfinite(w).all()
        assert np.all(w >= 0)
        assert w.sum() == pytest.approx(1.0)


def test_paired_hash_validation_checks_all_required_artifacts():
    reference = {k: k + "-same" for k in (
        "train_sha256", "validation_sha256", "test_sha256",
        "partition_sha256", "preprocessing_sha256", "landmark_sha256",
        "nystrom_sha256")}
    verify_paired_artifacts(reference, dict(reference))
    candidate = dict(reference, landmark_sha256="changed")
    with pytest.raises(ValueError, match="landmark_sha256"):
        verify_paired_artifacts(reference, candidate)


def test_hashes_change_when_any_split_rows_change():
    a = np.arange(20).reshape(5, 4)
    assert arrays_sha256(a) != arrays_sha256(a + 1)


def test_heldout_transform_does_not_refit_preprocessor():
    rng = np.random.default_rng(22)
    X_train = rng.normal(size=(90, 8))
    y_train = np.repeat(np.arange(3), 30)
    clients, _ = __import__("src.data_pipeline", fromlist=["dirichlet_partition"]).dirichlet_partition(
        X_train, y_train, 3, 0.5, seed=22, class_names=["A", "B", "C"])
    state, _, _ = prepare_federated_preprocessor(
        [x for x, _ in clients], n_components=4,
        feature_names=[f"f{i}" for i in range(X_train.shape[1])])
    before = state.state_sha256()
    X_val = rng.normal(size=(15, 8))
    X_test = rng.normal(size=(20, 8)) + 100
    state.transform(X_val)
    state.transform(X_test)
    assert state.state_sha256() == before
    assert state.n_samples_fit == len(X_train)

