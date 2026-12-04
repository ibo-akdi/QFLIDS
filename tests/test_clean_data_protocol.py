import json

import numpy as np
import pytest

from src.clean_data_protocol import (
    ALGORITHM_VERSION,
    apportion_targets,
    canonical_feature_id,
    load_clean_split,
    sampling_rng,
    validate_disjoint_splits,
)


def test_canonical_identity_is_exact_schema_ordered_and_label_independent():
    row = np.asarray([1.0, -0.0], dtype=np.float64)
    assert canonical_feature_id(row, ["a", "b"]) == canonical_feature_id(
        np.asarray([1.0, 0.0]), ["a", "b"]
    )
    assert canonical_feature_id(row, ["a", "b"]) != canonical_feature_id(row, ["b", "a"])
    assert canonical_feature_id(row, ["a", "b"]) != canonical_feature_id(
        np.asarray([1.0 + 1e-12, 0.0]), ["a", "b"]
    )


def test_canonical_identity_rejects_non_finite_features():
    with pytest.raises(ValueError, match="NaN/Inf"):
        canonical_feature_id([np.nan], ["x"])


def test_sampling_rng_is_deterministic_and_stream_separated():
    first = sampling_rng("natural", 42, "train").choice(1000, 50, replace=False)
    second = sampling_rng("natural", 42, "train").choice(1000, 50, replace=False)
    other_seed = sampling_rng("natural", 123, "train").choice(1000, 50, replace=False)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other_seed)


def test_clean_sampling_apportionment_respects_available_support_and_floor():
    targets = apportion_targets({"common": 90, "rare": 3}, total=20, floor=4, seed=42)
    assert targets == {"common": 17, "rare": 3}
    assert sum(targets.values()) == 20  # floor is capped by available support


def test_disjoint_split_validation_fails_on_within_and_each_cross_pair():
    a = np.asarray([[1.0], [2.0]])
    b = np.asarray([[3.0], [4.0]])
    validate_disjoint_splits({"train": (a, ["x", "x"]), "validation": (b, ["y", "y"])})
    with pytest.raises(ValueError, match="Within-split"):
        validate_disjoint_splits({"train": (np.asarray([[1.0], [1.0]]), ["x", "x"])})
    for pair in (("train", "validation"), ("train", "test"), ("validation", "test")):
        splits = {name: (np.asarray([[float(i)]]), ["same"]) for i, name in enumerate(pair)}
        splits[pair[1]] = (splits[pair[0]][0].copy(), ["same"])
        with pytest.raises(ValueError, match="Cross-split"):
            validate_disjoint_splits(splits)


def test_disjoint_split_validation_fails_closed_on_conflicting_labels():
    with pytest.raises(ValueError, match="Conflicting labels"):
        validate_disjoint_splits({
            "train": (np.asarray([[1.0]]), ["label-a"]),
            "test": (np.asarray([[1.0]]), ["label-b"]),
        })


def test_clean_artifact_loader_recomputes_identity_and_checks_schema(tmp_path):
    X = np.asarray([[1.0, 2.0], [3.0, 4.0]])
    names = ["first", "second"]
    ids = np.asarray([canonical_feature_id(row, names) for row in X])
    metadata = {"algorithm_version": ALGORITHM_VERSION, "split": "train"}
    path = tmp_path / "train.npz"
    np.savez_compressed(path, X=X, raw_labels=np.asarray(["a", "b"]),
                        feature_ids=ids, feature_names=np.asarray(names),
                        manifest_json=np.asarray(json.dumps(metadata)))
    loaded_x, labels, loaded_ids, loaded_names, meta = load_clean_split(path)
    assert np.array_equal(loaded_x, X)
    assert labels.tolist() == ["a", "b"]
    assert loaded_ids.tolist() == ids.tolist()
    assert loaded_names == names
    assert meta["split"] == "train"

    np.savez_compressed(path, X=X, raw_labels=np.asarray(["a", "b"]),
                        feature_ids=np.asarray(["bad", "bad"]), feature_names=np.asarray(names),
                        manifest_json=np.asarray("{}"))
    with pytest.raises(ValueError, match="IDs do not match"):
        load_clean_split(path)


def test_build_quantum_dataset_clean_mode_fails_closed_before_preprocessing(tmp_path):
    from src.config import DataConfig
    from src.data_pipeline import build_quantum_dataset

    protocol_root = tmp_path / "clean"
    seed_dir = protocol_root / "tiny" / "seed_42"
    seed_dir.mkdir(parents=True)
    names = ["f1", "f2"]
    splits = {
        "train": (np.asarray([[0., 0.], [1., 0.], [0., 1.], [1., 1.]]), ["BenignTraffic", "DDoS-ICMP_Flood", "BenignTraffic", "DDoS-ICMP_Flood"]),
        "validation": (np.asarray([[2., 0.], [2., 1.]]), ["BenignTraffic", "DDoS-ICMP_Flood"]),
        "test": (np.asarray([[3., 0.], [3., 1.]]), ["BenignTraffic", "DDoS-ICMP_Flood"]),
    }
    manifest = {"selected_samples": {
        name: {"feature_label_sample_sha256": f"digest-{name}"}
        for name in ("train", "validation", "test")
    }}
    for split, (X, labels) in splits.items():
        ids = np.asarray([canonical_feature_id(row, names) for row in X])
        np.savez_compressed(seed_dir / f"{split}.npz", X=X,
                            raw_labels=np.asarray(labels), feature_ids=ids,
                            feature_names=np.asarray(names),
                            manifest_json=np.asarray(json.dumps(manifest)))
    cfg = DataConfig(
        clean_protocol="tiny", clean_data_dir=str(protocol_root), task="multiclass",
        n_train_quantum=4, n_val_quantum=2, n_test_quantum=2,
        n_pca_components=1, check_leakage=True,
    )
    data = build_quantum_dataset(cfg, seed=42, results_dir=str(tmp_path / "build"))
    assert (len(data["y_train"]), len(data["y_val"]), len(data["y_test"])) == (4, 2, 2)
    assert data["preprocessor"]._is_fitted
    cfg.preprocessing_mode = "federated_statistics"
    from src.data_pipeline import build_federated_preprocessed_dataset
    federated_data = build_federated_preprocessed_dataset(
        cfg, seed=42, n_clients=1, alpha=1.0,
    )
    assert (len(federated_data["y_train"]), len(federated_data["y_val"]),
            len(federated_data["y_test"])) == (4, 2, 2)

    # A post-materialization cross-split collision must stop before model inputs
    # are returned; no legacy warning-only path is allowed in clean mode.
    X_bad = np.asarray([[0., 0.], [4., 1.]])
    labels_bad = np.asarray(["BenignTraffic", "DDoS-ICMP_Flood"])
    np.savez_compressed(seed_dir / "test.npz", X=X_bad,
                        raw_labels=labels_bad,
                        feature_ids=np.asarray([canonical_feature_id(row, names) for row in X_bad]),
                        feature_names=np.asarray(names),
                        manifest_json=np.asarray("{}"))
    with pytest.raises(ValueError, match="Cross-split overlap"):
        build_quantum_dataset(cfg, seed=42, results_dir=str(tmp_path / "build_bad"))
