import json
import inspect

import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.federated_preprocessing import (
    ClientPreprocessingStats,
    ClientProjectionRange,
    aggregate_client_statistics,
    fit_federated_pca_state,
    prepare_federated_preprocessor,
)


def _fixture(seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(75, 7))
    X[:, -1] = 3.0  # constant feature must be removed
    return X


def _fit_from_splits(X, splits):
    arrays = [X[idx] for idx in splits]
    state, stats, ranges = prepare_federated_preprocessor(
        arrays, n_components=4, feature_names=[f"f{i}" for i in range(X.shape[1])]
    )
    return state, stats, ranges


def test_federated_mean_variance_and_covariance_match_centralized():
    X = _fixture()
    stats = [ClientPreprocessingStats.from_training_rows(part) for part in np.array_split(X, 3)]
    n, mean, covariance, _ = aggregate_client_statistics(stats)
    assert n == len(X)
    np.testing.assert_allclose(mean, X.mean(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diag(covariance), X.var(axis=0), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(covariance, np.cov(X, rowvar=False, bias=True), rtol=1e-11, atol=1e-12)


def test_federated_pca_matches_centralized_standard_scaler_pca_subspace():
    X = _fixture()
    chunks = np.array_split(np.arange(len(X)), [7, 31, 53])
    state, _, _ = _fit_from_splits(X, chunks)
    keep = np.ones(X.shape[1], dtype=bool)
    keep[list(state.removed_columns)] = False
    scaled = StandardScaler().fit_transform(X[:, keep])
    central = PCA(n_components=4).fit(scaled)
    # Compare projection matrices to tolerate eigenvector sign ambiguity.
    np.testing.assert_allclose(
        state.pca_components.T @ state.pca_components,
        central.components_.T @ central.components_, atol=1e-10, rtol=1e-10,
    )
    np.testing.assert_allclose(
        state.explained_variance_ratio,
        central.explained_variance_ratio_, atol=1e-10, rtol=1e-10,
    )
    np.testing.assert_allclose(state.pca_components @ state.pca_components.T, np.eye(4), atol=1e-12)


def test_zero_variance_feature_removed_and_small_client_supported():
    X = _fixture()
    state, stats, ranges = _fit_from_splits(X, [np.array([0]), np.arange(1, len(X))])
    assert state.removed_columns == (6,)
    assert [item.n for item in stats] == [1, len(X) - 1]
    assert len(ranges) == 2
    assert np.isfinite(state.transform(X)).all()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_training_or_holdout_values_are_rejected(bad):
    X = _fixture()
    X[0, 0] = bad
    with pytest.raises(ValueError, match="NaN or infinity"):
        ClientPreprocessingStats.from_training_rows(X)


def test_nonfinite_validation_test_transform_is_rejected():
    X = _fixture()
    state, _, _ = _fit_from_splits(X, np.array_split(np.arange(len(X)), 3))
    X_holdout = np.ones((3, X.shape[1]))
    X_holdout[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinity"):
        state.transform(X_holdout)


def test_preprocessing_state_is_deterministic_and_shared():
    X = _fixture()
    splits = np.array_split(np.arange(len(X)), 4)
    a, _, _ = _fit_from_splits(X, splits)
    b, _, _ = _fit_from_splits(X, splits)
    assert a.state_sha256() == b.state_sha256()
    assert len({a.state_sha256() for _ in range(3)}) == 1


def test_statistics_wire_payload_excludes_rows_and_labels():
    X = _fixture()
    msg = ClientPreprocessingStats.from_training_rows(X).to_wire_payload()
    serialized = json.dumps(msg)
    forbidden_names = {"X", "y", "rows", "raw_rows", "labels", "raw_labels", "samples"}
    assert not (forbidden_names & set(msg))
    assert json.dumps(X[0].tolist()) not in serialized
    assert "y" not in inspect.signature(ClientPreprocessingStats.from_training_rows).parameters
    assert msg["n"] == len(X)


def test_projection_range_payload_contains_only_train_derived_extrema():
    X = np.arange(12, dtype=float).reshape(4, 3)
    message = ClientProjectionRange.from_projected_training_rows(X, "schema").to_wire_payload()
    assert set(message) == {"feature_schema_sha256", "minimum", "maximum"}
    assert message["minimum"] == [0.0, 1.0, 2.0]
    assert message["maximum"] == [9.0, 10.0, 11.0]


def test_holdout_rows_do_not_change_fitted_preprocessing_state():
    X = _fixture()
    partitions = np.array_split(np.arange(len(X)), 3)
    state_a, _, _ = _fit_from_splits(X, partitions)
    val_a = state_a.transform(np.full((5, X.shape[1]), 0.25))
    test_b = np.full((5, X.shape[1]), -1e6)
    val_b = state_a.transform(test_b)
    assert state_a.state_sha256() == _fit_from_splits(X, partitions)[0].state_sha256()
    assert not np.array_equal(val_a, val_b)


def test_incompatible_client_feature_schema_is_rejected():
    a = ClientPreprocessingStats.from_training_rows(np.ones((2, 3)), ["a", "b", "c"])
    b = ClientPreprocessingStats.from_training_rows(np.ones((2, 3)), ["b", "a", "c"])
    with pytest.raises(ValueError, match="schemas do not match"):
        aggregate_client_statistics([a, b])


def test_federated_state_requires_enough_nonconstant_features_and_rows():
    with pytest.raises(ValueError, match="at least two pooled"):
        stats = [ClientPreprocessingStats.from_training_rows(np.ones((1, 5)))]
        fit_federated_pca_state(stats, [], n_components=4)


def test_opt_in_dataset_builder_partitions_raw_train_before_fit(monkeypatch):
    import src.data_pipeline as pipeline
    from src.config import DataConfig

    rng = np.random.default_rng(19)
    arrays = {
        "TRAIN": rng.normal(size=(60, 7)),
        "VAL": rng.normal(loc=500.0, size=(15, 7)),
        "TEST": rng.normal(loc=-500.0, size=(20, 7)),
    }
    labels = {
        "TRAIN": np.tile(np.array([0, 1, 2]), 20),
        "VAL": np.tile(np.array([0, 1, 2]), 5),
        "TEST": np.tile(np.array([0, 1]), 10),
    }

    def fake_load(path, **kwargs):
        split = kwargs["label"]
        result = (arrays[split].copy(), labels[split].copy(),
                  np.asarray([str(i) for i in labels[split]]), ["A", "B", "C"])
        if kwargs.get("return_report"):
            result += ({"feature_names": [f"f{i}" for i in range(7)],
                        "sampled_data_sha256": split.lower()},)
        return result

    monkeypatch.setattr(pipeline, "load_ciciot2023_split", fake_load)
    cfg = DataConfig(preprocessing_mode="federated_statistics", n_pca_components=4)
    result = pipeline.build_federated_preprocessed_dataset(cfg, seed=42, n_clients=3, alpha=1.0)
    assert result["preprocessor"].n_samples_fit == len(arrays["TRAIN"])
    assert result["heldout_data_used_for_fit"] is False
    assert sum(len(y) for _, y in result["preprocessing_client_data"]) == len(arrays["TRAIN"])
    np.testing.assert_array_equal(result["y_val"], labels["VAL"])
    np.testing.assert_array_equal(result["y_test"], labels["TEST"])
    assert result["preprocessing_state_sha256"] == result["preprocessor"].state_sha256()
