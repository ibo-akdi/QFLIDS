"""Helpers for matched binary/multiclass aggregation robustness studies."""
from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

from .data_pipeline import dirichlet_partition, iid_partition_indices


PARTITIONS = {"iid": None, "dirichlet_0.1": 0.1,
              "dirichlet_0.5": 0.5, "dirichlet_1.0": 1.0}
TASKS = ("binary", "multiclass")


def map_task_labels(y: np.ndarray, class_names: Sequence[str], task: str):
    labels = np.asarray(y, dtype=int)
    names = list(class_names)
    if task == "multiclass":
        return labels.copy(), names.copy()
    if task != "binary":
        raise ValueError("task must be binary or multiclass")
    benign_candidates = [i for i, name in enumerate(names)
                         if name.strip().casefold() in {"benign", "benigntraffic"}]
    if len(benign_candidates) != 1:
        raise ValueError("class_names must contain exactly one Benign label")
    benign = benign_candidates[0]
    if np.any(labels < 0) or np.any(labels >= len(names)):
        raise ValueError("labels contain ids outside class_names")
    return (labels != benign).astype(int), ["Benign", "Attack"]


def build_partition_indices(X: np.ndarray, y: np.ndarray, *,
                            class_names: Sequence[str], partition: str,
                            seed: int, n_clients: int = 3):
    if partition not in PARTITIONS:
        raise ValueError(f"unsupported partition: {partition}")
    if PARTITIONS[partition] is None:
        indices = iid_partition_indices(y, n_clients=n_clients, seed=seed)
        info = {"partition_type": "iid_stratified", "alpha": None,
                "n_clients": n_clients,
                "indices_by_client": [x.astype(int).tolist() for x in indices]}
    else:
        _, info = dirichlet_partition(
            X, y, n_clients=n_clients, alpha=PARTITIONS[partition],
            seed=seed, class_names=list(class_names))
        indices = [np.asarray(i, dtype=int) for i in info["indices_by_client"]]
    validate_partition_indices(indices, len(y))
    return indices, info


def validate_partition_indices(indices, n_rows: int) -> None:
    flattened = np.concatenate([np.asarray(i, dtype=int) for i in indices])
    if len(flattened) != n_rows or not np.array_equal(
            np.sort(flattened), np.arange(n_rows, dtype=int)):
        raise ValueError("partition must assign each training row exactly once")
    if any(len(i) == 0 for i in indices):
        raise ValueError("partition produced an empty client")


def label_support(y: np.ndarray, class_names: Sequence[str]) -> dict[str, int]:
    values = np.asarray(y, dtype=int)
    return {name: int(np.sum(values == i)) for i, name in enumerate(class_names)}


def client_distribution(y: np.ndarray, indices, class_names: Sequence[str]):
    rows = []
    for client_id, ids in enumerate(indices):
        counts = label_support(np.asarray(y)[np.asarray(ids, dtype=int)], class_names)
        rows.append({"client_id": client_id, "n_samples": int(len(ids)),
                     "class_counts": counts,
                     "missing_classes": [name for name, count in counts.items()
                                         if count == 0]})
    return rows


def arrays_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for values in arrays:
        arr = np.ascontiguousarray(values)
        digest.update(arr.dtype.str.encode("ascii"))
        digest.update(str(arr.shape).encode("ascii"))
        digest.update(arr.tobytes())
    return digest.hexdigest()


def verify_paired_artifacts(reference: dict, candidate: dict) -> None:
    keys = ("train_sha256", "validation_sha256", "test_sha256",
            "partition_sha256", "preprocessing_sha256", "landmark_sha256",
            "nystrom_sha256")
    mismatched = [key for key in keys if reference.get(key) != candidate.get(key)]
    if mismatched:
        raise ValueError("unmatched experiment artifacts: " + ", ".join(mismatched))


def assert_heldout_not_used_for_fit(state, train: np.ndarray,
                                   heldout: np.ndarray, transform):
    """A data-independent assertion used by leakage regression tests."""
    before = state.state_sha256()
    transform(heldout)
    if state.state_sha256() != before:
        raise AssertionError("held-out transform changed fitted preprocessing state")
    if len(train) != state.n_samples_fit:
        raise AssertionError("preprocessor fit sample count must equal train support")
