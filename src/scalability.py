"""Auditable dataset and communication helpers for E8 scale experiments."""
from __future__ import annotations

import hashlib
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np


def nested_stratified_indices(
    labels: np.ndarray, sizes: Iterable[int], seed: int
) -> Dict[int, np.ndarray]:
    """Build nested, no-replacement subsets with all observed classes present."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels):
        raise ValueError("labels must be a non-empty one-dimensional array")
    requested = sorted(set(int(size) for size in sizes))
    if not requested or requested[0] < 1 or requested[-1] > len(labels):
        raise ValueError("sizes must be positive and no larger than labels")
    classes = np.unique(labels)
    if requested[0] < len(classes):
        raise ValueError("smallest requested scale must contain every observed class")

    rng = np.random.default_rng(seed)
    class_rows = {cls: rng.permutation(np.flatnonzero(labels == cls)) for cls in classes}
    order: List[int] = []
    # Prefix guarantee: put one row from every class before filling proportionally.
    for cls in classes:
        order.append(int(class_rows[cls][0]))
        class_rows[cls] = class_rows[cls][1:]
    remainder = np.concatenate([rows for rows in class_rows.values() if len(rows)])
    rng.shuffle(remainder)
    order.extend(int(i) for i in remainder)
    order_array = np.asarray(order, dtype=int)
    if len(np.unique(order_array)) != len(labels):
        raise RuntimeError("Nested sampler failed to create a unique row order")
    result = {size: order_array[:size].copy() for size in requested}
    validate_nested_subsets(result)
    return result


def validate_nested_subsets(indices_by_size: Dict[int, np.ndarray]) -> bool:
    """Assert each smaller row set is a subset of the next larger row set."""
    sizes = sorted(indices_by_size)
    for smaller, larger in zip(sizes, sizes[1:]):
        left = np.asarray(indices_by_size[smaller], dtype=int)
        right = np.asarray(indices_by_size[larger], dtype=int)
        if len(left) != smaller or len(right) != larger:
            raise ValueError("subset array length does not match its size key")
        if len(np.unique(left)) != len(left) or len(np.unique(right)) != len(right):
            raise ValueError("training subset contains duplicate row indices")
        if not set(left.tolist()).issubset(set(right.tolist())):
            raise ValueError("training subsets are not nested")
    return True


def validate_partition_indices(
    indices_by_client: List[Iterable[int]], n_rows: int
) -> bool:
    """Require a non-empty, exact, disjoint partition of all training rows."""
    if n_rows < len(indices_by_client) or not indices_by_client:
        raise ValueError("partition cannot create non-empty clients")
    arrays = [np.asarray(list(rows), dtype=int) for rows in indices_by_client]
    if any(array.ndim != 1 or not len(array) for array in arrays):
        raise ValueError("empty or malformed client partition")
    joined = np.concatenate(arrays)
    if np.any(joined < 0) or np.any(joined >= n_rows):
        raise ValueError("partition contains an out-of-range row index")
    if len(np.unique(joined)) != n_rows or not np.array_equal(np.sort(joined), np.arange(n_rows)):
        raise ValueError("partition must cover every row exactly once")
    return True


def communication_total(upload_bytes: int, download_bytes: int) -> int:
    """Return validated total sent and received payload bytes."""
    upload_bytes, download_bytes = int(upload_bytes), int(download_bytes)
    if upload_bytes < 0 or download_bytes < 0:
        raise ValueError("communication byte counts must be non-negative")
    return upload_bytes + download_bytes


def row_content_hashes(X: np.ndarray, y: np.ndarray | None = None) -> tuple[list[str], list[str] | None]:
    """Hash exact feature rows and, separately, feature-plus-label records."""
    features = np.asarray(X)
    if features.ndim != 2:
        raise ValueError("X must be a two-dimensional feature matrix")
    labels = None if y is None else np.asarray(y)
    if labels is not None and (labels.ndim != 1 or len(labels) != len(features)):
        raise ValueError("y must be one-dimensional and row-aligned with X")

    def digest(*arrays: np.ndarray) -> str:
        h = hashlib.sha256()
        for array in arrays:
            contiguous = np.ascontiguousarray(array)
            h.update(str(contiguous.shape).encode())
            h.update(contiguous.dtype.str.encode())
            h.update(contiguous.tobytes())
        return h.hexdigest()

    feature_hashes = [digest(features[i]) for i in range(len(features))]
    full_hashes = None if labels is None else [
        digest(features[i], labels[i:i + 1]) for i in range(len(features))
    ]
    return feature_hashes, full_hashes


def audit_split_content(splits: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    """Summarize within-split duplicates and cross-split exact-content matches.

    A feature-only collision is reported separately from a full feature+label
    collision. Hash equality indicates identical serialized content, not record
    identity when source row IDs are unavailable.
    """
    details = {}
    hashes = {}
    for name, (X, y) in splits.items():
        feature, full = row_content_hashes(X, y)
        assert full is not None
        details[name] = {
            "rows": len(feature),
            "unique_feature_rows": len(set(feature)),
            "feature_duplicate_excess": len(feature) - len(set(feature)),
            "unique_feature_label_rows": len(set(full)),
            "feature_label_duplicate_excess": len(full) - len(set(full)),
        }
        hashes[name] = {"feature": feature, "full": full, "labels": np.asarray(y)}

    cross = {}
    names = list(splits)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            left_features, right_features = hashes[left]["feature"], hashes[right]["feature"]
            left_full, right_full = hashes[left]["full"], hashes[right]["full"]
            common_features = set(left_features) & set(right_features)
            common_full = set(left_full) & set(right_full)
            feature_pairs = []
            for lh in sorted(common_features):
                li = [j for j, value in enumerate(left_features) if value == lh]
                ri = [j for j, value in enumerate(right_features) if value == lh]
                for a in li:
                    for b in ri:
                        feature_pairs.append({
                            "left_index": a, "right_index": b,
                            "left_label": str(hashes[left]["labels"][a]),
                            "right_label": str(hashes[right]["labels"][b]),
                            "label_equal": bool(hashes[left]["labels"][a] == hashes[right]["labels"][b]),
                            "feature_sha256": lh,
                        })
            full_pairs = []
            for fh in sorted(common_full):
                li = [j for j, value in enumerate(left_full) if value == fh]
                ri = [j for j, value in enumerate(right_full) if value == fh]
                full_pairs.extend({"left_index": a, "right_index": b,
                                   "feature_label_sha256": fh}
                                  for a in li for b in ri)
            cross[f"{left}__{right}"] = {
                "feature_match_pair_count": len(feature_pairs),
                "feature_label_match_pair_count": len(full_pairs),
                "feature_match_different_label_pair_count": sum(not x["label_equal"] for x in feature_pairs),
                "feature_pairs": feature_pairs,
                "feature_label_pairs": full_pairs,
            }
    return {"within_split": details, "cross_split": cross}


def validate_shared_reference(reference: Mapping[str, np.ndarray],
                              candidate: Mapping[str, np.ndarray],
                              keys: Sequence[str] = ("Xtr", "ytr", "Xv", "yv", "Xte", "yte")) -> bool:
    """Require exact row-for-row identity for an E7/E8 common reference arm."""
    for key in keys:
        if key not in reference or key not in candidate:
            raise ValueError(f"Shared reference is missing required array {key}")
        if not np.array_equal(np.asarray(reference[key]), np.asarray(candidate[key])):
            raise ValueError(f"Shared reference array {key} differs")
    return True
