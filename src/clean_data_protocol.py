"""Strict, deterministic content-grouped CICIoT2023 sampling.

This is an opt-in protocol. It never changes the legacy loader's behavior.
Canonical identity is SHA-256 over the ordered schema and finite float64
feature bytes (little-endian, signed zero normalized); labels are compared
separately so conflicting labels fail closed.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

ALGORITHM_VERSION = "ciciot-canonical-feature-group-v1"
SPLIT_PRIORITY = ("test", "validation", "train")


def sampling_rng(protocol: str, seed: int, split: str) -> np.random.Generator:
    """Versioned seed stream used by no-replacement class sampling."""
    rng_seed = int.from_bytes(hashlib.sha256(
        f"{ALGORITHM_VERSION}|{protocol}|{int(seed)}|{split}".encode("utf-8")
    ).digest()[:8], "little")
    return np.random.Generator(np.random.PCG64(rng_seed))


def canonical_feature_bytes(row: Sequence[float], feature_names: Sequence[str]) -> bytes:
    """Return exact canonical identity bytes; reject lossy/non-finite values."""
    values = np.asarray(row, dtype=np.float64)
    if values.ndim != 1 or len(values) != len(feature_names):
        raise ValueError("Feature row length does not match ordered feature schema")
    if not np.isfinite(values).all():
        raise ValueError("Clean protocol rejects NaN/Inf before identity or sampling")
    values = values.copy()
    values[values == 0.0] = 0.0  # canonicalize -0.0 without rounding other values
    schema = json.dumps(list(feature_names), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return len(schema).to_bytes(4, "little") + schema + values.astype("<f8", copy=False).tobytes()


def canonical_feature_id(row: Sequence[float], feature_names: Sequence[str]) -> str:
    return hashlib.sha256(canonical_feature_bytes(row, feature_names)).hexdigest()


def normalize_raw_label(label: str) -> str:
    value = unicodedata.normalize("NFC", str(label)).strip()
    if not value:
        raise ValueError("Empty labels are not allowed in clean protocol")
    return value


def apportion_targets(counts: Mapping[str, int], total: int, floor: int, seed: int) -> Dict[str, int]:
    """Match legacy frequency-proportional allocation with a per-label floor."""
    del seed  # allocation ties follow the legacy lexical rule; sampling uses seed
    labels = sorted(counts)
    if total < 1 or floor < 0:
        raise ValueError("total must be positive and floor non-negative")
    available = {str(k): int(v) for k, v in counts.items()}
    minimums = {c: min(available[c], floor) for c in labels}
    requested = max(int(total), sum(minimums.values()))
    denominator = sum(available.values())
    if denominator <= 0:
        return {c: 0 for c in labels}
    quotas = {c: requested * available[c] / denominator for c in labels}
    targets = {c: min(available[c], max(minimums[c], int(np.floor(quotas[c])))) for c in labels}
    while sum(targets.values()) < requested:
        eligible = [c for c in labels if targets[c] < available[c]]
        if not eligible:
            break
        c = max(eligible, key=lambda name: (quotas[name] - targets[name], name))
        targets[c] += 1
    while sum(targets.values()) > requested:
        eligible = [c for c in labels if targets[c] > minimums[c]]
        if not eligible:
            break
        c = min(eligible, key=lambda name: (quotas[name] - targets[name], name))
        targets[c] -= 1
    return targets


def validate_disjoint_splits(splits: Mapping[str, Tuple[np.ndarray, Sequence[str]]]) -> Dict[str, int]:
    """Fail closed on within-split duplicates, cross-split overlap or label conflict."""
    ids: Dict[str, List[str]] = {}
    labels_by_id: Dict[str, str] = {}
    for split, (features, labels) in splits.items():
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or len(x) != len(labels):
            raise ValueError(f"Malformed {split} arrays")
        names = [f"feature_{i}" for i in range(x.shape[1])]
        local: List[str] = []
        for row, raw in zip(x, labels):
            key = canonical_feature_id(row, names)
            lab = normalize_raw_label(str(raw))
            if key in labels_by_id and labels_by_id[key] != lab:
                raise ValueError(f"Conflicting labels for canonical feature identity in {split}")
            labels_by_id[key] = lab
            local.append(key)
        if len(local) != len(set(local)):
            raise ValueError(f"Within-split duplicate canonical feature identity in {split}")
        ids[split] = local
    keys = list(ids)
    overlaps: Dict[str, int] = {}
    for i, left in enumerate(keys):
        left_set = set(ids[left])
        for right in keys[i + 1:]:
            count = len(left_set.intersection(ids[right]))
            overlaps[f"{left}-{right}"] = count
            if count:
                raise ValueError(f"Cross-split overlap {left}/{right}: {count}")
    return overlaps


def load_clean_split(npz_path: str | Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], Dict]:
    """Load a pre-materialized clean split, validating row hashes and metadata."""
    path = Path(npz_path)
    with np.load(path, allow_pickle=False) as archive:
        X = np.asarray(archive["X"], dtype=np.float64)
        raw = np.asarray(archive["raw_labels"], dtype=str)
        row_ids = np.asarray(archive["feature_ids"], dtype=str)
        names = np.asarray(archive["feature_names"], dtype=str).tolist()
        meta = json.loads(str(archive["manifest_json"].item()))
    if len(X) != len(raw) or len(X) != len(row_ids) or X.shape[1] != len(names):
        raise ValueError(f"Malformed clean split artifact: {path}")
    recomputed = [canonical_feature_id(row, names) for row in X]
    if recomputed != row_ids.tolist():
        raise ValueError(f"Canonical feature IDs do not match clean split artifact: {path}")
    if len(set(row_ids.tolist())) != len(row_ids):
        raise ValueError(f"Duplicate feature identities in clean split artifact: {path}")
    return X, raw, row_ids, names, meta
