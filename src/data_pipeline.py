"""
=============================================================================
src/data_pipeline.py — CICIoT2023 Dataset Pipeline
=============================================================================
Project: Privacy-Preserving IIoT IDS via Federated Quantum Kernel SVM

Responsibilities:
  1. Load CICIoT2023 CSV files (stratified sampling, no leakage)
  2. Clean features: NaN, Inf, constant columns
  3. Binary + multiclass label mapping (from LABEL_TAXONOMY)
  4. Dirichlet non-IID client partitioning
  5. Global preprocessing: fit on TRAIN only, transform VAL/TEST
  6. Save/load preprocessed artifacts for reproducibility
  7. Log comprehensive dataset statistics

CRITICAL: Preprocessing is fit ONLY on training data.
          Test/val sets are only transformed. Zero leakage.
=============================================================================
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, RobustScaler

from .config import LABEL_TAXONOMY, CATEGORIES, DataConfig
from .logger import get_logger
from .provenance import fingerprint_files

warnings.filterwarnings("ignore")
log = get_logger()


# -----------------------------------------------------------------------------
# 1. Raw Data Loading
# -----------------------------------------------------------------------------

def load_ciciot2023_split(
    csv_path: str,
    n_per_class: Optional[Dict[str, int]] = None,
    n_total: Optional[int] = None,
    min_samples_per_raw_label: int = 1,
    task: str = "binary",
    seed: int = 42,
    label: str = "",
    return_report: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Load a CICIoT2023 CSV split with stratified class-aware sampling.

    Args:
        csv_path: Path to CSV file
        n_per_class: Dict {class_name: n_samples}. Overrides n_total.
        n_total: Total target sample count (stratified by class frequency).
        min_samples_per_raw_label: Minimum rows per raw label when using n_total.
        task: "binary" | "multiclass"
        seed: Random seed
        label: Display label for logging

    Returns:
        X: Feature matrix [N, d]
        y: Integer label vector [N]
        y_raw: Raw string labels [N]
        class_names: List of class names ordered by integer label
    """
    log.info(f"Loading {label}: {csv_path}")
    t0 = time.time()

    if n_total is not None and n_total < 1:
        raise ValueError("n_total must be at least 1")
    if min_samples_per_raw_label < 0:
        raise ValueError("min_samples_per_raw_label cannot be negative")
    if n_per_class is not None and any(int(value) < 0 for value in n_per_class.values()):
        raise ValueError("n_per_class values must be non-negative")

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    # Keep only a bounded, uniform-priority reservoir per raw label.  The old
    # implementation retained every row in a list of DataFrames, which could
    # exhaust RAM on the 1.6 GB CICIoT training split.
    rng = np.random.default_rng(seed)
    class_counts: Dict[str, int] = {}
    reservoirs: Dict[str, np.ndarray] = {}
    priorities: Dict[str, np.ndarray] = {}
    feature_names: Optional[List[str]] = None
    n_rows = n_nan = n_inf = 0
    chunksize = 50_000

    if n_per_class is not None:
        max_reservoir = max((max(0, int(v)) for v in n_per_class.values()), default=0)
    elif n_total is not None:
        max_reservoir = max(int(n_total), int(min_samples_per_raw_label))
    else:
        max_reservoir = None

    for chunk in pd.read_csv(csv_path, chunksize=chunksize, low_memory=False):
        if "label" not in chunk.columns:
            raise ValueError(f"'label' column not found in {csv_path}")
        labels = chunk["label"].astype("string").str.strip()
        if labels.isna().any():
            raise ValueError(f"Null labels found in {csv_path}")
        numeric = chunk.drop(columns=["label"]).select_dtypes(include=[np.number])
        current_names = list(numeric.columns)
        if feature_names is None:
            feature_names = current_names
        elif current_names != feature_names:
            raise ValueError(f"Numeric feature schema changed while reading {csv_path}")
        values = numeric.to_numpy(dtype=np.float64, copy=False)
        n_rows += len(chunk)
        n_nan += int(np.isnan(values).sum())
        n_inf += int(np.isinf(values).sum())
        values = np.nan_to_num(values, nan=0.0, posinf=1e9, neginf=-1e9)
        np.clip(values, -1e9, 1e9, out=values)

        label_values = labels.to_numpy(dtype=str)
        for raw_label in np.unique(label_values):
            row_idx = np.flatnonzero(label_values == raw_label)
            class_counts[raw_label] = class_counts.get(raw_label, 0) + len(row_idx)
            if max_reservoir is None:
                reservoirs.setdefault(raw_label, []).append(values[row_idx].copy())
                continue
            if max_reservoir == 0:
                continue

            chunk_values = values[row_idx]
            candidate_values = np.concatenate(
                [reservoirs[raw_label], chunk_values], axis=0
            ) if raw_label in reservoirs else chunk_values.copy()
            candidate_keys = np.concatenate(
                [priorities[raw_label], rng.random(len(row_idx))], axis=0
            ) if raw_label in priorities else rng.random(len(row_idx))
            keep = min(max_reservoir, len(candidate_keys))
            if len(candidate_keys) > keep:
                chosen = np.argpartition(candidate_keys, keep - 1)[:keep]
                candidate_values = candidate_values[chosen]
                candidate_keys = candidate_keys[chosen]
            reservoirs[raw_label] = candidate_values
            priorities[raw_label] = candidate_keys

    if n_rows == 0 or feature_names is None:
        raise ValueError(f"No rows or numeric features found in {csv_path}")
    if not class_counts:
        raise ValueError(f"No labeled rows found in {csv_path}")

    log.info(f"  Found {len(class_counts)} raw labels, total rows scanned: {n_rows:,}")
    log.info(f"  Numeric features: {len(feature_names)}; NaN: {n_nan:,}; Inf: {n_inf:,}")

    if n_per_class is not None:
        target_per_class = {
            cls: min(class_counts[cls], max(0, int(n_per_class.get(cls, 0))))
            for cls in class_counts
        }
    elif n_total is not None:
        # Preserve a configurable raw-label floor, then apportion remaining
        # samples by observed frequency without replacement.
        labels_sorted = sorted(class_counts)
        total_avail = sum(class_counts.values())
        minimums = {
            cls: min(class_counts[cls], int(min_samples_per_raw_label))
            for cls in labels_sorted
        }
        requested = max(int(n_total), sum(minimums.values()))
        raw_quota = {
            cls: requested * class_counts[cls] / total_avail for cls in labels_sorted
        }
        target_per_class = {
            cls: min(class_counts[cls], max(minimums[cls], int(np.floor(raw_quota[cls]))))
            for cls in labels_sorted
        }
        while sum(target_per_class.values()) < requested:
            eligible = [c for c in labels_sorted if target_per_class[c] < class_counts[c]]
            if not eligible:
                break
            cls = max(eligible, key=lambda c: (raw_quota[c] - target_per_class[c], c))
            target_per_class[cls] += 1
        while sum(target_per_class.values()) > requested:
            eligible = [c for c in labels_sorted if target_per_class[c] > minimums[c]]
            if not eligible:
                break
            cls = min(eligible, key=lambda c: (raw_quota[c] - target_per_class[c], c))
            target_per_class[cls] -= 1
    else:
        target_per_class = dict(class_counts)

    sampled_X, sampled_labels = [], []
    for cls in sorted(class_counts):
        n_take = target_per_class.get(cls, 0)
        if n_take <= 0:
            continue
        reservoir = reservoirs[cls]
        if isinstance(reservoir, list):
            reservoir = np.concatenate(reservoir, axis=0)
        n_take = min(n_take, len(reservoir))
        if n_take < len(reservoir):
            selected = rng.choice(len(reservoir), size=n_take, replace=False)
            reservoir = reservoir[selected]
        sampled_X.append(reservoir[:n_take])
        sampled_labels.extend([cls] * n_take)

    X = np.concatenate(sampled_X, axis=0)
    if not len(X):
        raise ValueError("Sampling configuration selected no rows")
    raw_labels = np.asarray(sampled_labels, dtype=str)
    shuffle_idx = rng.permutation(len(raw_labels))
    X = X[shuffle_idx]
    raw_labels = raw_labels[shuffle_idx]

    elapsed = time.time() - t0
    log.info(f"  Sampled {len(X):,} of {n_rows:,} rows in {elapsed:.1f}s")
    log.info(f"  Raw features: {len(feature_names)}; retained: {X.shape[1]}")

    y, y_raw, class_names = encode_labels(raw_labels, task=task)

    # Log class distribution
    for cname in class_names:
        idx_c = np.where(y == class_names.index(cname))[0]
        log.info(f"    {cname:20s}: {len(idx_c):6,} ({100*len(idx_c)/len(y):.1f}%)")

    if return_report:
        source_stat = Path(csv_path).resolve().stat()
        sample_digest = hashlib.sha256()
        sample_digest.update(np.ascontiguousarray(X).tobytes())
        sample_digest.update(np.asarray(raw_labels, dtype="U").tobytes())
        report = {
            "split": label,
            "sampling_policy": (
                "frequency_proportional_without_floor"
                if min_samples_per_raw_label == 0
                else "frequency_with_minimum_per_raw_label"
            ),
            "sampling_seed": int(seed),
            "requested_n_total": int(n_total) if n_total is not None else None,
            "min_samples_per_raw_label": int(min_samples_per_raw_label),
            "source_file_identity": {
                "path": str(Path(csv_path).resolve()),
                "size_bytes": int(source_stat.st_size),
                "mtime_ns": int(source_stat.st_mtime_ns),
                "content_fingerprint_sha256": fingerprint_files([csv_path]),
            },
            "sampled_data_sha256": sample_digest.hexdigest(),
            "rows_scanned": int(n_rows),
            "sampled_rows": int(len(X)),
            "raw_numeric_features": int(len(feature_names)),
            "nan_values_scanned": int(n_nan),
            "inf_values_scanned": int(n_inf),
            "raw_label_counts_scanned": {
                name: int(class_counts[name]) for name in sorted(class_counts)
            },
            "raw_label_counts_sampled": {
                name: int(np.sum(raw_labels == name)) for name in sorted(class_counts)
            },
            "feature_names": feature_names,
        }
        return X, y, y_raw, class_names, report
    return X, y, y_raw, class_names


def encode_labels(
    raw_labels: np.ndarray,
    task: str = "binary",
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Encode raw CICIoT2023 label strings to integers.

    Args:
        raw_labels: Array of raw label strings
        task: "binary" -> [0=Benign, 1=Attack]
              "multiclass" -> [0=Benign, 1=DDoS, 2=DoS, ...]

    Returns:
        y: Integer labels [N]
        y_raw: Raw string labels [N]  (original strings)
        class_names: Ordered class name list
    """
    normalized = np.asarray(raw_labels, dtype=str)
    normalized = np.char.strip(normalized)
    unknown = sorted(set(normalized) - set(LABEL_TAXONOMY))
    if unknown:
        raise ValueError(
            "Dataset contains labels missing from LABEL_TAXONOMY: "
            + ", ".join(unknown)
        )

    if task == "binary":
        y = (normalized != "BenignTraffic").astype(int)
        class_names = ["Benign", "Attack"]
        return y, normalized, class_names

    elif task == "multiclass":
        # Map raw labels -> category
        categories = []
        unknown = set()
        for raw in normalized:
            cat = LABEL_TAXONOMY.get(raw)
            categories.append(cat)
        # Keep a single, fixed category-to-ID mapping across train/val/test,
        # including categories absent from one particular split.
        cat_to_int = {cat: i for i, cat in enumerate(CATEGORIES)}
        y = np.asarray([cat_to_int[c] for c in categories], dtype=int)
        return y, normalized, list(CATEGORIES)

    else:
        raise ValueError(f"Unknown task: {task}. Must be 'binary' or 'multiclass'")


# -----------------------------------------------------------------------------
# 2. Global Preprocessing Pipeline (TRAIN-fit, then transform only)
# -----------------------------------------------------------------------------

class GlobalPreprocessor:
    """
    Federated-compatible global preprocessing pipeline.

    CRITICAL DESIGN:
    - fit() is called ONLY on training data
    - transform() is called on train/val/test
    - All clients share the SAME preprocessor (prevents feature space mismatch)
    - Saves/loads to disk for reproducibility

    Pipeline:
        RobustScaler -> PCA -> MinMaxScaler([0, π])
    """

    def __init__(
        self,
        n_components: int = 4,
        angle_min: float = 0.0,
        angle_max: float = np.pi,
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.angle_min = angle_min
        self.angle_max = angle_max
        self.random_state = random_state

        self.robust_scaler = RobustScaler()
        self.pca = PCA(n_components=n_components, random_state=random_state)
        # Keep validation/test encodings inside the circuit's configured angle
        # interval. The scaler is fit on train data only; clipping prevents
        # out-of-range held-out values from extrapolating beyond that interval.
        self.angle_scaler = MinMaxScaler(
            feature_range=(angle_min, angle_max), clip=True
        )

        self._is_fitted = False
        self._removed_cols: List[int] = []
        self._n_original_features: int = 0

    def fit(self, X_train: np.ndarray) -> "GlobalPreprocessor":
        """
        Fit preprocessor on training data ONLY.

        Args:
            X_train: Raw training feature matrix [N_train, d]

        Returns:
            self
        """
        log.info(f"[Preprocessor] Fitting on {X_train.shape} training data...")

        # Step 0: Remove constant columns
        self._n_original_features = X_train.shape[1]
        col_std = X_train.std(axis=0)
        self._removed_cols = list(np.where(col_std < 1e-10)[0])
        if self._removed_cols:
            log.warning(f"  Removing {len(self._removed_cols)} constant columns: "
                        f"{self._removed_cols[:10]}...")
        X_clean = np.delete(X_train, self._removed_cols, axis=1)
        if X_clean.ndim != 2 or X_clean.shape[1] < self.n_components:
            raise ValueError(
                f"PCA needs at least {self.n_components} non-constant features; "
                f"found shape {X_clean.shape}"
            )
        if X_clean.shape[0] < self.n_components:
            raise ValueError(
                f"PCA needs at least {self.n_components} training rows; "
                f"found {X_clean.shape[0]}"
            )

        # Step 1: RobustScaler
        X_scaled = self.robust_scaler.fit_transform(X_clean)

        # Step 2: PCA
        X_pca = self.pca.fit_transform(X_scaled)
        ev = self.pca.explained_variance_ratio_.sum()
        log.info(f"  PCA: {X_clean.shape[1]} -> {self.n_components} dims, "
                 f"explained variance = {ev:.4f} ({ev*100:.1f}%)")
        for i, r in enumerate(self.pca.explained_variance_ratio_):
            log.info(f"    PC{i+1}: {r:.4f} ({r*100:.1f}%)")

        # Step 3: Scale to [0, π]
        self.angle_scaler.fit(X_pca)

        self._is_fitted = True
        log.info(f"  Preprocessor fitted. Final dim: {self.n_components}")
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data using fitted preprocessor (train/val/test).

        NEVER call fit_transform on val/test — data leakage prevention.

        Args:
            X: Raw feature matrix [N, d]

        Returns:
            X_enc: Quantum-encoded feature matrix [N, n_components]
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before transform().")
        if X.ndim != 2 or X.shape[1] != self._n_original_features:
            raise ValueError(
                f"Expected {self._n_original_features} input features, got {X.shape}"
            )

        # Remove same constant columns identified in training
        if self._removed_cols:
            X = np.delete(X, self._removed_cols, axis=1)

        X_scaled = self.robust_scaler.transform(X)
        X_pca = self.pca.transform(X_scaled)
        return self.angle_scaler.transform(X_pca)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        """
        Fit on training data and return transformed training data.

        Convenience method = fit(X) + transform(X).
        ONLY call on training data — never on val/test.

        Args:
            X_train: Training feature matrix [N, d]

        Returns:
            X_enc: Encoded training matrix [N, n_components]
        """
        self.fit(X_train)
        return self.transform(X_train)

    def save(self, path: str) -> None:
        """Save fitted preprocessor to disk."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        log.info(f"  Preprocessor saved: {path}")

    @classmethod
    def load(cls, path: str) -> "GlobalPreprocessor":
        """Load fitted preprocessor from disk."""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        log.info(f"  Preprocessor loaded: {path}")
        return obj

    def get_info(self) -> Dict:
        """Return preprocessor metadata."""
        if not self._is_fitted:
            return {"fitted": False}
        return {
            "fitted": True,
            "n_original_features": self._n_original_features,
            "n_removed_columns": len(self._removed_cols),
            "n_pca_components": self.n_components,
            "explained_variance_ratio": self.pca.explained_variance_ratio_.tolist(),
            "total_explained_variance": float(self.pca.explained_variance_ratio_.sum()),
        }


# -----------------------------------------------------------------------------
# 3. Dirichlet Non-IID Client Partitioning
# -----------------------------------------------------------------------------

def dirichlet_partition(
    X: np.ndarray,
    y: np.ndarray,
    n_clients: int,
    alpha: float,
    seed: int = 42,
    class_names: Optional[List[str]] = None,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Dict]:
    """
    Standard class-wise Dirichlet partition for non-IID federated learning.

    For each class c, distribute its samples among K clients according to:
        proportions ~ Dirichlet(alpha, alpha, ..., alpha)

    Args:
        X: Feature matrix [N, d]
        y: Integer labels [N]
        n_clients: Number of clients K
        alpha: Dirichlet concentration parameter
                - alpha -> 0.0: extreme non-IID (each client gets 1 class)
                - alpha -> inf: IID (uniform distribution)
        seed: Random seed
        class_names: Optional class name list for logging

    Returns:
        client_datasets: List of (X_k, y_k) per client
        partition_info: Detailed statistics dict
    """
    if n_clients < 1:
        raise ValueError("n_clients must be at least 1")
    if alpha <= 0:
        raise ValueError("Dirichlet alpha must be > 0")
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of rows")
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    n_classes = len(classes)

    if class_names is None:
        class_names = [str(c) for c in classes]
    if len(class_names) <= int(np.max(classes)):
        raise ValueError("class_names must have an entry for every encoded label")

    client_indices: List[List[int]] = [[] for _ in range(n_clients)]

    # Distribute each class using Dirichlet
    for c in classes:
        class_idx = np.where(y == c)[0]
        rng.shuffle(class_idx)

        # Dirichlet proportions
        proportions = rng.dirichlet(np.ones(n_clients) * alpha)
        # Convert to cumulative split points
        proportions = np.cumsum(proportions) * len(class_idx)
        splits = [0] + [int(p) for p in proportions[:-1]] + [len(class_idx)]

        for k in range(n_clients):
            client_indices[k].extend(class_idx[splits[k]:splits[k+1]].tolist())

    # Avoid duplicating private samples if an extreme draw leaves a client
    # empty. Reassign one row from the largest client instead.
    forced_rebalance = []
    if len(y) < n_clients:
        raise ValueError("Cannot create non-empty clients when n_samples < n_clients")
    for empty_client in [k for k, idx in enumerate(client_indices) if not idx]:
        donor = max(range(n_clients), key=lambda k: len(client_indices[k]))
        if len(client_indices[donor]) <= 1:
            raise RuntimeError("Unable to rebalance empty client without duplicating rows")
        moved_idx = client_indices[donor].pop()
        client_indices[empty_client].append(moved_idx)
        forced_rebalance.append({"from": donor, "to": empty_client})

    # Build client datasets
    client_datasets = []
    partition_info = {
        "alpha": alpha,
        "n_clients": n_clients,
        "n_classes": n_classes,
        "forced_rebalance": forced_rebalance,
        # Explicit row provenance for auditing subsets and scale experiments.
        "indices_by_client": [list(map(int, idx)) for idx in client_indices],
        "clients": {},
    }

    log.info(f"\n[Partition] Dirichlet α={alpha}, {n_clients} clients")
    log.info(f"{'Client':<10} {'N':>6} {'Classes':>8} {'Imbalance':>10} {'Entropy':>8}")
    log.info("-" * 50)

    for k in range(n_clients):
        idx = np.array(client_indices[k])
        X_k = X[idx]
        y_k = y[idx]

        # Per-class counts
        class_counts = {class_names[c]: int((y_k == c).sum()) for c in classes}
        n_k = len(y_k)
        present_classes = sum(1 for v in class_counts.values() if v > 0)

        # Imbalance ratio (max/min among present classes)
        counts_present = [v for v in class_counts.values() if v > 0]
        imbalance = max(counts_present) / max(min(counts_present), 1) if counts_present else 1.0

        # Entropy
        probs = np.array([v / n_k for v in class_counts.values() if v > 0])
        entropy = -np.sum(probs * np.log(probs + 1e-10)) / np.log(n_classes + 1e-10)

        # Missing classes warning
        missing = [class_names[c] for c in classes if class_counts[class_names[c]] == 0]
        if missing:
            log.warning(f"  Client {k} missing classes: {missing}")

        log.info(f"  Client {k:<6} {n_k:>6} {present_classes:>8} {imbalance:>10.2f} {entropy:>8.4f}")

        partition_info["clients"][k] = {
            "n_samples": n_k,
            "class_counts": class_counts,
            "class_proportions": {
                name: count / n_k for name, count in class_counts.items()
            },
            "present_classes": present_classes,
            "missing_classes": missing,
            "imbalance_ratio": imbalance,
            "normalized_entropy": entropy,
        }
        client_datasets.append((X_k, y_k))

    return client_datasets, partition_info


def iid_partition_indices(
    y: np.ndarray,
    n_clients: int,
    seed: int = 42,
) -> List[np.ndarray]:
    """Return one deterministic stratified IID row-index partition.

    Callers that need aligned views of the same training rows (for example,
    raw and encoded features in a baseline comparison) should reuse these
    indices instead of independently rebuilding client datasets.
    """
    y = np.asarray(y)
    if n_clients < 1:
        raise ValueError("n_clients must be at least 1")
    if len(y) < n_clients:
        raise ValueError("Cannot create non-empty clients when n_samples < n_clients")

    rng = np.random.default_rng(seed)
    client_indices: List[List[int]] = [[] for _ in range(n_clients)]
    # Stratified random allocation gives each client approximately the same
    # class proportions while preserving every row exactly once.
    for c in np.unique(y):
        class_idx = rng.permutation(np.flatnonzero(y == c))
        for k, part in enumerate(np.array_split(class_idx, n_clients)):
            client_indices[k].extend(part.tolist())

    result = []
    for indices in client_indices:
        idx = np.asarray(indices, dtype=int)
        rng.shuffle(idx)
        result.append(idx)
    return result


def stratified_sample_indices(
    y: np.ndarray,
    n_samples: int,
    seed: int = 42,
    min_per_class: int = 1,
) -> np.ndarray:
    """Sample an exact, class-proportional subset without replacement.

    Largest-remainder allocation preserves the observed class proportions,
    subject to a minimum support floor for each class present in ``y``.
    """
    y = np.asarray(y)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("y must be a non-empty one-dimensional label array")
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if min_per_class < 0:
        raise ValueError("min_per_class cannot be negative")

    classes, counts = np.unique(y, return_counts=True)
    target = min(len(y), max(int(n_samples), int(min_per_class) * len(classes)))
    if target == len(y):
        return np.arange(len(y), dtype=int)

    ideal = target * counts.astype(float) / float(counts.sum())
    minimums = np.minimum(counts, int(min_per_class))
    quotas = np.maximum(np.floor(ideal).astype(int), minimums)
    quotas = np.minimum(quotas, counts)

    while int(quotas.sum()) > target:
        removable = np.flatnonzero(quotas > minimums)
        if not len(removable):
            raise RuntimeError("Unable to honor the requested stratified sample size")
        index = removable[np.argmin(ideal[removable] - quotas[removable])]
        quotas[index] -= 1
    while int(quotas.sum()) < target:
        available = np.flatnonzero(quotas < counts)
        if not len(available):
            break
        index = available[np.argmax(ideal[available] - quotas[available])]
        quotas[index] += 1

    rng = np.random.default_rng(seed)
    selected = []
    for class_id, quota in zip(classes, quotas):
        class_indices = np.flatnonzero(y == class_id)
        selected.extend(
            rng.choice(class_indices, size=int(quota), replace=False).tolist()
        )
    rng.shuffle(selected)
    return np.asarray(selected, dtype=int)


def iid_partition(
    X: np.ndarray,
    y: np.ndarray,
    n_clients: int,
    seed: int = 42,
    class_names: Optional[List[str]] = None,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Dict]:
    """
    IID partition: shuffle and split evenly across clients.

    Args:
        X, y: Full dataset
        n_clients: Number of clients
        seed: Random seed

    Returns:
        client_datasets, partition_info
    """
    if n_clients < 1:
        raise ValueError("n_clients must be at least 1")
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of rows")
    if len(y) < n_clients:
        raise ValueError("Cannot create non-empty clients when n_samples < n_clients")
    if class_names is None:
        classes = np.unique(y)
        class_names = [str(c) for c in range(int(np.max(classes)) + 1)]
    if len(class_names) <= int(np.max(y)):
        raise ValueError("class_names must have an entry for every encoded label")

    client_indices = iid_partition_indices(y, n_clients=n_clients, seed=seed)

    client_datasets = []
    partition_info = {
        "alpha": None,
        "partition_type": "iid_stratified",
        "n_clients": n_clients,
        "n_classes": len(np.unique(y)),
        "forced_rebalance": [],
        "clients": {},
    }
    for k, idx in enumerate(client_indices):
        y_k = y[idx]
        n_k = len(y_k)
        class_counts = {
            class_names[int(c)]: int(np.sum(y_k == c)) for c in np.unique(y)
        }
        present = [v for v in class_counts.values() if v > 0]
        probs = np.asarray(present, dtype=float) / max(n_k, 1)
        entropy = (
            float(-np.sum(probs * np.log(probs + 1e-12)) / np.log(max(len(class_counts), 2)))
            if len(probs) else 0.0
        )
        partition_info["clients"][k] = {
            "n_samples": n_k,
            "class_counts": class_counts,
            "class_proportions": {name: count / max(n_k, 1)
                                  for name, count in class_counts.items()},
            "present_classes": len(present),
            "missing_classes": [name for name, count in class_counts.items() if count == 0],
            "imbalance_ratio": max(present) / max(min(present), 1) if present else 1.0,
            "normalized_entropy": entropy,
        }
        client_datasets.append((X[idx], y_k))

    return client_datasets, partition_info


# -----------------------------------------------------------------------------
# 4. Dataset Statistics & Leakage Check
# -----------------------------------------------------------------------------

def compute_dataset_stats(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
) -> Dict:
    """Compute and log comprehensive dataset statistics."""

    stats = {}

    for split_name, X, y in [("train", X_train, y_train),
                              ("val",   X_val,   y_val),
                              ("test",  X_test,  y_test)]:
        counts = {class_names[c]: int((y == c).sum()) for c in range(len(class_names))}
        stats[split_name] = {
            "n_samples": len(y),
            "n_features": X.shape[1],
            "class_counts": counts,
            "class_fractions": {k: v / len(y) for k, v in counts.items()},
        }

    log.info("\n[Dataset Statistics]")
    log.info(f"  Train: {stats['train']['n_samples']:,} samples, "
             f"{stats['train']['n_features']} features")
    log.info(f"  Val:   {stats['val']['n_samples']:,} samples")
    log.info(f"  Test:  {stats['test']['n_samples']:,} samples")

    for split_name in ["train", "val", "test"]:
        log.info(f"\n  {split_name.upper()} class distribution:")
        for cls, cnt in stats[split_name]["class_counts"].items():
            frac = stats[split_name]["class_fractions"][cls]
            log.info(f"    {cls:20s}: {cnt:6,} ({frac*100:5.1f}%)")

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(stats, f, indent=2)
        log.info(f"  Stats saved: {save_path}")

    return stats


def check_data_leakage(
    X_train: np.ndarray,
    X_test: np.ndarray,
    tolerance: float = 1e-8,
    strict_feature_match: bool = True,
) -> bool:
    """
    Check for data leakage: test samples appearing in training set.

    Uses hashing for efficiency.

    Args:
        X_train, X_test: Feature matrices
        tolerance: Floating point tolerance for exact match

    Returns:
        True if no leakage detected. In strict mode, exact feature-vector matches
        raise ValueError; in split-file mode, they are reported as collisions.
    """
    log.info("[Leakage Check] Checking train/test overlap...")

    def row_hash(x: np.ndarray) -> str:
        return hashlib.md5(x.tobytes()).hexdigest()

    train_hashes = set(row_hash(row) for row in X_train)
    n_leaked = sum(1 for row in X_test if row_hash(row) in train_hashes)

    if n_leaked > 0:
        if strict_feature_match:
            raise ValueError(
                f"DATA LEAKAGE DETECTED: {n_leaked} test samples found in training set. "
                "This invalidates all results. Check your split logic."
            )
        log.warning(
            f"  {n_leaked} exact feature-vector collision(s) across separate source "
            "split files; feature equality alone does not identify the same record."
        )
        return True

    log.info(f"  No leakage detected. Train: {len(X_train)}, Test: {len(X_test)}")
    return True


# -----------------------------------------------------------------------------
# 5. Label Mapping I/O
# -----------------------------------------------------------------------------

def save_label_mapping(
    class_names: List[str],
    task: str,
    save_path: str,
) -> None:
    """Save label mapping to JSON."""
    mapping = {
        "task": task,
        "class_names": class_names,
        "int_to_class": {i: name for i, name in enumerate(class_names)},
        "taxonomy": LABEL_TAXONOMY,
    }
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2, ensure_ascii=False)
    log.info(f"  Label mapping saved: {save_path}")


def save_class_distribution(
    y: np.ndarray,
    class_names: List[str],
    split_name: str,
    save_path: str,
) -> None:
    """Save class distribution to CSV."""
    rows = []
    for i, name in enumerate(class_names):
        count = int((y == i).sum())
        rows.append({
            "split": split_name,
            "class_id": i,
            "class_name": name,
            "count": count,
            "fraction": count / len(y),
        })
    pd.DataFrame(rows).to_csv(save_path, index=False)
    log.info(f"  Class distribution saved: {save_path}")


def save_partition_distribution(
    client_datasets: List[Tuple[np.ndarray, np.ndarray]],
    class_names: List[str],
    save_path: str,
    alpha: Optional[float] = None,
    seed: Optional[int] = None,
) -> None:
    """Save per-client class counts, proportions, and heterogeneity metadata."""
    rows = []
    for client_id, (_, y_client) in enumerate(client_datasets):
        n_client = len(y_client)
        counts = {i: int(np.sum(y_client == i)) for i in range(len(class_names))}
        present = [v for v in counts.values() if v > 0]
        probs = np.asarray(present, dtype=float) / max(n_client, 1)
        entropy = (
            float(-np.sum(probs * np.log(probs + 1e-12)) / np.log(max(len(class_names), 2)))
            if len(probs) else 0.0
        )
        imbalance = max(present) / max(min(present), 1) if present else 1.0
        for class_id, class_name in enumerate(class_names):
            rows.append({
                "client_id": client_id,
                "alpha": alpha,
                "seed": seed,
                "n_samples": n_client,
                "class_id": class_id,
                "class_name": class_name,
                "class_count": counts[class_id],
                "class_proportion": counts[class_id] / max(n_client, 1),
                "missing_classes": sum(value == 0 for value in counts.values()),
                "imbalance_ratio": imbalance,
                "normalized_entropy": entropy,
            })
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(save_path, index=False)
    log.info(f"  Client distribution saved: {save_path}")


# -----------------------------------------------------------------------------
# 6. Convenience Pipeline Builder
# -----------------------------------------------------------------------------

def build_quantum_dataset(
    cfg_data: "DataConfig",
    seed: int = 42,
    results_dir: str = "results",
    preprocessor_save_path: Optional[str] = None,
) -> Dict:
    """
    Full pipeline: load -> clean -> encode -> preprocess -> leakage check.

    Returns dict with all splits ready for quantum kernel computation.

    Args:
        cfg_data: DataConfig
        seed: Random seed
        results_dir: Directory to save artifacts
        preprocessor_save_path: Where to save/load fitted preprocessor

    Returns:
        {
            'X_train_enc', 'y_train',
            'X_val_enc', 'y_val',
            'X_test_enc', 'y_test',
            'class_names',
            'preprocessor',
            'partition_info',  # None (set later by partitioner)
        }
    """
    os.makedirs(results_dir, exist_ok=True)
    task = cfg_data.task

    def split_floor(split_name: str) -> int:
        override = getattr(cfg_data, f"min_{split_name}_samples_per_raw_label", None)
        value = cfg_data.min_samples_per_raw_label if override is None else override
        if int(value) < 0:
            raise ValueError(f"min_{split_name}_samples_per_raw_label cannot be negative")
        return int(value)

    # Load splits. The strict clean protocol is opt-in so historical configs
    # and archived experiment behavior remain unchanged.
    if getattr(cfg_data, "clean_protocol", None):
        from .clean_data_protocol import (
            canonical_feature_id, load_clean_split, validate_disjoint_splits,
        )
        from .config import PROJECT_ROOT

        protocol = str(cfg_data.clean_protocol)
        artifact_root = Path(cfg_data.clean_data_dir)
        if not artifact_root.is_absolute():
            artifact_root = PROJECT_ROOT / artifact_root
        seed_dir = artifact_root / protocol / f"seed_{int(seed)}"
        loaded = {}
        for split_name in ("train", "validation", "test"):
            path = seed_dir / f"{split_name}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"Required clean-data artifact missing: {path}")
            loaded[split_name] = load_clean_split(path)
        feature_names = loaded["train"][3]
        if any(item[3] != feature_names for item in loaded.values()):
            raise ValueError("Clean train/validation/test feature schemas differ")
        X_train, raw_train, ids_train, _, train_report = loaded["train"]
        X_val, raw_val, ids_val, _, val_report = loaded["validation"]
        X_test, raw_test, ids_test, _, test_report = loaded["test"]
        for report in (train_report, val_report, test_report):
            report.setdefault("feature_names", feature_names)
        if not (len(X_train) == int(cfg_data.n_train_quantum)
                and len(X_val) == int(cfg_data.n_val_quantum)
                and len(X_test) == int(cfg_data.n_test_quantum)):
            raise ValueError("Clean sample sizes do not match requested config sizes")
        validate_disjoint_splits({
            "train": (X_train, raw_train),
            "validation": (X_val, raw_val),
            "test": (X_test, raw_test),
        })
        y_train, _, class_names = encode_labels(raw_train, task=task)
        y_val, _, _ = encode_labels(raw_val, task=task)
        y_test, _, _ = encode_labels(raw_test, task=task)
        if not (np.array_equal(ids_train, np.asarray([canonical_feature_id(x, feature_names) for x in X_train]))
                and np.array_equal(ids_val, np.asarray([canonical_feature_id(x, feature_names) for x in X_val]))
                and np.array_equal(ids_test, np.asarray([canonical_feature_id(x, feature_names) for x in X_test]))):
            raise ValueError("Clean artifact identity verification failed")
    else:
        X_train, y_train, _, class_names, train_report = load_ciciot2023_split(
            cfg_data.train_csv,
            n_total=cfg_data.n_train_quantum,
            min_samples_per_raw_label=split_floor("train"),
            task=task, seed=seed, label="TRAIN", return_report=True,
        )
        X_val, y_val, _, _, val_report = load_ciciot2023_split(
            cfg_data.val_csv,
            n_total=cfg_data.n_val_quantum,
            min_samples_per_raw_label=split_floor("val"),
            task=task, seed=seed + 1, label="VAL", return_report=True,
        )
        X_test, y_test, _, _, test_report = load_ciciot2023_split(
            cfg_data.test_csv,
            n_total=cfg_data.n_test_quantum,
            min_samples_per_raw_label=split_floor("test"),
            task=task, seed=seed + 2, label="TEST", return_report=True,
        )

    # Always fit on this run's sampled TRAIN split. Reusing a stale pickle
    # silently changes the feature space when seed, sample size, or dataset
    # changes. The fitted object is still persisted for reproducibility.
    preprocessor = GlobalPreprocessor(
        n_components=cfg_data.n_pca_components,
        angle_min=cfg_data.angle_range_min,
        angle_max=cfg_data.angle_range_max,
        random_state=cfg_data.pca_random_state,
    )
    preprocessor.fit(X_train)
    if preprocessor_save_path:
        preprocessor.save(preprocessor_save_path)

    X_train_enc = preprocessor.transform(X_train)
    X_val_enc   = preprocessor.transform(X_val)
    X_test_enc  = preprocessor.transform(X_test)

    log.info(f"  Encoded shapes — Train: {X_train_enc.shape}, "
             f"Val: {X_val_enc.shape}, Test: {X_test_enc.shape}")
    log.info(f"  Encoded range: [{X_train_enc.min():.4f}, {X_train_enc.max():.4f}]")

    # Leakage check (on raw features before encoding)
    if getattr(cfg_data, "clean_protocol", None):
        # Already checked fail-closed above on raw, preprocessed arrays and all
        # three split pairs. Do not fall through to the legacy warning-only path.
        pass
    elif cfg_data.check_leakage:
        # These arrays originate from separately supplied CICIoT split files.
        # Equal feature vectors can be distinct flows, so cross-file equality
        # is logged as a collision rather than treated as proof of leakage.
        check_data_leakage(X_train, X_test, strict_feature_match=False)
        check_data_leakage(X_train, X_val, strict_feature_match=False)

    # Save label mapping & distribution
    save_label_mapping(class_names, task,
                       os.path.join(results_dir, "label_mapping.json"))
    save_class_distribution(y_train, class_names, "train",
                            os.path.join(results_dir, "class_distribution_train.csv"))
    save_class_distribution(y_val, class_names, "validation",
                            os.path.join(results_dir, "class_distribution_validation.csv"))
    save_class_distribution(y_test, class_names, "test",
                            os.path.join(results_dir, "class_distribution_test.csv"))

    # Dataset stats
    stats = compute_dataset_stats(
        X_train_enc, y_train,
        X_val_enc,   y_val,
        X_test_enc,  y_test,
        class_names,
        save_path=os.path.join(results_dir, "dataset_stats.json"),
    )
    feature_names = train_report["feature_names"]
    removed_names = [feature_names[i] for i in preprocessor._removed_cols]
    stats["raw_dataset"] = {
        "train": train_report,
        "validation": val_report,
        "test": test_report,
    }
    stats["preprocessing"] = {
        "fit_split": "train",
        "raw_feature_count": len(feature_names),
        "cleaned_feature_count": len(feature_names) - len(preprocessor._removed_cols),
        "removed_constant_columns": removed_names,
        "n_pca_components": preprocessor.n_components,
        "explained_variance_ratio": preprocessor.pca.explained_variance_ratio_.tolist(),
        "total_explained_variance": float(preprocessor.pca.explained_variance_ratio_.sum()),
    }
    with open(os.path.join(results_dir, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    return {
        "X_train": X_train,
        "X_train_enc": X_train_enc,
        "y_train": y_train,
        "X_val": X_val,
        "X_val_enc": X_val_enc,
        "y_val": y_val,
        "X_test": X_test,
        "X_test_enc": X_test_enc,
        "y_test": y_test,
        "class_names": class_names,
        "preprocessor": preprocessor,
    }


def build_federated_preprocessed_dataset(
    cfg_data: "DataConfig",
    seed: int = 42,
    n_clients: int = 3,
    alpha: float = 1.0,
    feature_names: Optional[List[str]] = None,
) -> Dict:
    """Load raw splits, partition TRAIN first, then fit statistics-only preprocessing.

    This is an opt-in alternative to :func:`build_quantum_dataset`; it leaves
    the legacy RobustScaler/PCA path untouched. The implementation is a
    single-process simulation, while the preprocessing message schema itself
    contains aggregate moments and projected train extrema only.
    """
    if getattr(cfg_data, "preprocessing_mode", "centralized_legacy") != "federated_statistics":
        raise ValueError("cfg_data.preprocessing_mode must be 'federated_statistics'")
    if n_clients < 1 or alpha <= 0:
        raise ValueError("n_clients and Dirichlet alpha must be positive")
    from .federated_preprocessing import prepare_federated_preprocessor

    def split_floor(split_name: str) -> int:
        override = getattr(cfg_data, f"min_{split_name}_samples_per_raw_label", None)
        value = cfg_data.min_samples_per_raw_label if override is None else override
        if int(value) < 0:
            raise ValueError(f"min_{split_name}_samples_per_raw_label cannot be negative")
        return int(value)

    if getattr(cfg_data, "clean_protocol", None):
        from .clean_data_protocol import load_clean_split, validate_disjoint_splits
        from .config import PROJECT_ROOT
        artifact_root = Path(cfg_data.clean_data_dir)
        if not artifact_root.is_absolute():
            artifact_root = PROJECT_ROOT / artifact_root
        seed_dir = artifact_root / str(cfg_data.clean_protocol) / f"seed_{int(seed)}"
        loaded = {
            split: load_clean_split(seed_dir / f"{split}.npz")
            for split in ("train", "validation", "test")
        }
        train_item, val_item, test_item = loaded["train"], loaded["validation"], loaded["test"]
        names_clean = train_item[3]
        if any(item[3] != names_clean for item in loaded.values()):
            raise ValueError("Clean train/validation/test feature schemas differ")
        X_train, raw_train = train_item[0], train_item[1]
        X_val, raw_val = val_item[0], val_item[1]
        X_test, raw_test = test_item[0], test_item[1]
        if (len(X_train), len(X_val), len(X_test)) != (
            int(cfg_data.n_train_quantum), int(cfg_data.n_val_quantum), int(cfg_data.n_test_quantum)
        ):
            raise ValueError("Clean sample sizes do not match requested config sizes")
        validate_disjoint_splits({
            "train": (X_train, raw_train), "validation": (X_val, raw_val), "test": (X_test, raw_test),
        })
        y_train, _, class_names = encode_labels(raw_train, task=cfg_data.task)
        y_val, _, _ = encode_labels(raw_val, task=cfg_data.task)
        y_test, _, _ = encode_labels(raw_test, task=cfg_data.task)
        train_report = {"feature_names": names_clean,
                        "sampled_data_sha256": train_item[4]["selected_samples"]["train"]["feature_label_sample_sha256"]}
        val_report = {"feature_names": names_clean,
                      "sampled_data_sha256": val_item[4]["selected_samples"]["validation"]["feature_label_sample_sha256"]}
        test_report = {"feature_names": names_clean,
                       "sampled_data_sha256": test_item[4]["selected_samples"]["test"]["feature_label_sample_sha256"]}
    else:
        X_train, y_train, _, class_names, train_report = load_ciciot2023_split(
            cfg_data.train_csv, n_total=cfg_data.n_train_quantum,
            min_samples_per_raw_label=split_floor("train"), task=cfg_data.task,
            seed=seed, label="TRAIN", return_report=True,
        )
        X_val, y_val, _, _, val_report = load_ciciot2023_split(
            cfg_data.val_csv, n_total=cfg_data.n_val_quantum,
            min_samples_per_raw_label=split_floor("val"), task=cfg_data.task,
            seed=seed + 1, label="VAL", return_report=True,
        )
        X_test, y_test, _, _, test_report = load_ciciot2023_split(
            cfg_data.test_csv, n_total=cfg_data.n_test_quantum,
            min_samples_per_raw_label=split_floor("test"), task=cfg_data.task,
            seed=seed + 2, label="TEST", return_report=True,
        )
    if not (train_report["feature_names"] == val_report["feature_names"] == test_report["feature_names"]):
        raise ValueError("train/validation/test feature order differs")
    names = feature_names or train_report["feature_names"]
    if list(names) != train_report["feature_names"]:
        raise ValueError("provided feature_names do not match dataset schema order")
    raw_clients, partition_info = dirichlet_partition(
        X_train, y_train, n_clients=n_clients, alpha=alpha, seed=seed,
        class_names=class_names,
    )
    state, client_stats, projection_ranges = prepare_federated_preprocessor(
        [X_client for X_client, _ in raw_clients],
        n_components=cfg_data.n_pca_components,
        angle_range=(cfg_data.angle_range_min, cfg_data.angle_range_max),
        feature_names=names,
    )
    X_train_enc = state.transform(X_train)
    X_val_enc = state.transform(X_val)
    X_test_enc = state.transform(X_test)
    encoded_clients = [(state.transform(X_client), y_client.copy())
                       for X_client, y_client in raw_clients]
    return {
        "X_train": X_train,
        "X_train_enc": X_train_enc,
        "y_train": y_train,
        "X_val": X_val,
        "X_val_enc": X_val_enc,
        "y_val": y_val,
        "X_test": X_test,
        "X_test_enc": X_test_enc,
        "y_test": y_test,
        "class_names": class_names,
        "preprocessor": state,
        "preprocessing_mode": "federated_statistics",
        "preprocessing_state_sha256": state.state_sha256(),
        "preprocessing_client_data": encoded_clients,
        "preprocessing_client_stats": client_stats,
        "preprocessing_projection_ranges": projection_ranges,
        "partition_info": partition_info,
        "dataset_fingerprints": {
            "train": train_report["sampled_data_sha256"],
            "validation": val_report["sampled_data_sha256"],
            "test": test_report["sampled_data_sha256"],
        },
        "preprocessing_fit_split": "client-local training rows only",
        "heldout_data_used_for_fit": False,
    }
