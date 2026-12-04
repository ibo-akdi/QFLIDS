"""Federated sufficient-statistic preprocessing for the simulated IDS pipeline.

This module defines a statistics-only client message boundary. It does not
provide cryptographic isolation, secure aggregation, or differential privacy.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable, Sequence

import numpy as np


def _as_finite_matrix(X: np.ndarray, *, name: str = "X") -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 2D matrix")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return arr


@dataclass(frozen=True)
class ClientPreprocessingStats:
    """Sufficient statistics computed from one client's TRAIN rows only."""

    n: int
    feature_schema_sha256: str
    feature_sum: np.ndarray
    feature_square_sum: np.ndarray
    cross_product_sum: np.ndarray
    local_mean: np.ndarray
    centered_cross_product: np.ndarray

    @classmethod
    def from_training_rows(
        cls, X: np.ndarray, feature_names: Sequence[str] | None = None
    ) -> "ClientPreprocessingStats":
        arr = _as_finite_matrix(X)
        if feature_names is not None and len(feature_names) != arr.shape[1]:
            raise ValueError("feature_names length does not match feature count")
        names = list(feature_names) if feature_names is not None else [
            f"feature_{i}" for i in range(arr.shape[1])
        ]
        schema = hashlib.sha256(
            json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        mean = arr.mean(axis=0, dtype=np.float64)
        centered = arr - mean
        # The raw moments are provided as requested; centered scatter is also
        # sent so aggregation can use a numerically stable Chan merge.
        return cls(
            n=int(len(arr)),
            feature_schema_sha256=schema,
            feature_sum=arr.sum(axis=0, dtype=np.float64),
            feature_square_sum=np.square(arr).sum(axis=0, dtype=np.float64),
            cross_product_sum=arr.T @ arr,
            local_mean=mean,
            centered_cross_product=centered.T @ centered,
        )

    def to_wire_payload(self) -> dict:
        """Return the complete permitted message; never includes rows or labels."""
        return {
            "n": self.n,
            "feature_schema_sha256": self.feature_schema_sha256,
            "feature_sum": self.feature_sum.tolist(),
            "feature_square_sum": self.feature_square_sum.tolist(),
            "cross_product_sum": self.cross_product_sum.tolist(),
            "local_mean": self.local_mean.tolist(),
            "centered_cross_product": self.centered_cross_product.tolist(),
        }


@dataclass(frozen=True)
class ClientProjectionRange:
    """Train-only per-component extrema used by the angle encoding stage."""

    feature_schema_sha256: str
    minimum: np.ndarray
    maximum: np.ndarray

    @classmethod
    def from_projected_training_rows(
        cls, projected: np.ndarray, schema_sha256: str
    ) -> "ClientProjectionRange":
        arr = _as_finite_matrix(projected, name="projected train rows")
        return cls(schema_sha256, arr.min(axis=0), arr.max(axis=0))

    def to_wire_payload(self) -> dict:
        return {
            "feature_schema_sha256": self.feature_schema_sha256,
            "minimum": self.minimum.tolist(),
            "maximum": self.maximum.tolist(),
        }


@dataclass(frozen=True)
class FederatedPreprocessingState:
    feature_schema_sha256: str
    n_features_in: int
    n_samples_fit: int
    removed_columns: tuple[int, ...]
    mean: np.ndarray
    scale: np.ndarray
    pca_components: np.ndarray
    pca_eigenvalues: np.ndarray
    explained_variance_ratio: np.ndarray
    angle_min: np.ndarray
    angle_max: np.ndarray
    angle_range: tuple[float, float]

    def state_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(self.feature_schema_sha256.encode("ascii"))
        h.update(str((self.n_features_in, self.n_samples_fit, self.removed_columns,
                      self.angle_range)).encode("ascii"))
        for value in (self.mean, self.scale, self.pca_components,
                      self.pca_eigenvalues, self.explained_variance_ratio,
                      self.angle_min, self.angle_max):
            h.update(np.ascontiguousarray(value, dtype=np.float64).tobytes())
        return h.hexdigest()

    def transform_pca(self, X: np.ndarray) -> np.ndarray:
        arr = _as_finite_matrix(X)
        if arr.shape[1] != self.n_features_in:
            raise ValueError("input feature count differs from fitted state")
        keep = np.ones(self.n_features_in, dtype=bool)
        keep[list(self.removed_columns)] = False
        return ((arr[:, keep] - self.mean) / self.scale) @ self.pca_components.T

    def transform(self, X: np.ndarray) -> np.ndarray:
        projected = self.transform_pca(X)
        low, high = self.angle_range
        span = self.angle_max - self.angle_min
        safe_span = np.where(span > 1e-12, span, 1.0)
        encoded = low + (projected - self.angle_min) / safe_span * (high - low)
        encoded[:, span <= 1e-12] = low
        return np.clip(encoded, low, high)


def aggregate_client_statistics(
    client_stats: Iterable[ClientPreprocessingStats],
) -> tuple[int, np.ndarray, np.ndarray, str]:
    """Merge client moments with Chan's parallel covariance identity."""
    stats = list(client_stats)
    if not stats:
        raise ValueError("at least one client statistics record is required")
    schema = stats[0].feature_schema_sha256
    d = len(stats[0].feature_sum)
    n_total = 0
    mean_total = np.zeros(d, dtype=np.float64)
    scatter_total = np.zeros((d, d), dtype=np.float64)
    for item in stats:
        if item.n < 1:
            raise ValueError("client statistics must have n >= 1")
        if item.feature_schema_sha256 != schema:
            raise ValueError("client feature schemas do not match")
        if len(item.feature_sum) != d or item.centered_cross_product.shape != (d, d):
            raise ValueError("client statistics dimensions do not match")
        n_new = n_total + item.n
        delta = item.local_mean - mean_total
        scatter_total += item.centered_cross_product
        if n_total:
            scatter_total += np.outer(delta, delta) * (n_total * item.n / n_new)
        mean_total += delta * (item.n / n_new)
        n_total = n_new
    covariance = scatter_total / n_total  # StandardScaler population variance convention.
    covariance = (covariance + covariance.T) * 0.5
    return n_total, mean_total, covariance, schema


def fit_federated_pca_state(
    client_stats: Iterable[ClientPreprocessingStats],
    client_projected_ranges: Iterable[ClientProjectionRange],
    n_components: int = 4,
    angle_range: tuple[float, float] = (0.0, float(np.pi)),
    zero_variance_tolerance: float = 1e-20,
) -> FederatedPreprocessingState:
    """Construct StandardScaler + covariance PCA + train-only angle scaling."""
    stats = list(client_stats)
    n_total, mean, raw_cov, schema = aggregate_client_statistics(stats)
    if n_total < 2:
        raise ValueError("at least two pooled training rows are required for PCA")
    variance = np.diag(raw_cov)
    if not np.isfinite(variance).all() or not np.isfinite(raw_cov).all():
        raise ValueError("aggregated covariance is non-finite")
    removed = tuple(np.flatnonzero(variance < zero_variance_tolerance).tolist())
    keep = np.ones(len(variance), dtype=bool)
    keep[list(removed)] = False
    if int(keep.sum()) < n_components:
        raise ValueError(
            f"PCA needs {n_components} non-constant features; found {int(keep.sum())}"
        )
    scales = np.sqrt(np.maximum(variance[keep], 0.0))
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("invalid StandardScaler scale")
    standardized_cov = raw_cov[np.ix_(keep, keep)] / np.outer(scales, scales)
    standardized_cov = (standardized_cov + standardized_cov.T) * 0.5
    eigvals, eigvecs = np.linalg.eigh(standardized_cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    components = eigvecs[:, :n_components].T.copy()
    # Deterministic PCA sign convention: largest-magnitude loading is positive.
    for row in components:
        pivot = int(np.argmax(np.abs(row)))
        if row[pivot] < 0:
            row *= -1.0
    total_variance = float(eigvals.sum())
    ratios = eigvals[:n_components] / total_variance if total_variance else np.zeros(n_components)

    ranges = list(client_projected_ranges)
    if not ranges:
        raise ValueError("train-only client projection ranges are required")
    if any(r.feature_schema_sha256 != schema for r in ranges):
        raise ValueError("projection range feature schema differs from statistics")
    if any(r.minimum.shape != (n_components,) or r.maximum.shape != (n_components,) for r in ranges):
        raise ValueError("projection range dimensions do not match PCA output")
    angle_min = np.min(np.stack([r.minimum for r in ranges]), axis=0)
    angle_max = np.max(np.stack([r.maximum for r in ranges]), axis=0)
    return FederatedPreprocessingState(
        feature_schema_sha256=schema,
        n_features_in=len(variance),
        n_samples_fit=n_total,
        removed_columns=removed,
        mean=mean[keep],
        scale=scales,
        pca_components=components,
        pca_eigenvalues=eigvals[:n_components],
        explained_variance_ratio=ratios,
        angle_min=angle_min,
        angle_max=angle_max,
        angle_range=(float(angle_range[0]), float(angle_range[1])),
    )


def prepare_federated_preprocessor(
    client_train_arrays: Sequence[np.ndarray],
    n_components: int = 4,
    angle_range: tuple[float, float] = (0.0, float(np.pi)),
    feature_names: Sequence[str] | None = None,
) -> tuple[FederatedPreprocessingState, list[ClientPreprocessingStats], list[ClientProjectionRange]]:
    """In-process simulation of the two statistics-only client rounds."""
    stats = [ClientPreprocessingStats.from_training_rows(x, feature_names) for x in client_train_arrays]
    n, mean, cov, schema = aggregate_client_statistics(stats)
    variance = np.diag(cov)
    removed = np.flatnonzero(variance < 1e-20)
    keep = np.ones(len(variance), dtype=bool)
    keep[removed] = False
    if int(keep.sum()) < n_components:
        raise ValueError("not enough non-constant features for requested PCA components")
    scales = np.sqrt(np.maximum(variance[keep], 0.0))
    standardized_cov = cov[np.ix_(keep, keep)] / np.outer(scales, scales)
    standardized_cov = (standardized_cov + standardized_cov.T) * 0.5
    vals, vecs = np.linalg.eigh(standardized_cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = np.maximum(vals[order], 0.0), vecs[:, order]
    components = vecs[:, :n_components].T.copy()
    for row in components:
        pivot = int(np.argmax(np.abs(row)))
        if row[pivot] < 0:
            row *= -1.0
    provisional = FederatedPreprocessingState(
        schema, len(variance), n, tuple(removed.tolist()), mean[keep], scales,
        components, vals[:n_components],
        vals[:n_components] / vals.sum() if vals.sum() else np.zeros(n_components),
        np.zeros(n_components), np.ones(n_components),
        (float(angle_range[0]), float(angle_range[1])),
    )
    ranges = [ClientProjectionRange.from_projected_training_rows(
        provisional.transform_pca(x), schema
    ) for x in client_train_arrays]
    final = fit_federated_pca_state(stats, ranges, n_components, angle_range)
    return final, stats, ranges
