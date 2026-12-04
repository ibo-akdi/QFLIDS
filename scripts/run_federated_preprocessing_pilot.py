"""Synthetic smoke and controlled seed-42 preprocessing pilot.

Writes only to results/extended_validation/federated_preprocessing/.
The repository currently has no CICIoT2023 CSV files, so the controlled pilot
uses the preserved raw sampled-split artifact from the prior seed-42 run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data_pipeline import GlobalPreprocessor, dirichlet_partition
from src.federated_preprocessing import (
    ClientPreprocessingStats,
    ClientProjectionRange,
    aggregate_client_statistics,
    fit_federated_pca_state,
    prepare_federated_preprocessor,
)
from src.federation import run_federated_experiment


OUT = ROOT / "results" / "extended_validation" / "federated_preprocessing"
SOURCE_NPZ = ROOT / "results" / "academic_e1_rare_class_seed42_20261019" / "data" / "sampled_splits.npz"
SOURCE_MANIFEST = SOURCE_NPZ.with_name("split_manifest.json")
SOURCE_STATS = SOURCE_NPZ.with_name("dataset_stats.json")


def sha256_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def row_fingerprints(X: np.ndarray) -> set[bytes]:
    return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).digest() for row in X}


def metric_test(data: dict, Xtr_enc: np.ndarray, client_data, out: Path, cfg) -> dict:
    t0 = time.perf_counter()
    res = run_federated_experiment(
        client_datasets=client_data,
        X_train_enc=Xtr_enc,
        y_train=data["ytr"],
        X_val_enc=data["Xv_enc"], y_val=data["yv"],
        X_test_enc=data["Xte_enc"], y_test=data["yte"],
        class_names=data["names"].tolist(),
        n_rounds=cfg.federated.n_rounds,
        C=cfg.svm.C,
        aggregation=cfg.federated.aggregation,
        privacy_mode="locality",
        kernel_subsample=cfg.federated.kernel_subsample,
        max_sv=cfg.federated.n_nystrom_landmarks,
        landmark_source=cfg.federated.landmark_source,
        seed=42,
        results_dir=str(out),
        federated_config=cfg.federated,
        select_best_validation_checkpoint=True,
    )
    return {
        "accuracy": float(res["test_metrics"]["accuracy"]),
        "balanced_accuracy": float(res["test_metrics"]["balanced_accuracy"]),
        "macro_f1": float(res["test_metrics"]["macro_f1"]),
        "validation_macro_f1": float(res["final_global_validation_macro_f1"]),
        "best_validation_round": res.get("best_validation_round"),
        "communication_bytes": int(res["total_comm_bytes"]),
        "runtime_sec": float(time.perf_counter() - t0),
        "model_runtime_sec": float(res["total_time_sec"]),
        "landmark_sha256": res.get("landmark_sha256"),
        "nystrom_transform_sha256": res.get("nystrom_transform_sha256"),
        "round_metrics": res["round_metrics"],
    }


def run_smoke() -> dict:
    rng = np.random.default_rng(20261026)
    X = rng.normal(size=(36, 8))
    X[:, -1] = 2.0
    y = np.tile(np.array([0, 1, 2]), 12)
    chunks, part = dirichlet_partition(X, y, 3, alpha=1.0, seed=42,
                                        class_names=["Benign", "AttackA", "AttackB"])
    state, stats, ranges = prepare_federated_preprocessor(
        [x for x, _ in chunks], 4, (0.0, np.pi), [f"x{i}" for i in range(X.shape[1])]
    )
    Z = state.transform(X)
    client_z = [(state.transform(x), yy) for x, yy in chunks]
    assert Z.shape == (36, 4)
    assert all(a.shape[1] == 4 for a, _ in client_z)
    assert len({state.state_sha256() for _ in range(3)}) == 1
    payload = stats[0].to_wire_payload()
    assert "rows" not in payload and "labels" not in payload
    assert state.removed_columns == (7,)

    from tempfile import TemporaryDirectory
    with TemporaryDirectory(prefix="qfl_fedprep_smoke_") as tmp:
        fed = run_federated_experiment(
            client_datasets=client_z,
            X_train_enc=Z, y_train=y,
            X_val_enc=Z[:12], y_val=y[:12],
            X_test_enc=Z[12:24], y_test=y[12:24],
            class_names=["Benign", "AttackA", "AttackB"],
            n_rounds=2, C=1.0, aggregation="uniform", privacy_mode="locality",
            kernel_subsample=8, max_sv=4, landmark_source="synthetic", seed=42,
            results_dir=tmp, optimizer="sgd", local_epochs=1,
            learning_rate=0.05, regularization=0.1,
            select_best_validation_checkpoint=True,
        )
        assert len(fed["round_metrics"]) == 2
        assert all(row["model_delta_norm"] > 0 for row in fed["round_metrics"])
        assert fed["round_metrics"][1]["hash_before"] == fed["round_metrics"][0]["hash_after"]
        assert fed["global_model_info"]["nystrom_rank"] == 4
    return {"status": "passed", "rows": 36, "clients": [len(x) for x, _ in chunks],
            "preprocessing_state_sha256": state.state_sha256(), "stats_messages": len(stats),
            "projection_range_messages": len(ranges), "federated_rounds": 2,
            "partition": part}


def run_ciciot_pilot() -> dict:
    if not SOURCE_NPZ.is_file() or not SOURCE_MANIFEST.is_file():
        raise FileNotFoundError(
            "No source CSVs or preserved raw sampled-split artifact are available; "
            "CICIoT pilot cannot run."
        )
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(str(ROOT / "configs" / "federated_preprocessing_pilot.yaml"))
    if cfg.data.preprocessing_mode != "federated_statistics":
        raise ValueError("pilot config must explicitly select federated_statistics")
    cfg_path = OUT / "config_seed42.yaml"
    (OUT / "config_seed42.yaml").write_text(
        (ROOT / "configs" / "federated_preprocessing_pilot.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    source_manifest = json.loads(SOURCE_MANIFEST.read_text(encoding="utf-8"))
    source_stats = json.loads(SOURCE_STATS.read_text(encoding="utf-8"))
    with np.load(SOURCE_NPZ, allow_pickle=False) as z:
        data = {key: z[key].copy() for key in z.files}
    Xtr, Xv, Xte = data["Xtr"], data["Xv"], data["Xte"]
    ytr, yv, yte = data["ytr"], data["yv"], data["yte"]
    names = data["names"]
    if (len(Xtr), len(Xv), len(Xte)) != (600, 1000, 5000):
        raise ValueError("preserved split artifact does not match 600/1000/5000")
    if not all(np.isfinite(x).all() for x in (Xtr, Xv, Xte)):
        raise ValueError("source split artifact has non-finite values")

    feature_names = source_stats["raw_dataset"]["train"]["feature_names"]
    if len(feature_names) != Xtr.shape[1]:
        raise ValueError("saved CICIoT feature schema does not match sampled matrix")
    clients_raw, partition_info = dirichlet_partition(
        Xtr, ytr, n_clients=cfg.federated.n_clients,
        alpha=cfg.federated.dirichlet_alpha, seed=42, class_names=names.tolist(),
    )
    client_indices = [np.asarray(idx, dtype=int) for idx in partition_info["indices_by_client"]]
    if sorted(np.concatenate(client_indices).tolist()) != list(range(len(Xtr))):
        raise AssertionError("client partition is not a disjoint cover of training rows")
    client_arrays = [Xtr[idx] for idx in client_indices]

    # A: behavior-preserving legacy RobustScaler + PCA.
    legacy = GlobalPreprocessor(
        n_components=cfg.data.n_pca_components,
        angle_min=cfg.data.angle_range_min, angle_max=cfg.data.angle_range_max,
        random_state=cfg.data.pca_random_state,
    )
    t0 = time.perf_counter()
    legacy.fit(Xtr)
    Xtr_legacy, Xv_legacy, Xte_legacy = map(legacy.transform, (Xtr, Xv, Xte))
    legacy_prep_sec = time.perf_counter() - t0

    # B: only client-local train moments and train-only projected extrema enter
    # the coordinator's defined preprocessing messages.
    t0 = time.perf_counter()
    fed_state, client_stats, projection_ranges = prepare_federated_preprocessor(
        client_arrays, n_components=cfg.data.n_pca_components,
        angle_range=(cfg.data.angle_range_min, cfg.data.angle_range_max),
        feature_names=feature_names,
    )
    Xtr_fed, Xv_fed, Xte_fed = map(fed_state.transform, (Xtr, Xv, Xte))
    fed_prep_sec = time.perf_counter() - t0
    clients_legacy = [(Xtr_legacy[idx], ytr[idx]) for idx in client_indices]
    clients_fed = [(Xtr_fed[idx], ytr[idx]) for idx in client_indices]

    # Centralized StandardScaler + covariance PCA equivalence check only.
    central_stats = [ClientPreprocessingStats.from_training_rows(Xtr, feature_names)]
    central_n, central_mean, central_cov, central_schema = aggregate_client_statistics(central_stats)
    keep = np.ones(Xtr.shape[1], dtype=bool)
    keep[list(fed_state.removed_columns)] = False
    standardizer = StandardScaler().fit(Xtr[:, keep])
    central_scaled = standardizer.transform(Xtr[:, keep])
    central_pca = PCA(n_components=cfg.data.n_pca_components, svd_solver="full").fit(central_scaled)
    # Align the centralized reference component signs with the documented rule.
    central_components = central_pca.components_.copy()
    for row in central_components:
        pivot = int(np.argmax(np.abs(row)))
        if row[pivot] < 0:
            row *= -1
    central_projected = central_pca.transform(central_scaled)
    for j, row in enumerate(central_pca.components_):
        if np.dot(row, central_components[j]) < 0:
            central_projected[:, j] *= -1
    central_angle = MinMaxScaler(feature_range=(cfg.data.angle_range_min, cfg.data.angle_range_max), clip=True)
    central_encoded = central_angle.fit_transform(central_projected)
    max_abs_transform_difference = float(np.max(np.abs(central_encoded - Xtr_fed)))
    central_equivalence_ok = bool(max_abs_transform_difference < 1e-7)

    # Model protocol held fixed across A/B. Validation checkpoint selection is
    # performed inside the runner; test metrics are emitted once afterward.
    common = {"yv": yv, "yte": yte, "names": names}
    model_data_legacy = {**common, "ytr": ytr, "Xv_enc": Xv_legacy, "Xte_enc": Xte_legacy}
    model_data_fed = {**common, "ytr": ytr, "Xv_enc": Xv_fed, "Xte_enc": Xte_fed}
    legacy_result = metric_test(
        model_data_legacy, Xtr_legacy, clients_legacy, OUT / "legacy_robust_pca", cfg
    )
    fed_result = metric_test(
        model_data_fed, Xtr_fed, clients_fed, OUT / "federated_standard_pca", cfg
    )
    # Keep JSON compact: the full per-round history is already saved by the
    # underlying runner in each model subdirectory.
    rows = []
    for method, result in (("legacy_robust_scaler_pca", legacy_result),
                           ("federated_standard_scaler_pca", fed_result)):
        rows.append({key: value for key, value in result.items() if key != "round_metrics"} | {"method": method})
    pd.DataFrame(rows).to_csv(OUT / "preprocessing_comparison.csv", index=False)

    counts = {str(name): int(np.sum(ytr == i)) for i, name in enumerate(names)}
    partition_info_path = OUT / "client_partition.json"
    partition_info_path.write_text(json.dumps({
        "seed": 42, "alpha": cfg.federated.dirichlet_alpha,
        "n_clients": cfg.federated.n_clients,
        "indices_by_client": [idx.tolist() for idx in client_indices],
        "client_sizes": [len(idx) for idx in client_indices],
        "client_class_support": [
            {str(name): int(np.sum(ytr[idx] == i)) for i, name in enumerate(names)}
            for idx in client_indices
        ],
        "training_class_support": counts,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    # Dataset identity is represented by content hashes, not event IDs. The
    # preserved artifact's source CSVs are absent in this workspace.
    dataset_hashes = {
        "train": sha256_arrays(Xtr, ytr), "validation": sha256_arrays(Xv, yv),
        "test": sha256_arrays(Xte, yte),
    }
    manifest = {
        "status": "completed_diagnostic_pilot",
        "seed": 42,
        "config": str(cfg_path.relative_to(ROOT)),
        "source": str(SOURCE_NPZ.relative_to(ROOT)),
        "source_split_manifest": source_manifest,
        "source_csv_available": False,
        "sizes": {"train": len(Xtr), "validation": len(Xv), "test": len(Xte)},
        "feature_count": int(Xtr.shape[1]),
        "class_names": names.tolist(),
        "feature_schema_source": str(SOURCE_STATS.relative_to(ROOT)),
        "feature_schema_sha256": client_stats[0].feature_schema_sha256,
        "class_support": counts,
        "dataset_fingerprints_sha256": dataset_hashes,
        "partition": str(partition_info_path.relative_to(ROOT)),
        "preprocessing_modes_compared": ["legacy RobustScaler+PCA", "federated-statistics StandardScaler+PCA"],
        "same_split_and_client_indices": True,
        "same_quantum_kernel_optimizer_aggregation_landmark_protocol": True,
        "landmark_source": cfg.federated.landmark_source,
        "aggregation": cfg.federated.aggregation,
        "rounds": cfg.federated.n_rounds,
        "preprocessing_state_sha256": fed_state.state_sha256(),
        "client_preprocessing_state_sha256": [fed_state.state_sha256()] * cfg.federated.n_clients,
        "federated_pca_explained_variance_ratio": fed_state.explained_variance_ratio.tolist(),
        "federated_pca_total_explained_variance": float(fed_state.explained_variance_ratio.sum()),
        "pca_components_orthogonality_error": float(np.linalg.norm(
            fed_state.pca_components @ fed_state.pca_components.T - np.eye(cfg.data.n_pca_components)
        )),
        "central_standard_scaler_pca_equivalence": {
            "passed": central_equivalence_ok,
            "max_abs_encoded_train_difference": max_abs_transform_difference,
            "n": central_n,
            "schema_sha256_matches": central_schema == fed_state.feature_schema_sha256,
            "central_mean_max_abs_difference": float(np.max(np.abs(central_mean - Xtr.mean(axis=0)))),
            "central_covariance_trace": float(np.trace(central_cov)),
        },
        "preprocessing_runtime_sec": {"legacy": legacy_prep_sec, "federated_statistics": fed_prep_sec},
        "statistics_messages": [msg.to_wire_payload() for msg in client_stats],
        "projection_range_messages": [msg.to_wire_payload() for msg in projection_ranges],
        "privacy_boundary": {
            "raw_rows_or_labels_in_defined_preprocessing_payload": False,
            "same_process_server_can_access_source_arrays": True,
            "formal_dp_for_preprocessing_statistics": False,
            "secure_aggregation": False,
            "projected_min_max_shared": True,
        },
        "test_used_for_preprocessing_fit": False,
        "event_level_ids_available": False,
        "train_validation_test_feature_hash_overlap_counts": {
            "train_validation": len(row_fingerprints(Xtr) & row_fingerprints(Xv)),
            "train_test": len(row_fingerprints(Xtr) & row_fingerprints(Xte)),
        },
        "models": {"legacy": legacy_result, "federated_statistics": fed_result},
    }
    # Avoid persisting individual client moment payloads: they may leak private
    # information. Record only schema, shape and payload byte-count audit.
    manifest["statistics_messages"] = [
        {"n": m.n, "schema_sha256": m.feature_schema_sha256,
         "serialized_payload_bytes": len(json.dumps(m.to_wire_payload()).encode("utf-8"))}
        for m in client_stats
    ]
    manifest["projection_range_messages"] = [
        {"schema_sha256": m.feature_schema_sha256,
         "serialized_payload_bytes": len(json.dumps(m.to_wire_payload()).encode("utf-8"))}
        for m in projection_ranges
    ]
    manifest["preprocessing_wire_payload_bytes_total"] = sum(
        item["serialized_payload_bytes"] for item in manifest["statistics_messages"]
    ) + sum(item["serialized_payload_bytes"] for item in manifest["projection_range_messages"])
    manifest["preprocessing_wire_message_count"] = len(client_stats) + len(projection_ranges)
    (OUT / "pilot_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    smoke = run_smoke()
    (OUT / "synthetic_smoke.json").write_text(json.dumps(smoke, indent=2), encoding="utf-8")
    print(json.dumps({"smoke": smoke}, indent=2))
    if not args.smoke_only:
        result = run_ciciot_pilot()
        print(json.dumps({"pilot_status": result["status"],
                          "preprocessing_state_sha256": result["preprocessing_state_sha256"],
                          "central_equivalence": result["central_standard_scaler_pca_equivalence"],
                          "models": {k: {m: v for m, v in value.items() if m not in {"round_metrics"}}
                                    for k, value in result["models"].items()}}, indent=2))


if __name__ == "__main__":
    main()
