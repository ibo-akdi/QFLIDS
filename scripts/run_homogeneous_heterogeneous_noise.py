"""Paired homogeneous vs heterogeneous depolarizing-noise aggregation study.

This is a single-process simulator runner. It defaults to a seed-42 smoke
evaluation; pass --full to use all archived split rows and seeds 42, 123, 2026.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CATEGORIES, FederatedConfig, SVMConfig
from src.data_pipeline import dirichlet_partition, stratified_sample_indices
from src.federated_preprocessing import prepare_federated_preprocessor
from src import federation as federation_module
from src.federation import NISQNoiseConfig, run_federated_experiment
from src.noise_study import (
    array_fingerprint, assert_matched_scenario_artifacts,
    build_client_noise_profiles, compute_depolarizing_kernel_matrix,
    profile_manifest,
)


SEEDS = (42, 123, 2026)
STRATEGIES = (
    ("fedavg", "fed_sample", 0.0, 0.0),
    ("class_aware", "fed_class", 0.5, 0.0),
    ("noise_aware", "fed_noise", 0.0, 0.5),
    ("class_and_noise_aware", "fed_class_noise_aware", 0.5, 0.5),
)


def _sha_json(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")).hexdigest()


def _load_archived_raw_splits() -> tuple[dict[str, np.ndarray], Path, dict]:
    """Load only the preserved raw sampled split artifact; do not alter E1 files."""
    source = ROOT / "results" / "academic_e1_rare_class_seed42_20261019" / "data" / "sampled_splits.npz"
    if not source.is_file():
        raise FileNotFoundError(f"Required preserved sampled split artifact missing: {source}")
    archive = np.load(source, allow_pickle=False)
    arrays = {
        "X_train": np.asarray(archive["Xtr"], dtype=np.float64),
        "y_train": np.asarray(archive["ytr"], dtype=int),
        "X_val": np.asarray(archive["Xv"], dtype=np.float64),
        "y_val": np.asarray(archive["yv"], dtype=int),
        "X_test": np.asarray(archive["Xte"], dtype=np.float64),
        "y_test": np.asarray(archive["yte"], dtype=int),
    }
    stats_path = ROOT / "results" / "academic_e1_rare_class_seed42_20261019" / "data" / "dataset_stats.json"
    if not stats_path.is_file():
        # The feature schema is also captured in the preprocessing pilot manifest.
        stats_path = ROOT / "results" / "extended_validation" / "federated_preprocessing" / "pilot_manifest.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    feature_names = stats.get("raw_dataset", {}).get("train", {}).get("feature_names")
    if not feature_names:
        feature_names = stats.get("source_split_manifest", {}).get("feature_names")
    if not feature_names:
        feature_names = [f"feature_{i}" for i in range(arrays["X_train"].shape[1])]
    if len(feature_names) != arrays["X_train"].shape[1]:
        raise ValueError("feature schema does not match preserved split array")
    return arrays, source, {"feature_names": list(feature_names), "schema_source": str(stats_path)}


def _cached_kernel_wrapper(compute_fn):
    """Cache deterministic analytic kernel calls so methods see identical kernels."""
    cache: dict[str, np.ndarray] = {}
    stats = {"hits": 0, "misses": 0, "stochastic_bypasses": 0}

    def cached(X1, X2=None, kernel_fn=None, n_qubits=4,
               noise_cfg=None, show_progress=True, desc="Kernel"):
        if kernel_fn is not None or (noise_cfg is not None and int(noise_cfg.n_shots) > 0):
            stats["stochastic_bypasses"] += 1
            return compute_fn(X1, X2, kernel_fn, n_qubits, noise_cfg,
                              show_progress, desc)
        digest = hashlib.sha256()
        for values in (np.asarray(X1), None if X2 is None else np.asarray(X2)):
            if values is None:
                digest.update(b"symmetric")
            else:
                array = np.ascontiguousarray(values)
                digest.update(array.dtype.str.encode())
                digest.update(str(array.shape).encode())
                digest.update(array.tobytes())
        digest.update(str(n_qubits).encode())
        if noise_cfg is not None:
            config = noise_cfg.to_dict()
            config.pop("seed", None)  # analytic channel has no RNG draw
            digest.update(json.dumps(config, sort_keys=True).encode())
        key = digest.hexdigest()
        if key in cache:
            stats["hits"] += 1
            return cache[key].copy(), 0.0
        stats["misses"] += 1
        matrix, elapsed = compute_fn(
            X1, X2, kernel_fn, n_qubits, noise_cfg, show_progress, desc
        )
        cache[key] = np.asarray(matrix, dtype=float).copy()
        return matrix, elapsed

    return cached, stats


def _evaluate_support(y: np.ndarray, class_names: list[str]) -> dict:
    return {class_names[i]: int(np.sum(y == i)) for i in range(len(class_names))}


def _subset_eval(X: np.ndarray, y: np.ndarray, seed: int, smoke: bool):
    if not smoke:
        return X.copy(), y.copy(), np.arange(len(y), dtype=int)
    idx = stratified_sample_indices(y, n_samples=min(180, len(y)),
                                    seed=seed, min_per_class=20)
    return X[idx].copy(), y[idx].copy(), idx


def _run_seed(seed: int, output: Path, smoke: bool, arrays: dict,
              feature_names: list[str], source_path: Path,
              cache_stats: dict) -> list[dict]:
    seed_root = output / f"seed_{seed}"
    seed_root.mkdir(parents=True, exist_ok=False)
    X_train = arrays["X_train"]
    y_train = arrays["y_train"]
    raw_clients, partition = dirichlet_partition(
        X_train, y_train, n_clients=3, alpha=1.0, seed=seed,
        class_names=CATEGORIES,
    )
    preprocessor, client_stats, projection_ranges = prepare_federated_preprocessor(
        [x for x, _ in raw_clients], n_components=4,
        angle_range=(0.0, float(np.pi)), feature_names=feature_names,
    )
    client_indices = [np.asarray(ids, dtype=int) for ids in partition["indices_by_client"]]
    X_train_enc = preprocessor.transform(X_train)
    encoded_clients = [(preprocessor.transform(x), y.copy())
                       for x, y in raw_clients]
    X_val, y_val, val_indices = _subset_eval(
        arrays["X_val"], arrays["y_val"], seed + 701, smoke
    )
    X_test, y_test, test_indices = _subset_eval(
        arrays["X_test"], arrays["y_test"], seed + 702, smoke
    )
    X_val_enc = preprocessor.transform(X_val)
    X_test_enc = preprocessor.transform(X_test)
    (seed_root / "partition.json").write_text(
        json.dumps(partition, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (seed_root / "evaluation_indices.json").write_text(json.dumps({
        "validation_indices_in_preserved_split": val_indices.tolist(),
        "test_indices_in_preserved_split": test_indices.tolist(),
        "validation_support": _evaluate_support(y_val, CATEGORIES),
        "test_support": _evaluate_support(y_test, CATEGORIES),
        "selection": "validation Macro-F1 only; test used after checkpoint selected",
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    common = {
        "train_fingerprint": array_fingerprint(X_train, y_train),
        "validation_fingerprint": array_fingerprint(X_val, y_val),
        "test_fingerprint": array_fingerprint(X_test, y_test),
        "partition_fingerprint": _sha_json(partition["indices_by_client"]),
        "preprocessing_state_sha256": preprocessor.state_sha256(),
    }
    base_manifest = {
        "seed": int(seed), "source_artifact": str(source_path.relative_to(ROOT)),
        "source_csv_available": False,
        "data_sizes": {"train": len(y_train), "validation": len(y_val), "test": len(y_test)},
        "class_names": CATEGORIES,
        "support": {"train": _evaluate_support(y_train, CATEGORIES),
                    "validation": _evaluate_support(y_val, CATEGORIES),
                    "test": _evaluate_support(y_test, CATEGORIES)},
        **common,
        "preprocessing_mode": "federated_statistics",
        "preprocessing_fit_data": "training rows partitioned by Dirichlet alpha=1 before client moments; validation/test transform-only",
        "preprocessing_equivalence": "statistics aggregation; no held-out rows used in fit",
        "client_statistics_payload_bytes": int(sum(len(json.dumps(
            item.to_wire_payload(), separators=(",", ":")
        ).encode("utf-8")) for item in client_stats)),
        "client_range_payload_bytes": int(sum(len(json.dumps(
            item.to_wire_payload(), separators=(",", ":")
        ).encode("utf-8")) for item in projection_ranges)),
        "n_clients": 3, "partition": "Dirichlet alpha=1.0",
        "rank": 8 if smoke else 16,
        "kernel_subsample": 16 if smoke else 64,
        "optimizer": ("SMOKE ONLY: SGD; Crammer-Singer squared hinge; local epochs=1; lr=0.20; regularization=0.20; rounds=1"
                      if smoke else "SGD; Crammer-Singer squared hinge; local epochs=3; lr=0.20; regularization=0.20; rounds=5"),
        "aggregation_strategies": (["fedavg", "noise_aware"] if smoke else [s[0] for s in STRATEGIES]),
        "checkpoint_selection": "best validation Macro-F1; test evaluated only after selection",
        "execution_scope": "single-process software simulation; no physical QPU/network claims",
        "noise_simulator": "vectorized density-matrix channel calculation numerically checked against PennyLane default.mixed; max absolute error <= 8e-13 on validation inputs",
        "smoke": bool(smoke),
    }
    (seed_root / "seed_manifest.json").write_text(
        json.dumps(base_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    scenario_hashes: dict[str, dict] = {}
    result_rows: list[dict] = []
    selected_strategies = STRATEGIES if not smoke else (STRATEGIES[0], STRATEGIES[2])
    for scenario in ("homogeneous", "heterogeneous"):
        profiles = build_client_noise_profiles(scenario, seed)
        rates = [profile.p_depolarizing for profile in profiles]
        if not np.isclose(np.mean(rates), 0.020):
            raise AssertionError("noise mean does not match the paired target")
        scenario_dir = seed_root / scenario
        scenario_dir.mkdir()
        (scenario_dir / "profiles.json").write_text(json.dumps({
            "scenario": scenario, "channel_family": "PennyLane single-qubit depolarizing channel",
            "configured_rates": rates, "mean_configured_rate": float(np.mean(rates)),
            "profiles": profile_manifest(profiles),
            "semantics": "Applied after every RY and after every ZZ as independent single-qubit channels; after ZZ each wire uses min(2p,1). Rates are simulator parameters, not device-calibrated error rates.",
            "mean_matching_scope": "Arithmetic mean of configured per-client p only; effective kernel distortion is measured and may not match.",
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        scenario_rows = []
        for label, strategy, class_exp, noise_exp in selected_strategies:
            run_dir = scenario_dir / label
            run_start = time.perf_counter()
            result = run_federated_experiment(
                client_datasets=encoded_clients,
                X_train_enc=X_train_enc, y_train=y_train,
                X_val_enc=X_val_enc, y_val=y_val,
                X_test_enc=X_test_enc, y_test=y_test,
                class_names=CATEGORIES, n_rounds=1 if smoke else 5, C=5.0,
                aggregation=strategy,
                class_weight_exp=class_exp, noise_weight_exp=noise_exp,
                noise_configs=profiles, privacy_mode="locality",
                kernel_subsample=16 if smoke else 64,
                max_sv=8 if smoke else 16, seed=seed,
                results_dir=str(run_dir), checkpoint_every=0,
                optimizer="sgd", local_epochs=1 if smoke else 3, learning_rate=0.20,
                regularization=0.20, multiclass_strategy="crammer_singer",
                landmark_source="synthetic", angle_min=0.0, angle_max=float(np.pi),
                select_best_validation_checkpoint=True,
                federated_config=FederatedConfig(
                    n_clients=3, n_rounds=1 if smoke else 5, partition_type="dirichlet",
                    dirichlet_alpha=1.0, aggregation=strategy,
                    optimizer="sgd", local_epochs=3, learning_rate=0.20,
                    regularization=0.20, multiclass_strategy="crammer_singer",
                    n_nystrom_landmarks=8 if smoke else 16,
                    kernel_subsample=16 if smoke else 64,
                    landmark_source="synthetic", random_seed=seed,
                ),
            )
            elapsed = time.perf_counter() - run_start
            run_manifest = json.loads((run_dir / "experiment_manifest.json").read_text(encoding="utf-8"))
            test_metrics = result["test_metrics"]
            row = {
                "seed": int(seed), "scenario": scenario, "strategy": label,
                "accuracy": float(test_metrics["accuracy"]),
                "balanced_accuracy": float(test_metrics["balanced_accuracy"]),
                "macro_f1": float(test_metrics["macro_f1"]),
                "test_support": json.dumps(_evaluate_support(y_test, CATEGORIES), ensure_ascii=False),
                "per_class_precision": json.dumps({name: test_metrics.get(f"per_class_precision_{name.lower()}") for name in CATEGORIES}, ensure_ascii=False),
                "per_class_recall": json.dumps({name: test_metrics.get(f"per_class_recall_{name.lower()}") for name in CATEGORIES}, ensure_ascii=False),
                "per_class_f1": json.dumps({name: test_metrics.get(f"per_class_f1_{name.lower()}") for name in CATEGORIES}, ensure_ascii=False),
                "confusion_matrix": test_metrics.get("confusion_matrix"),
                "best_validation_macro_f1": float(result["best_validation_macro_f1"]),
                "best_validation_round": int(result["best_validation_round"]),
                "runtime_sec": float(elapsed),
                "total_comm_bytes": int(result["total_comm_bytes"]),
                "client_noise_quality": json.dumps([x.get("client_noise_quality") for x in result["round_metrics"]]),
                "client_noise_quality_components": json.dumps([x.get("client_noise_quality_components") for x in result["round_metrics"]]),
                "client_depolarizing_rates": json.dumps([p.p_depolarizing for p in profiles]),
                "aggregation_weights_by_round": json.dumps([x.get("aggregation_weights") for x in result["round_metrics"]]),
                "round_metrics": json.dumps(result["round_metrics"]),
                "landmark_sha256": run_manifest.get("landmark_sha256"),
                "nystrom_transform_sha256": run_manifest.get("nystrom_transform_sha256"),
                "dataset_fingerprint_sha256": run_manifest.get("dataset_fingerprint_sha256"),
                "preprocessing_state_sha256": common["preprocessing_state_sha256"],
                "completion_status": run_manifest.get("completion_status"),
                "run_manifest": str((run_dir / "experiment_manifest.json").relative_to(output)),
            }
            (run_dir / "paired_run_summary.json").write_text(
                json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            scenario_rows.append(row)
            result_rows.append(row)
        quality_arm = next(row for row in scenario_rows if row["strategy"] == "noise_aware")
        quality_rounds = json.loads(quality_arm["client_noise_quality_components"])
        quality_by_client = quality_rounds[0]
        if len(quality_by_client) != 3:
            raise AssertionError("noise-aware arm did not report all client kernel diagnostics")
        for row in scenario_rows:
            row["noise_quality_reference_by_client"] = json.dumps(
                [float(quality_by_client[i]["noise_quality"]) for i in range(3)]
            )
            row["kernel_distortion_reference_by_client"] = json.dumps(
                [float(quality_by_client[i]["relative_frobenius_distortion"]) for i in range(3)]
            )
            run_dir = output / Path(row["run_manifest"]).parent
            (run_dir / "paired_run_summary.json").write_text(
                json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        hashes = dict(common)
        hashes["landmark_sha256"] = scenario_rows[0]["landmark_sha256"]
        hashes["nystrom_transform_sha256"] = scenario_rows[0]["nystrom_transform_sha256"]
        for row in scenario_rows:
            candidate = dict(common)
            candidate["landmark_sha256"] = row["landmark_sha256"]
            candidate["nystrom_transform_sha256"] = row["nystrom_transform_sha256"]
            assert_matched_scenario_artifacts(hashes, candidate)
        scenario_hashes[scenario] = hashes
        if len({row["landmark_sha256"] for row in scenario_rows}) != 1:
            raise AssertionError(f"landmarks differ among {scenario} aggregation methods")
        if len({row["nystrom_transform_sha256"] for row in scenario_rows}) != 1:
            raise AssertionError(f"Nyström map differs among {scenario} aggregation methods")
    assert_matched_scenario_artifacts(
        scenario_hashes["homogeneous"], scenario_hashes["heterogeneous"]
    )
    return result_rows


def _write_summaries(output: Path, rows: list[dict], cache_stats: dict, smoke: bool):
    raw = pd.DataFrame(rows)
    raw.to_csv(output / "raw_results.csv", index=False)
    summaries = []
    for (scenario, strategy), group in raw.groupby(["scenario", "strategy"], sort=False):
        row = {"scenario": scenario, "strategy": strategy,
               "n_seeds": int(group.seed.nunique())}
        for metric in ("accuracy", "balanced_accuracy", "macro_f1", "runtime_sec", "total_comm_bytes"):
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sample_sd"] = float(values.std(ddof=1)) if len(values) > 1 else None
            # Descriptive t interval; df=2 for three-seed analysis. Not a superiority test.
            if len(values) == 3:
                sem = float(values.std(ddof=1) / np.sqrt(3))
                row[f"{metric}_ci95_t_low"] = float(values.mean() - 4.302653 * sem)
                row[f"{metric}_ci95_t_high"] = float(values.mean() + 4.302653 * sem)
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(output / "summary.csv", index=False)
    paired = []
    if raw.seed.nunique() > 1:
        for seed in sorted(raw.seed.unique()):
            by_key = raw[raw.seed == seed].set_index(["scenario", "strategy"])
            for scenario in ("homogeneous", "heterogeneous"):
                for strategy, _, _, _ in STRATEGIES[1:]:
                    ref, cand = by_key.loc[(scenario, "fedavg")], by_key.loc[(scenario, strategy)]
                    paired.append({
                        "seed": int(seed), "scenario": scenario,
                        "comparison": f"{strategy} - fedavg",
                        "macro_f1_difference": float(cand.macro_f1-ref.macro_f1),
                        "balanced_accuracy_difference": float(cand.balanced_accuracy-ref.balanced_accuracy),
                    })
            for strategy, _, _, _ in STRATEGIES:
                h, t = by_key.loc[("homogeneous", strategy)], by_key.loc[("heterogeneous", strategy)]
                paired.append({
                    "seed": int(seed), "scenario": "heterogeneous_minus_homogeneous",
                    "comparison": strategy,
                    "macro_f1_difference": float(t.macro_f1-h.macro_f1),
                    "balanced_accuracy_difference": float(t.balanced_accuracy-h.balanced_accuracy),
                })
            ref_h = by_key.loc[("homogeneous", "fedavg")]
            ref_t = by_key.loc[("heterogeneous", "fedavg")]
            for strategy, _, _, _ in STRATEGIES[1:]:
                h_method = by_key.loc[("homogeneous", strategy)]
                t_method = by_key.loc[("heterogeneous", strategy)]
                paired.append({
                    "seed": int(seed), "scenario": "difference_in_differences_vs_fedavg",
                    "comparison": strategy,
                    "macro_f1_difference": float(
                        (t_method.macro_f1-ref_t.macro_f1)
                        - (h_method.macro_f1-ref_h.macro_f1)
                    ),
                    "balanced_accuracy_difference": float(
                        (t_method.balanced_accuracy-ref_t.balanced_accuracy)
                        - (h_method.balanced_accuracy-ref_h.balanced_accuracy)
                    ),
                })
    pd.DataFrame(paired).to_csv(output / "paired_differences.csv", index=False)
    paired_frame = pd.DataFrame(paired)
    paired_summaries = []
    if not paired_frame.empty:
        for (scenario, comparison), group in paired_frame.groupby(
            ["scenario", "comparison"], sort=False
        ):
            row = {"scenario": scenario, "comparison": comparison,
                   "n_seed_pairs": int(group.seed.nunique()),
                   "ci_method": "two-sided Student-t interval on paired seed differences; df=2 for n=3; descriptive only"}
            for metric in ("macro_f1_difference", "balanced_accuracy_difference"):
                values = group[metric].astype(float).to_numpy()
                mean = float(values.mean())
                sd = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
                half = float(4.302653 * sd / np.sqrt(len(values))) if len(values) == 3 else float("nan")
                row[f"{metric}_mean"] = mean
                row[f"{metric}_sample_sd"] = sd
                row[f"{metric}_ci95_t_low"] = mean - half
                row[f"{metric}_ci95_t_high"] = mean + half
            paired_summaries.append(row)
    pd.DataFrame(paired_summaries).to_csv(
        output / "paired_effect_summary.csv", index=False
    )
    diagnostic_rows = []
    for _, row in raw.iterrows():
        profiles = json.loads(row["client_depolarizing_rates"])
        quality = json.loads(row["noise_quality_reference_by_client"])
        distortion = json.loads(row["kernel_distortion_reference_by_client"])
        rounds = json.loads(row["round_metrics"])
        for round_item in rounds:
            weights = round_item.get("aggregation_weights", [])
            for client_id, p_value in enumerate(profiles):
                components_by_round = round_item.get("client_noise_quality_components")
                component = (components_by_round[client_id]
                             if components_by_round else None)
                diagnostic_rows.append({
                    "seed": int(row["seed"]), "scenario": row["scenario"],
                    "strategy": row["strategy"], "round": int(round_item["round"]),
                    "client_id": client_id, "p_depolarizing": float(p_value),
                    "noise_quality_reference": float(quality[client_id]),
                    "relative_frobenius_distortion_reference": float(distortion[client_id]),
                    "psd_violation_ratio_reference": (
                        float(component["psd_violation_ratio"]) if component else None
                    ),
                    "actual_aggregation_weight": float(weights[client_id]),
                    "weight_uses_noise_quality": row["strategy"] in {
                        "noise_aware", "class_and_noise_aware"
                    },
                })
    pd.DataFrame(diagnostic_rows).to_csv(
        output / "client_noise_weight_diagnostics.csv", index=False
    )
    (output / "execution_status.json").write_text(json.dumps({
        "status": "success", "smoke": smoke,
        "completed_runs": len(rows), "kernel_cache": cache_stats,
        "completed_at_epoch": time.time(),
    }, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/extended_validation/homogeneous_vs_heterogeneous_noise")
    parser.add_argument("--smoke", action="store_true", help="seed 42, reduced rank/subsample/round and 180-row smoke support")
    parser.add_argument("--full", action="store_true", help="full preserved val/test supports and seeds 42,123,2026")
    parser.add_argument("--tag", default="", help="optional unique output subdirectory suffix")
    args = parser.parse_args()
    if args.smoke == args.full:
        parser.error("select exactly one of --smoke or --full")
    output_root = (ROOT / args.output).resolve()
    output_name = "smoke_seed42" if args.smoke else "three_seed_full_support"
    if args.tag:
        output_name += "_" + args.tag
    output = output_root / output_name
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite results: {output}")
    output.mkdir(parents=True, exist_ok=True)
    arrays, source, schema_info = _load_archived_raw_splits()
    initial = {
        "status": "running", "mode": "smoke" if args.smoke else "full",
        "started_at_epoch": time.time(), "seeds": [42] if args.smoke else list(SEEDS),
        "source_artifact": str(source.relative_to(ROOT)),
        "source_csv_available": False,
        "source_artifact_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "feature_schema_source": schema_info["schema_source"],
    }
    (output / "execution_status.json").write_text(json.dumps(initial, indent=2), encoding="utf-8")
    original_compute = federation_module.compute_kernel_matrix

    def verified_fast_compute(X1, X2=None, kernel_fn=None, n_qubits=4,
                              noise_cfg=None, show_progress=True, desc="Kernel"):
        if (kernel_fn is None and noise_cfg is not None
                and noise_cfg.p_depolarizing > 0
                and noise_cfg.p_phase_damping == 0
                and noise_cfg.p_amplitude_damping == 0
                and noise_cfg.p_readout_error == 0
                and noise_cfg.n_shots == 0 and n_qubits == 4):
            return compute_depolarizing_kernel_matrix(
                X1, X2, noise_cfg, chunk_size=128
            )
        return original_compute(X1, X2, kernel_fn, n_qubits, noise_cfg,
                                show_progress, desc)

    cached_compute, cache_stats = _cached_kernel_wrapper(verified_fast_compute)
    federation_module.compute_kernel_matrix = cached_compute
    all_rows = []
    try:
        for seed in ([42] if args.smoke else SEEDS):
            all_rows.extend(_run_seed(seed, output, args.smoke, arrays,
                                      schema_info["feature_names"], source,
                                      cache_stats))
        _write_summaries(output, all_rows, cache_stats, args.smoke)
    except Exception as exc:
        (output / "execution_status.json").write_text(json.dumps({
            **initial, "status": "failed", "error": repr(exc),
            "completed_runs": len(all_rows), "kernel_cache": cache_stats,
        }, indent=2), encoding="utf-8")
        raise
    finally:
        federation_module.compute_kernel_matrix = original_compute
    print(pd.DataFrame(all_rows)[[
        "seed", "scenario", "strategy", "accuracy", "balanced_accuracy",
        "macro_f1", "runtime_sec", "total_comm_bytes",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
