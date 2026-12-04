"""Run a reproducible 3/5/10-client federated scalability add-on.

This sweep uses the same configured per-seed CICIoT2023 splits and optimizer as
the current full suite. It writes one row only after each federated run has
completed, so interrupted runs retain auditable completed experiments.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data_pipeline import build_quantum_dataset, iid_partition  # noqa: E402
from src.federation import run_federated_experiment  # noqa: E402
from src.provenance import fingerprint_files, implementation_fingerprint  # noqa: E402


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _summary(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "global_macro_f1", "test_balanced_accuracy", "worst_client_f1",
        "fairness_gap", "total_comm_bytes", "runtime_sec",
    ]
    rows = []
    for n_clients, group in frame.groupby("n_clients", sort=True):
        row = {"n_clients": int(n_clients), "n_seeds": int(group["seed"].nunique())}
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy()
            if not len(values):
                continue
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            critical = float(student_t.ppf(0.975, len(values) - 1)) if len(values) > 1 else 0.0
            half_width = critical * std / np.sqrt(len(values)) if len(values) > 1 else 0.0
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
            row[f"{metric}_ci95_low"] = mean - half_width
            row[f"{metric}_ci95_high"] = mean + half_width
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "continuation_multiseed_600.yaml")
    )
    parser.add_argument(
        "--results-dir",
        default=str(ROOT / "results" / "continuation_protocol_20261020_final_multiseed_600"
                     / "client_scalability_multiseed"),
    )
    parser.add_argument("--client-counts", default="3,5,10")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    out_root = Path(args.results_dir).resolve()
    client_counts = [int(value) for value in args.client_counts.split(",") if value.strip()]
    if not client_counts or any(value < 1 for value in client_counts):
        raise ValueError("--client-counts must contain positive integers")
    cfg = load_config(str(config_path))
    seeds = list(dict.fromkeys(int(value) for value in (cfg.seeds or [cfg.data.random_seed])))
    data_paths = [cfg.data.train_csv, cfg.data.val_csv, cfg.data.test_csv]
    started = time.time()
    manifest = {
        "experiment_id": "client_count_scalability",
        "timestamp_started": datetime.now().isoformat(timespec="seconds"),
        "status": "running",
        "config_path": str(config_path),
        "config": asdict(cfg),
        "seeds": seeds,
        "client_counts": client_counts,
        "split_policy": "same configured stratified train/validation/test sampling per seed; only IID client count changes",
        "implementation_sha256": implementation_fingerprint(ROOT),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dataset_fingerprint_sha256": fingerprint_files(data_paths),
        "completed_runs": [],
        "failed_runs": [],
    }
    _write_json(out_root / "manifest_client_scalability.json", manifest)

    raw_path = out_root / "raw_results.csv"
    completed_rows = []
    try:
        for seed in seeds:
            seed_cfg = copy.deepcopy(cfg)
            seed_cfg.data.random_seed = seed
            seed_cfg.seeds = [seed]
            seed_root = out_root / f"seed_{seed}"
            data_dir = seed_root / "dataset"
            dataset = build_quantum_dataset(
                seed_cfg.data,
                seed=seed,
                results_dir=str(data_dir),
                preprocessor_save_path=str(data_dir / "preprocessor.pkl"),
            )
            for n_clients in client_counts:
                run_dir = seed_root / f"clients_{n_clients:02d}"
                if run_dir.exists() and (run_dir / "test_metrics.json").exists():
                    raise FileExistsError(
                        f"Refusing to overwrite a previous run directory: {run_dir}"
                    )
                clients, partition_info = iid_partition(
                    dataset["X_train_enc"], dataset["y_train"],
                    n_clients=n_clients, seed=seed,
                    class_names=dataset["class_names"],
                )
                run_started = time.time()
                result = run_federated_experiment(
                    client_datasets=clients,
                    X_train_enc=dataset["X_train_enc"],
                    y_train=dataset["y_train"],
                    X_val_enc=dataset["X_val_enc"],
                    y_val=dataset["y_val"],
                    X_test_enc=dataset["X_test_enc"],
                    y_test=dataset["y_test"],
                    class_names=dataset["class_names"],
                    n_rounds=seed_cfg.federated.n_rounds,
                    C=seed_cfg.svm.C,
                    n_qubits=seed_cfg.quantum.n_qubits,
                    aggregation=seed_cfg.federated.aggregation,
                    class_weight_exp=seed_cfg.federated.class_weight_exponent,
                    noise_weight_exp=seed_cfg.federated.noise_weight_exponent,
                    privacy_mode=seed_cfg.privacy.mode,
                    dp_epsilon=seed_cfg.privacy.dp_epsilon,
                    dp_delta=seed_cfg.privacy.dp_delta,
                    dp_clip_norm=seed_cfg.privacy.dp_clip_norm,
                    kernel_subsample=seed_cfg.federated.kernel_subsample,
                    max_sv=seed_cfg.federated.n_nystrom_landmarks,
                    landmark_source=seed_cfg.federated.landmark_source,
                    seed=seed,
                    results_dir=str(run_dir),
                    checkpoint_every=seed_cfg.federated.checkpoint_every,
                    federated_config=seed_cfg.federated,
                    angle_min=seed_cfg.data.angle_range_min,
                    angle_max=seed_cfg.data.angle_range_max,
                )
                elapsed = time.time() - run_started
                row = {
                    "experiment": "current_protocol_client_count_scalability",
                    "seed": seed,
                    "n_clients": n_clients,
                    "n_rounds": seed_cfg.federated.n_rounds,
                    "n_train": len(dataset["y_train"]),
                    "n_validation": len(dataset["y_val"]),
                    "n_test": len(dataset["y_test"]),
                    "global_macro_f1": result.get("final_global_macro_f1"),
                    "test_balanced_accuracy": result.get("final_global_test_balanced_accuracy"),
                    "worst_client_f1": result.get("final_worst_client_f1"),
                    "fairness_gap": result.get("final_fairness_gap"),
                    "total_comm_bytes": result.get("total_comm_bytes"),
                    "runtime_sec": elapsed,
                    "partition_type": partition_info.get("partition_type"),
                    "status": "completed",
                    "result_dir": str(run_dir),
                }
                completed_rows.append(row)
                pd.DataFrame(completed_rows).to_csv(raw_path, index=False)
                _summary(pd.DataFrame(completed_rows)).to_csv(
                    out_root / "summary_results.csv", index=False
                )
                manifest["completed_runs"].append({
                    "seed": seed, "n_clients": n_clients,
                    "runtime_sec": elapsed, "result_dir": str(run_dir),
                })
                _write_json(out_root / "manifest_client_scalability.json", manifest)
                print(
                    f"Completed seed={seed}, clients={n_clients}: "
                    f"Macro-F1={row['global_macro_f1']}, "
                    f"communication={row['total_comm_bytes']} bytes, "
                    f"runtime={elapsed:.1f}s",
                    flush=True,
                )
        manifest["status"] = "success"
        manifest["runtime_sec"] = time.time() - started
        manifest["timestamp_finished"] = datetime.now().isoformat(timespec="seconds")
        manifest["summary_csv"] = str(out_root / "summary_results.csv")
        manifest["raw_results_csv"] = str(raw_path)
        _write_json(out_root / "manifest_client_scalability.json", manifest)
        return 0
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["runtime_sec"] = time.time() - started
        manifest["timestamp_failed"] = datetime.now().isoformat(timespec="seconds")
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        _write_json(out_root / "manifest_client_scalability.json", manifest)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
