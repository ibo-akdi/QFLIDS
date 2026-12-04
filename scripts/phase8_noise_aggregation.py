from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_experiments import save_environment_info, set_global_seed
from src.config import load_config
from src.data_pipeline import build_quantum_dataset, iid_partition
from src.federation import NISQNoiseConfig, run_federated_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare aggregation under heterogeneous client noise")
    parser.add_argument("--config", default="configs/continuation_diagnostic.yaml")
    parser.add_argument("--results-dir", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg.federated.n_clients = 5
    output = Path(args.results_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    set_global_seed(cfg.data.random_seed)
    save_environment_info(str(output))
    (output / "config_snapshot.yaml").write_text(
        Path(args.config).read_text(encoding="utf-8"), encoding="utf-8"
    )

    dataset = build_quantum_dataset(
        cfg.data,
        seed=cfg.data.random_seed,
        results_dir=str(output / "dataset"),
        preprocessor_save_path=str(output / "preprocessor.pkl"),
    )
    clients, _ = iid_partition(
        dataset["X_train_enc"], dataset["y_train"], n_clients=5,
        seed=cfg.data.random_seed, class_names=dataset["class_names"],
    )
    noise_profiles = [
        NISQNoiseConfig(p_depolarizing=0.005, seed=cfg.data.random_seed + 0),
        NISQNoiseConfig(p_depolarizing=0.01, p_phase_damping=0.005,
                        seed=cfg.data.random_seed + 1),
        NISQNoiseConfig(p_depolarizing=0.05, p_phase_damping=0.025,
                        seed=cfg.data.random_seed + 2),
        NISQNoiseConfig(p_readout_error=0.05, seed=cfg.data.random_seed + 3),
        NISQNoiseConfig(n_shots=256, seed=cfg.data.random_seed + 4),
    ]
    strategies = [
        ("FedSample", "fed_sample", 0.0, 0.0),
        ("FedClass", "fed_class", 0.5, 0.0),
        ("FedClassNoise", "fed_class_noise", 0.5, 0.5),
    ]
    rows = []
    for name, aggregation, class_exp, noise_exp in strategies:
        started = time.perf_counter()
        run_dir = output / aggregation
        result = run_federated_experiment(
            client_datasets=clients,
            X_train_enc=dataset["X_train_enc"], y_train=dataset["y_train"],
            X_val_enc=dataset["X_val_enc"], y_val=dataset["y_val"],
            X_test_enc=dataset["X_test_enc"], y_test=dataset["y_test"],
            class_names=dataset["class_names"],
            n_rounds=cfg.federated.n_rounds, C=cfg.svm.C,
            aggregation=aggregation, class_weight_exp=class_exp,
            noise_weight_exp=noise_exp, privacy_mode="locality",
            noise_configs=noise_profiles,
            kernel_subsample=cfg.federated.kernel_subsample,
            max_sv=cfg.federated.n_nystrom_landmarks,
            landmark_source=cfg.federated.landmark_source,
            seed=cfg.data.random_seed, results_dir=str(run_dir),
        )
        final_round = result["round_metrics"][-1]
        qualities = final_round.get("client_kernel_quality", [])
        weights = final_round.get("aggregation_weights", [])
        rows.append({
            "strategy": name,
            "aggregation": aggregation,
            "seed": cfg.data.random_seed,
            "n_clients": len(clients),
            "n_rounds": cfg.federated.n_rounds,
            "global_macro_f1": result.get("final_global_macro_f1", np.nan),
            "worst_client_f1": result.get("final_worst_client_f1", np.nan),
            "fairness_gap": result.get("final_fairness_gap", np.nan),
            "mean_backend_quality": float(np.mean(qualities)) if qualities else np.nan,
            "total_comm_bytes": result.get("total_comm_bytes", 0),
            "runtime_sec": time.perf_counter() - started,
            "client_kernel_quality": json.dumps(qualities),
            "aggregation_weights": json.dumps(weights),
            "noise_profiles": json.dumps([n.to_dict() for n in noise_profiles]),
        })
    table = pd.DataFrame(rows)
    table.to_csv(output / "table_noise_aggregation_results.csv", index=False)
    print(table[["strategy", "global_macro_f1", "fairness_gap", "mean_backend_quality"]].to_string(index=False))


if __name__ == "__main__":
    main()
