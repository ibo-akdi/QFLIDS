from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_experiments import save_environment_info, set_global_seed
from src.config import load_config
from src.data_pipeline import build_quantum_dataset, iid_partition
from src.federation import run_federated_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Federated client-count scaling diagnostic")
    parser.add_argument("--config", default="configs/continuation_diagnostic.yaml")
    parser.add_argument("--results-dir", required=True)
    parser.add_argument(
        "--client-counts", default="3,5,10",
        help="Comma-separated positive client counts (default: 3,5,10)",
    )
    parser.add_argument(
        "--seeds", default="",
        help="Comma-separated seeds (defaults to the config seed list)",
    )
    args = parser.parse_args()

    try:
        client_counts = tuple(int(value.strip()) for value in args.client_counts.split(","))
        requested_seeds = tuple(int(value.strip()) for value in args.seeds.split(",")) if args.seeds else ()
    except ValueError as exc:
        parser.error(f"invalid integer list: {exc}")
    if not client_counts or any(count < 1 for count in client_counts):
        parser.error("--client-counts must contain positive integers")
    if len(set(client_counts)) != len(client_counts):
        parser.error("--client-counts must not contain duplicates")
    if len(set(requested_seeds)) != len(requested_seeds):
        parser.error("--seeds must not contain duplicates")

    cfg = load_config(args.config)
    seeds = requested_seeds or tuple(cfg.seeds or [cfg.data.random_seed])
    out = Path(args.results_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    save_environment_info(str(out))
    (out / "config_snapshot.yaml").write_text(
        Path(args.config).read_text(encoding="utf-8"), encoding="utf-8"
    )

    rows = []
    for seed in seeds:
        seed = int(seed)
        cfg.data.random_seed = seed
        set_global_seed(seed)
        seed_out = out / f"seed_{seed}"
        dataset = build_quantum_dataset(
            cfg.data, seed=seed, results_dir=str(seed_out / "dataset"),
            preprocessor_save_path=str(seed_out / "preprocessor.pkl"),
        )
        for n_clients in client_counts:
            clients, _ = iid_partition(
                dataset["X_train_enc"], dataset["y_train"], n_clients=n_clients,
                seed=seed, class_names=dataset["class_names"],
            )
            started = time.perf_counter()
            result = run_federated_experiment(
                client_datasets=clients,
                X_train_enc=dataset["X_train_enc"], y_train=dataset["y_train"],
                X_val_enc=dataset["X_val_enc"], y_val=dataset["y_val"],
                X_test_enc=dataset["X_test_enc"], y_test=dataset["y_test"],
                class_names=dataset["class_names"],
                n_rounds=cfg.federated.n_rounds, C=cfg.svm.C,
                aggregation="fed_class_noise",
                class_weight_exp=cfg.federated.class_weight_exponent,
                noise_weight_exp=cfg.federated.noise_weight_exponent,
                privacy_mode="locality", kernel_subsample=cfg.federated.kernel_subsample,
                max_sv=cfg.federated.n_nystrom_landmarks, seed=seed,
                landmark_source=cfg.federated.landmark_source,
                results_dir=str(seed_out / f"clients_{n_clients}"),
            )
            rows.append({
                "seed": seed,
                "n_clients": n_clients,
                "n_train": len(dataset["y_train"]),
                "n_rounds": cfg.federated.n_rounds,
                "aggregation": "fed_class_noise",
                "global_macro_f1": result.get("final_global_macro_f1"),
                "balanced_accuracy": result.get("final_global_test_balanced_accuracy"),
                "worst_client_f1": result.get("final_worst_client_f1"),
                "fairness_gap": result.get("final_fairness_gap"),
                "total_comm_bytes": result.get("total_comm_bytes"),
                "runtime_sec": time.perf_counter() - started,
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "table_client_scalability_results.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
