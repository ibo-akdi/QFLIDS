"""Seed-42 E7 compute/participation heterogeneity pilot (separate from legacy E7)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import ast
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.federation import run_federated_experiment


SOURCE = ROOT / "results/e4_aggregation_multiseed_seed42_123_2026_20261020/seed_42"
OUTPUT = ROOT / "results/e7_compute_participation_seed42_20261021"
CONFIG = ROOT / "configs/academic_rare_class.yaml"


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing E7 output: {OUTPUT}")
    cfg = load_config(str(CONFIG))
    if (cfg.data.n_train_quantum, cfg.data.n_val_quantum, cfg.data.n_test_quantum) != (600, 1000, 5000):
        raise ValueError("Academic rare-class split sizes do not match E7 protocol")
    cfg.data.random_seed = 42
    cfg.federated.n_clients = 3
    cfg.federated.n_rounds = 5
    cfg.federated.n_nystrom_landmarks = 16
    cfg.federated.kernel_subsample = 64
    cfg.federated.learning_rate = 0.20
    cfg.federated.local_epochs = 3
    cfg.federated.dirichlet_alpha = 1.0
    cfg.federated.aggregation = "fed_sample"
    cfg.privacy.mode = "none"
    cfg.federated.learning_rate = 0.20
    cfg.federated.local_epochs = 3

    with np.load(SOURCE / "fixed_splits_and_map.npz", allow_pickle=False) as z:
        data = {key: z[key].copy() for key in z.files}
    partitions_by_alpha = json.loads((SOURCE / "client_partitions.json").read_text(encoding="utf-8"))
    partitions = partitions_by_alpha["1.0"]["train_indices_by_client"]
    if len(data["Ztr"]) != 600 or len(data["Zv"]) != 1000 or len(data["Zte"]) != 5000:
        raise ValueError("Cached split shapes are not 600/1000/5000")
    flat = [int(row) for client_rows in partitions for row in client_rows]
    if sorted(flat) != list(range(600)):
        raise ValueError("Alpha=1 client partition must cover each train row exactly once")
    if not np.allclose(data["landmarks"], np.random.default_rng(42).uniform(0, np.pi, (16, 4))):
        raise ValueError("Cached landmarks differ from seed-42 synthetic landmark protocol")

    clients = [
        (data["Ztr"][indices], data["ytr"][indices])
        for indices in partitions
    ]
    schedule = [
        [0, 1, 2],
        [0, 1, 2],
        [0, 1],
        [0, 1, 2],
        [0, 1],
    ]
    scenarios = [
        {"id": "H0_homogeneous", "epochs": [3, 3, 3], "schedule": [[0, 1, 2]] * 5},
        {"id": "H1_compute_heterogeneous", "epochs": [1, 2, 3], "schedule": [[0, 1, 2]] * 5},
        {"id": "H2_participation_heterogeneous", "epochs": [3, 3, 3], "schedule": schedule},
        {"id": "H3_combined_heterogeneous", "epochs": [1, 2, 3], "schedule": schedule},
    ]

    OUTPUT.mkdir(parents=True)
    (OUTPUT / "source").mkdir()
    (OUTPUT / "config.yaml").write_text(CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    np.savez_compressed(OUTPUT / "source/fixed_splits_and_map.npz", **data)
    (OUTPUT / "source/client_partitions_alpha_1.json").write_text(
        json.dumps({"source": str(SOURCE / "client_partitions.json"), "alpha": 1.0,
                    "train_indices_by_client": partitions}, indent=2), encoding="utf-8"
    )
    client_stats = []
    for client_id, (Xc, yc) in enumerate(clients):
        counts = {str(name): int(np.sum(yc == i)) for i, name in enumerate(data["names"].tolist())}
        client_stats.append({"client_id": client_id, "n_samples": int(len(yc)),
                             "class_counts": counts,
                             "class_diversity": int(len(np.unique(yc))),
                             "train_row_indices": [int(i) for i in partitions[client_id]]})
    manifests = {
        "experiment": "E7 compute and participation heterogeneity seed-42 pilot",
        "seed": 42, "config": str(CONFIG), "split_source": str(SOURCE / "fixed_splits_and_map.npz"),
        "split_sizes": {"train": 600, "validation": 1000, "test": 5000},
        "split_hashes": {key: sha256_array(data[key]) for key in ["Ztr", "ytr", "Zv", "yv", "Zte", "yte"]},
        "landmarks_sha256": sha256_array(data["landmarks"]),
        "nystrom_transform_sha256": sha256_array(data["transform"]),
        "alpha": 1.0, "client_stats": client_stats,
        "aggregation": "pure sample-count FedAvg; weights renormalized over active clients each round",
        "noise": {"differential_privacy": "off", "quantum_readout_noise": "off"},
        "schedule_H0_H1": [[0, 1, 2]] * 5,
        "schedule_H2_H3": schedule,
        "software_simulation_only": True,
        "equal_total_optimizer_step_control": "not feasible under max local_epochs=3 while retaining unequal budgets [1,2,3]; aggregate client-epochs are 9 for H0 and 6 for H1 per full-participation round",
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifests, indent=2), encoding="utf-8")

    result_rows, round_rows, class_rows = [], [], []
    for scenario in scenarios:
        scenario_dir = OUTPUT / scenario["id"]
        start = time.time()
        result = run_federated_experiment(
            client_datasets=clients,
            X_train_enc=data["Ztr"], y_train=data["ytr"],
            X_val_enc=data["Zv"], y_val=data["yv"],
            X_test_enc=data["Zte"], y_test=data["yte"],
            class_names=data["names"].tolist(), n_rounds=5, C=cfg.svm.C,
            aggregation="fed_sample", class_weight_exp=0.0, noise_weight_exp=0.0,
            privacy_mode="none", kernel_subsample=64, max_sv=16,
            landmark_source="synthetic", seed=42, results_dir=str(scenario_dir),
            federated_config=cfg.federated,
            local_epochs_by_client=scenario["epochs"],
            participation_schedule=scenario["schedule"],
            select_best_validation_checkpoint=True,
        )
        runtime = time.time() - start
        test = result["test_metrics"]
        confusion = ast.literal_eval(test["confusion_matrix"])
        predicted_classes = int(np.count_nonzero(np.asarray(confusion).sum(axis=0)))
        result_rows.append({
            "scenario": scenario["id"], "seed": 42,
            "accuracy": test["accuracy"], "balanced_accuracy": test["balanced_accuracy"],
            "macro_f1": test["macro_f1"], "selected_validation_round": result["best_validation_round"],
            "best_validation_macro_f1": result["best_validation_macro_f1"],
            "total_comm_bytes": result["total_comm_bytes"],
            "runtime_sec": runtime, "total_time_sec_internal": result["total_time_sec"],
            "local_epochs_by_client": json.dumps(scenario["epochs"]),
            "participation_schedule": json.dumps(scenario["schedule"]),
            "total_local_epochs": sum(row["total_local_epochs"] for row in result["round_metrics"]),
            "total_optimizer_steps": sum(row["total_optimizer_steps"] for row in result["round_metrics"]),
            "predicted_class_count": predicted_classes,
        })
        for class_name in data["names"].tolist():
            slug = class_name.lower().replace(" ", "_")
            class_rows.append({
                "scenario": scenario["id"], "class": class_name,
                "precision": test.get(f"per_class_precision_{slug}"),
                "recall": test.get(f"per_class_recall_{slug}"),
                "f1": test.get(f"per_class_f1_{slug}"),
                "support": test.get(f"per_class_support_{slug}"),
            })
        for row in result["round_metrics"]:
            round_rows.append({
                "scenario": scenario["id"], "round": row["round"],
                "validation_macro_f1": row["global_val_macro_f1"],
                "selected_client_ids": json.dumps(row["selected_client_ids"]),
                "aggregation_weights": json.dumps(row["aggregation_weights"]),
                "round_upload_bytes": row["round_upload_bytes"],
                "round_download_bytes": row["round_download_bytes"],
                "round_comm_bytes": row["round_upload_bytes"] + row["round_download_bytes"],
                "total_local_epochs": row["total_local_epochs"],
                "total_optimizer_steps": row["total_optimizer_steps"],
                "client_update_norms": json.dumps(row["client_update_norms"]),
                "client_training_records": json.dumps(row["client_training_records"]),
                "round_time_sec": row["round_time_sec"],
            })
        print(f"Completed {scenario['id']}: Macro-F1={test['macro_f1']:.4f}; {runtime:.1f}s")

    summary = pd.DataFrame(result_rows)
    baseline = float(summary.loc[summary.scenario == "H0_homogeneous", "macro_f1"].iloc[0])
    summary["macro_f1_delta_vs_H0"] = summary["macro_f1"] - baseline
    summary.to_csv(OUTPUT / "scenario_comparison.csv", index=False)
    pd.DataFrame(round_rows).to_csv(OUTPUT / "round_metrics.csv", index=False)
    pd.DataFrame(class_rows).to_csv(OUTPUT / "class_metrics.csv", index=False)
    (OUTPUT / "runtime_environment.json").write_text(json.dumps({
        "python": platform.python_version(), "platform": platform.platform(),
        "finished_unix": time.time(),
    }, indent=2), encoding="utf-8")
    print(f"Saved E7 pilot to {OUTPUT}")


if __name__ == "__main__":
    main()
