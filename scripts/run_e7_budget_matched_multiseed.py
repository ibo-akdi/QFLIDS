"""E7 multi-seed compute/participation heterogeneity and budget control."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.federation import FedQKSVMServer, run_federated_experiment

SOURCE_ROOT = ROOT / "results/e4_aggregation_multiseed_seed42_123_2026_20261020"
CONFIG = ROOT / "configs/academic_rare_class.yaml"
OUTPUT = ROOT / "results/e7_budget_matched_multiseed_42_123_2026_20261021"
SEEDS = [42, 123, 2026]
SCHEDULE_FULL = [[0, 1, 2] for _ in range(5)]
SCHEDULE_PARTIAL = [[0, 1, 2], [0, 1, 2], [0, 1], [0, 1, 2], [0, 1]]

SCENARIOS = [
    {"id": "H0_homogeneous_3", "epochs": [3, 3, 3], "schedule": SCHEDULE_FULL,
     "budget_role": "original homogeneous reference"},
    {"id": "H1_heterogeneous_1_2_3", "epochs": [1, 2, 3], "schedule": SCHEDULE_FULL,
     "budget_role": "original heterogeneous; also matched-budget heterogeneous arm"},
    {"id": "H2_participation_3", "epochs": [3, 3, 3], "schedule": SCHEDULE_PARTIAL,
     "budget_role": "original participation heterogeneity"},
    {"id": "H3_combined_1_2_3", "epochs": [1, 2, 3], "schedule": SCHEDULE_PARTIAL,
     "budget_role": "original combined heterogeneity"},
    {"id": "H0_budget_matched_2", "epochs": [2, 2, 2], "schedule": SCHEDULE_FULL,
     "budget_role": "matched homogeneous control for H1"},
]


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")
    cfg = load_config(str(CONFIG))
    if (cfg.data.n_train_quantum, cfg.data.n_val_quantum, cfg.data.n_test_quantum) != (600, 1000, 5000):
        raise ValueError("Configured sample counts must be 600/1000/5000")
    cfg.federated.n_clients = 3
    cfg.federated.n_rounds = 5
    cfg.federated.n_nystrom_landmarks = 16
    cfg.federated.kernel_subsample = 64
    cfg.federated.learning_rate = 0.20
    cfg.federated.local_epochs = 3
    cfg.federated.dirichlet_alpha = 1.0
    cfg.federated.aggregation = "fed_sample"
    cfg.privacy.mode = "none"
    cfg.quantum.noise_enabled = False

    OUTPUT.mkdir(parents=True)
    (OUTPUT / "config.yaml").write_text(CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    all_results, all_rounds, all_classes = [], [], []
    confusion_matrices = {}
    seed_manifests = {}

    for seed in SEEDS:
        seed_source = SOURCE_ROOT / f"seed_{seed}"
        seed_output = OUTPUT / f"seed_{seed}"
        seed_output.mkdir()
        with np.load(seed_source / "fixed_splits_and_map.npz", allow_pickle=False) as z:
            data = {key: z[key].copy() for key in z.files}
        partition_json = json.loads((seed_source / "client_partitions.json").read_text(encoding="utf-8"))
        partition = partition_json["1.0"]["train_indices_by_client"]
        expected_sizes = [600, 1000, 5000]
        if [len(data["ytr"]), len(data["yv"]), len(data["yte"])] != expected_sizes:
            raise ValueError(f"Seed {seed} cached data sizes are invalid")
        flattened = [int(i) for rows in partition for i in rows]
        if sorted(flattened) != list(range(600)):
            raise ValueError(f"Seed {seed} partition does not cover each train row exactly once")
        expected_landmarks = np.random.default_rng(seed).uniform(0, np.pi, (16, 4))
        if not np.array_equal(data["landmarks"], expected_landmarks):
            raise ValueError(f"Seed {seed} cached Nyström landmarks do not match seed protocol")
        probe = FedQKSVMServer(n_clients=3, max_sv=16, seed=seed).initialize(
            None, None, n_classes=len(data["names"]), landmark_source="synthetic"
        )
        if (not np.array_equal(probe.support_vectors, data["landmarks"])
                or not np.allclose(probe.nystrom_transform, data["transform"], atol=1e-12, rtol=0)):
            raise ValueError(f"Seed {seed} generated Nyström map differs from archived map")
        clients = [(data["Ztr"][rows], data["ytr"][rows]) for rows in partition]
        client_class_counts = [{
            str(name): int(np.sum(y_client == i))
            for i, name in enumerate(data["names"].tolist())
        } for _, y_client in clients]
        seed_manifest = {
            "seed": seed, "source": str(seed_source / "fixed_splits_and_map.npz"),
            "split_sizes": {"train": 600, "validation": 1000, "test": 5000},
            "split_hashes": {key: sha256_array(data[key]) for key in ["Ztr", "ytr", "Zv", "yv", "Zte", "yte"]},
            "landmarks_sha256": sha256_array(data["landmarks"]),
            "nystrom_transform_sha256": sha256_array(data["transform"]),
            "alpha": 1.0, "partition_indices": partition,
            "client_sizes": [int(len(y)) for _, y in clients],
            "client_class_counts": client_class_counts,
        }
        seed_manifests[str(seed)] = seed_manifest
        (seed_output / "seed_manifest.json").write_text(json.dumps(seed_manifest, indent=2), encoding="utf-8")
        (seed_output / "client_partition.json").write_text(json.dumps(partition, indent=2), encoding="utf-8")

        for scenario in SCENARIOS:
            scenario_output = seed_output / scenario["id"]
            start = time.time()
            result = run_federated_experiment(
                client_datasets=clients,
                X_train_enc=data["Ztr"], y_train=data["ytr"],
                X_val_enc=data["Zv"], y_val=data["yv"],
                X_test_enc=data["Zte"], y_test=data["yte"],
                class_names=data["names"].tolist(), n_rounds=5, C=cfg.svm.C,
                aggregation="fed_sample", class_weight_exp=0.0, noise_weight_exp=0.0,
                privacy_mode="none", kernel_subsample=64, max_sv=16,
                landmark_source="synthetic", seed=seed, results_dir=str(scenario_output),
                federated_config=cfg.federated,
                local_epochs_by_client=scenario["epochs"],
                participation_schedule=scenario["schedule"],
                select_best_validation_checkpoint=True,
            )
            elapsed = time.time() - start
            test = result["test_metrics"]
            cm = ast.literal_eval(test["confusion_matrix"])
            confusion_matrices[f"{seed}/{scenario['id']}"] = cm
            epochs_by_round = [sum(scenario["epochs"][cid] for cid in ids)
                               for ids in scenario["schedule"]]
            row = {
                "seed": seed, "scenario": scenario["id"],
                "accuracy": test["accuracy"], "balanced_accuracy": test["balanced_accuracy"],
                "macro_f1": test["macro_f1"],
                "selected_validation_round": result["best_validation_round"],
                "best_validation_macro_f1": result["best_validation_macro_f1"],
                "total_comm_bytes": result["total_comm_bytes"],
                "runtime_sec": elapsed,
                "total_local_epochs": sum(sum(round_epochs) for round_epochs in [epochs_by_round]),
                "total_optimizer_steps": sum(
                    int(record["optimizer_steps"])
                    for round_metric in result["round_metrics"]
                    for record in round_metric["client_training_records"]
                ),
                "client_epochs": json.dumps(scenario["epochs"]),
                "participation_schedule": json.dumps(scenario["schedule"]),
                "matched_budget_role": scenario["budget_role"],
                "predicted_class_count": int(np.count_nonzero(np.asarray(cm).sum(axis=0))),
            }
            expected_steps = sum(
                sum(scenario["epochs"][client_id] for client_id in active)
                for active in scenario["schedule"]
            )
            if row["total_optimizer_steps"] != expected_steps:
                raise RuntimeError(
                    f"Measured optimizer steps {row['total_optimizer_steps']} do not match "
                    f"scheduled budget {expected_steps} for {seed}/{scenario['id']}"
                )
            all_results.append(row)
            for name in data["names"].tolist():
                slug = name.lower().replace(" ", "_")
                all_classes.append({
                    "seed": seed, "scenario": scenario["id"], "class": name,
                    "precision": test.get(f"per_class_precision_{slug}"),
                    "recall": test.get(f"per_class_recall_{slug}"),
                    "f1": test.get(f"per_class_f1_{slug}"),
                    "support": test.get(f"per_class_support_{slug}"),
                })
            for metric in result["round_metrics"]:
                all_rounds.append({
                    "seed": seed, "scenario": scenario["id"], "round": metric["round"],
                    "validation_macro_f1": metric["global_val_macro_f1"],
                    "selected_clients": json.dumps(metric["selected_client_ids"]),
                    "local_epochs_by_client": json.dumps(scenario["epochs"]),
                    "client_training_records": json.dumps(metric["client_training_records"]),
                    "total_local_epochs": metric["total_local_epochs"],
                    "total_optimizer_steps": metric["total_optimizer_steps"],
                    "aggregation_weights": json.dumps(metric["aggregation_weights"]),
                    "client_update_norms": json.dumps(metric["client_update_norms"]),
                    "round_upload_bytes": metric["round_upload_bytes"],
                    "round_download_bytes": metric["round_download_bytes"],
                    "round_comm_bytes": metric["round_upload_bytes"] + metric["round_download_bytes"],
                    "round_time_sec": metric["round_time_sec"],
                })
            print(f"seed={seed} {scenario['id']}: F1={test['macro_f1']:.4f}, {elapsed:.1f}s", flush=True)

    raw = pd.DataFrame(all_results)
    raw.to_csv(OUTPUT / "per_seed_scenario_results.csv", index=False)
    pd.DataFrame(all_rounds).to_csv(OUTPUT / "round_metrics.csv", index=False)
    classes_df = pd.DataFrame(all_classes)
    classes_df.to_csv(OUTPUT / "class_metrics.csv", index=False)
    classes_df.groupby(["scenario", "class"], as_index=False).agg(
        precision_mean=("precision", "mean"), precision_sd=("precision", "std"),
        recall_mean=("recall", "mean"), recall_sd=("recall", "std"),
        f1_mean=("f1", "mean"), f1_sd=("f1", "std"),
        support_mean=("support", "mean"), support_sd=("support", "std"),
    ).to_csv(OUTPUT / "class_metrics_mean_sd.csv", index=False)
    (OUTPUT / "confusion_matrices.json").write_text(json.dumps(confusion_matrices, indent=2), encoding="utf-8")
    (OUTPUT / "seed_manifests.json").write_text(json.dumps(seed_manifests, indent=2), encoding="utf-8")

    summaries = []
    for scenario, frame in raw.groupby("scenario", sort=False):
        row = {"scenario": scenario, "n_seeds": len(frame)}
        for metric in ["accuracy", "balanced_accuracy", "macro_f1", "runtime_sec", "total_comm_bytes", "total_optimizer_steps"]:
            row[f"{metric}_mean"] = float(frame[metric].mean())
            row[f"{metric}_sd"] = float(frame[metric].std(ddof=1))
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(OUTPUT / "mean_sd_by_scenario.csv", index=False)

    baseline = raw[raw.scenario == "H0_homogeneous_3"].set_index("seed")
    paired_rows = []
    compare_ids = ["H1_heterogeneous_1_2_3", "H2_participation_3", "H3_combined_1_2_3", "H0_budget_matched_2"]
    for scenario in compare_ids:
        current = raw[raw.scenario == scenario].set_index("seed")
        for seed in SEEDS:
            paired_rows.append({
                "comparison": f"{scenario} - H0_homogeneous_3", "seed": seed,
                "macro_f1_difference": float(current.loc[seed, "macro_f1"] - baseline.loc[seed, "macro_f1"]),
                "balanced_accuracy_difference": float(current.loc[seed, "balanced_accuracy"] - baseline.loc[seed, "balanced_accuracy"]),
            })
    # The matched-budget contrast is H1 ([1,2,3]) minus the [2,2,2] control.
    matched = raw[raw.scenario == "H0_budget_matched_2"].set_index("seed")
    heterogeneous = raw[raw.scenario == "H1_heterogeneous_1_2_3"].set_index("seed")
    for seed in SEEDS:
        paired_rows.append({
            "comparison": "H1_heterogeneous_1_2_3 - H0_budget_matched_2", "seed": seed,
            "macro_f1_difference": float(heterogeneous.loc[seed, "macro_f1"] - matched.loc[seed, "macro_f1"]),
            "balanced_accuracy_difference": float(heterogeneous.loc[seed, "balanced_accuracy"] - matched.loc[seed, "balanced_accuracy"]),
        })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(OUTPUT / "paired_differences.csv", index=False)
    paired.groupby("comparison").agg(
        macro_f1_difference_mean=("macro_f1_difference", "mean"),
        macro_f1_difference_sd=("macro_f1_difference", "std"),
        balanced_accuracy_difference_mean=("balanced_accuracy_difference", "mean"),
        balanced_accuracy_difference_sd=("balanced_accuracy_difference", "std"),
    ).reset_index().to_csv(OUTPUT / "paired_difference_summary.csv", index=False)
    (OUTPUT / "run_metadata.json").write_text(json.dumps({
        "seeds": SEEDS, "protocol": "academic_rare_class.yaml; 600/1000/5000; alpha=1; 3 clients; rank16; kernel_subsample64; lr0.20; 5 rounds; DP/readout noise off; sample-weighted FedAvg",
        "homogeneous_budget_control": [2, 2, 2],
        "heterogeneous_budget_control": [1, 2, 3],
        "one_optimizer_update_per_local_epoch": True,
        "equality": {"per_full_round_steps_homogeneous": 6, "per_full_round_steps_heterogeneous": 6,
                     "total_steps_over_5_full_rounds": 30},
        "partial_schedule": SCHEDULE_PARTIAL,
        "validation_selection_only": True, "test_selection_used": False,
        "software_simulation_only": True,
        "python": platform.python_version(), "platform": platform.platform(),
        "finished_unix": time.time(),
    }, indent=2), encoding="utf-8")
    print(f"Saved multi-seed E7 results to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
