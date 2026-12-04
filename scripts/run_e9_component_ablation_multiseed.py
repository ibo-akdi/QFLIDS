"""E9: isolated kernel-quality aggregation ablation on frozen E7 splits."""
from __future__ import annotations

import ast
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.federation import FedQKSVMServer, run_federated_experiment

SOURCE = ROOT / "results/e4_aggregation_multiseed_seed42_123_2026_20261020"
CONFIG = ROOT / "configs/academic_rare_class.yaml"
OUTPUT = ROOT / "results/e9_ablation_quality_weight_multiseed_20261021"
SEEDS = [42, 123, 2026]
VARIANTS = [
    {"name": "sample_weighted_reference", "aggregation": "fed_sample",
     "class_exp": 0.0, "quality_exp": 0.0},
    # fed_class_noise with class exponent zero is exactly n_k * quality_k^beta.
    {"name": "sample_times_kernel_quality", "aggregation": "fed_class_noise",
     "class_exp": 0.0, "quality_exp": 0.5},
]


def sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing E9 output: {OUTPUT}")
    cfg = load_config(str(CONFIG))
    cfg.federated.n_clients = 3
    cfg.federated.n_rounds = 5
    cfg.federated.n_nystrom_landmarks = 16
    cfg.federated.kernel_subsample = 64
    cfg.federated.learning_rate = 0.20
    cfg.federated.local_epochs = 3
    cfg.federated.dirichlet_alpha = 1.0
    cfg.privacy.mode = "none"
    cfg.quantum.noise_enabled = False

    OUTPUT.mkdir(parents=True)
    (OUTPUT / "source_config.yaml").write_text(CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    all_rows, round_rows, class_rows = [], [], []
    manifest = {
        "experiment": "E9 isolated kernel-quality aggregation ablation",
        "seeds": SEEDS,
        "config": "configs/academic_rare_class.yaml",
        "protocol": {"train": 600, "validation": 1000, "test": 5000,
                     "alpha": 1.0, "clients": 3, "rank": 16,
                     "kernel_subsample": 64, "learning_rate": 0.20,
                     "local_epochs": 3, "rounds": 5,
                     "dp": False, "readout_noise": False,
                     "landmarks": "fixed synthetic landmarks per seed",
                     "checkpoint_selection": "validation Macro-F1 only"},
        "variants": VARIANTS,
        "unsupported_or_not_run": {
            "agent_ablation": "No agent module or agent calls exist in the training path.",
            "trainable_quantum_map": "Fixed kernel; no trainable circuit parameters.",
            "quantum_vs_rbf_federated": "No interchangeable classical kernel backend in federated client/server path; not fabricated.",
            "remove_nystrom": "Would change model/optimizer and cost regime; not a single-component ablation.",
            "dp_or_readout_noise": "Excluded from reference ablation by protocol.",
        },
        "seed_data": {},
    }

    for seed in SEEDS:
        src = SOURCE / f"seed_{seed}"
        with np.load(src / "fixed_splits_and_map.npz", allow_pickle=False) as z:
            data = {key: z[key].copy() for key in z.files}
        partitions_doc = json.loads((src / "client_partitions.json").read_text(encoding="utf-8"))
        partition = partitions_doc["1.0"]["train_indices_by_client"]
        flat = [int(i) for client in partition for i in client]
        if sorted(flat) != list(range(600)):
            raise ValueError(f"Invalid alpha=1 partition for seed {seed}")
        if [len(data[k]) for k in ("ytr", "yv", "yte")] != [600, 1000, 5000]:
            raise ValueError(f"Invalid split sizes for seed {seed}")
        server_probe = FedQKSVMServer(n_clients=3, max_sv=16, seed=seed).initialize(
            None, None, n_classes=len(data["names"]), landmark_source="synthetic")
        if not np.array_equal(server_probe.support_vectors, data["landmarks"]):
            raise ValueError(f"Landmark mismatch for seed {seed}")
        if not np.allclose(server_probe.nystrom_transform, data["transform"], atol=1e-12, rtol=0):
            raise ValueError(f"Nyström transform mismatch for seed {seed}")
        clients = [(data["Ztr"][ix], data["ytr"][ix]) for ix in partition]
        class_counts = [{str(name): int(np.sum(y == i)) for i, name in enumerate(data["names"])}
                        for _, y in clients]
        split_hashes = {k: sha(data[k]) for k in ("Ztr", "ytr", "Zv", "yv", "Zte", "yte")}
        manifest["seed_data"][str(seed)] = {
            "source": str(src / "fixed_splits_and_map.npz"),
            "split_hashes": split_hashes,
            "partition_indices": partition,
            "client_sizes": [len(y) for _, y in clients],
            "client_class_counts": class_counts,
            "landmarks_hash": sha(data["landmarks"]),
            "nystrom_transform_hash": sha(data["transform"]),
        }
        seed_dir = OUTPUT / f"seed_{seed}"
        seed_dir.mkdir()
        (seed_dir / "client_partition.json").write_text(json.dumps({
            "indices_by_client": partition,
            "clients": [{"client_id": i, "n_samples": len(y), "class_counts": class_counts[i]}
                        for i, (_, y) in enumerate(clients)],
        }, indent=2), encoding="utf-8")

        for variant in VARIANTS:
            out = seed_dir / variant["name"]
            t0 = time.perf_counter()
            result = run_federated_experiment(
                client_datasets=clients,
                X_train_enc=data["Ztr"], y_train=data["ytr"],
                X_val_enc=data["Zv"], y_val=data["yv"],
                X_test_enc=data["Zte"], y_test=data["yte"],
                class_names=data["names"].tolist(), n_rounds=5, C=cfg.svm.C,
                aggregation=variant["aggregation"], class_weight_exp=variant["class_exp"],
                noise_weight_exp=variant["quality_exp"], privacy_mode="none",
                kernel_subsample=64, max_sv=16, landmark_source="synthetic", seed=seed,
                results_dir=str(out), federated_config=cfg.federated,
                select_best_validation_checkpoint=True,
            )
            elapsed = time.perf_counter() - t0
            test = result["test_metrics"]
            cm = ast.literal_eval(test["confusion_matrix"])
            with open(out / "test_metrics.json", "w", encoding="utf-8") as f:
                json.dump(test, f, indent=2, allow_nan=True)
            all_rows.append({
                "seed": seed, "variant": variant["name"],
                "accuracy": test["accuracy"], "balanced_accuracy": test["balanced_accuracy"],
                "macro_f1": test["macro_f1"],
                "selected_validation_round": result["best_validation_round"],
                "best_validation_macro_f1": result["best_validation_macro_f1"],
                "total_comm_bytes": result["total_comm_bytes"],
                "runtime_sec": elapsed,
                "train_time_sec": test.get("train_time_sec"),
                "kernel_time_sec": test.get("kernel_time_sec"),
                "n_kernel_evaluations": test.get("n_kernel_evaluations"),
                "total_optimizer_steps": sum(int(r.get("optimizer_steps", 0))
                    for round_metrics in result["round_metrics"]
                    for r in round_metrics.get("client_training_records", [])),
                "confusion_matrix": json.dumps(cm),
                "aggregation": variant["aggregation"],
                "class_weight_exp": variant["class_exp"],
                "kernel_quality_exp": variant["quality_exp"],
                "partition_sha256": hashlib.sha256(json.dumps(partition).encode()).hexdigest(),
                "split_sha256": json.dumps(split_hashes, sort_keys=True),
            })
            for cls_i, cls in enumerate(data["names"].tolist()):
                class_rows.append({"seed": seed, "variant": variant["name"],
                    "class": cls,
                    "precision": test.get(f"per_class_precision_{cls.lower()}"),
                    "recall": test.get(f"per_class_recall_{cls.lower()}"),
                    "f1": test.get(f"per_class_f1_{cls.lower()}"),
                    "support": test.get(f"per_class_support_{cls.lower()}"),})
            for r in result["round_metrics"]:
                round_rows.append({"seed": seed, "variant": variant["name"], **r})

    raw = pd.DataFrame(all_rows)
    raw.to_csv(OUTPUT / "per_seed_results.csv", index=False)
    pd.DataFrame(round_rows).to_csv(OUTPUT / "round_metrics.csv", index=False)
    pd.DataFrame(class_rows).to_csv(OUTPUT / "class_metrics.csv", index=False)
    metric_cols = ["accuracy", "balanced_accuracy", "macro_f1", "runtime_sec",
                   "total_comm_bytes", "total_optimizer_steps", "kernel_time_sec"]
    summary = raw.groupby("variant")[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(OUTPUT / "mean_sd.csv", index=False)
    piv = raw.pivot(index="seed", columns="variant")
    paired = []
    for metric in ("accuracy", "balanced_accuracy", "macro_f1", "runtime_sec",
                   "total_comm_bytes", "kernel_time_sec"):
        diffs = piv[metric]["sample_times_kernel_quality"] - piv[metric]["sample_weighted_reference"]
        for seed, value in diffs.items():
            paired.append({"metric": metric, "seed": seed, "quality_minus_sample": value})
        paired.append({"metric": metric, "seed": "mean", "quality_minus_sample": diffs.mean()})
        paired.append({"metric": metric, "seed": "sample_sd", "quality_minus_sample": diffs.std(ddof=1)})
    pd.DataFrame(paired).to_csv(OUTPUT / "paired_differences.csv", index=False)
    (OUTPUT / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "rows": len(raw),
                      "mean_sd": summary.reset_index().to_dict(orient="records")}, indent=2))


if __name__ == "__main__":
    main()
