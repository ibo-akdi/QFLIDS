"""Matched IID vs Dirichlet-alpha-1 federated partition ablation (seed 42)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.config import load_config
from src.data_pipeline import build_quantum_dataset, dirichlet_partition, iid_partition
from src.federation import run_federated_experiment


def _digest(X, y):
    h = hashlib.sha256()
    for value in (X, y):
        arr = np.ascontiguousarray(value)
        h.update(arr.dtype.str.encode()); h.update(str(arr.shape).encode()); h.update(arr.tobytes())
    return h.hexdigest()


def _paths():
    for root in (ROOT.parent / "CICIOT23", ROOT.parent.parent / "CICIOT23"):
        values = (root / "train/train.csv", root / "validation/validation.csv",
                  root / "test/test.csv")
        if all(p.is_file() for p in values):
            return values
    raise FileNotFoundError("CICIoT2023 split CSVs not found")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/academic_rare_class.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-dir", required=True)
    args = parser.parse_args()
    out = Path(args.results_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    cfg.data.train_csv, cfg.data.val_csv, cfg.data.test_csv = map(str, _paths())
    cfg.data.random_seed = args.seed
    data = build_quantum_dataset(cfg.data, seed=args.seed,
        results_dir=str(out / "dataset"), preprocessor_save_path=str(out / "preprocessor.pkl"))
    # Fixed balanced evaluation subsets keep this diagnostic bounded and identical.
    from src.data_pipeline import stratified_sample_indices
    val_idx = stratified_sample_indices(data["y_val"], 90, args.seed + 701, 10)
    test_idx = stratified_sample_indices(data["y_test"], 90, args.seed + 702, 10)
    Xv, yv = data["X_val_enc"][val_idx], data["y_val"][val_idx]
    Xt, yt = data["X_test_enc"][test_idx], data["y_test"][test_idx]
    rows, parts, hashes = [], {}, {}
    for name in ("iid", "dirichlet_alpha_1"):
        if name == "iid":
            clients, partition = iid_partition(data["X_train_enc"], data["y_train"],
                n_clients=3, seed=args.seed, class_names=data["class_names"])
        else:
            clients, partition = dirichlet_partition(data["X_train_enc"], data["y_train"],
                n_clients=3, alpha=1.0, seed=args.seed, class_names=data["class_names"])
        parts[name] = partition
        hashes[name] = _digest(
            np.concatenate([client[0] for client in clients]),
            np.concatenate([client[1] for client in clients]),
        )
        started = time.perf_counter()
        result = run_federated_experiment(
            client_datasets=clients, X_train_enc=data["X_train_enc"], y_train=data["y_train"],
            X_val_enc=Xv, y_val=yv, X_test_enc=Xt, y_test=yt,
            class_names=data["class_names"], n_rounds=5, C=cfg.svm.C,
            aggregation="fed_sample", privacy_mode="locality", kernel_subsample=16,
            max_sv=16, landmark_source="synthetic", seed=args.seed,
            optimizer="sgd", local_epochs=3, learning_rate=0.20,
            regularization=0.20, multiclass_strategy="crammer_singer",
            angle_min=cfg.data.angle_range_min, angle_max=cfg.data.angle_range_max,
            select_best_validation_checkpoint=True, federated_config=cfg.federated,
            results_dir=str(out / name),
        )
        manifest = json.loads((out / name / "experiment_manifest.json").read_text(encoding="utf-8"))
        rows.append({"seed": args.seed, "condition": name,
            "accuracy": result["test_metrics"]["accuracy"],
            "balanced_accuracy": result["test_metrics"]["balanced_accuracy"],
            "macro_f1": result["final_global_macro_f1"],
            "best_validation_round": result["best_validation_round"],
            "best_validation_macro_f1": result["best_validation_macro_f1"],
            "runtime_sec": time.perf_counter() - started,
            "total_comm_bytes": result["total_comm_bytes"],
            "landmark_sha256": manifest["landmark_sha256"],
            "nystrom_transform_sha256": manifest.get("nystrom_transform_sha256"),
            "dataset_fingerprint_sha256": manifest["dataset_fingerprint_sha256"],
            "status": manifest["completion_status"]})
    raw = pd.DataFrame(rows)
    raw.to_csv(out / "raw_results.csv", index=False)
    raw.set_index("condition").to_csv(out / "summary.csv")
    base = raw.set_index("condition").loc["iid"]
    rows_diff = []
    n = raw.set_index("condition").loc["dirichlet_alpha_1"]
    for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
        rows_diff.append({"seed": args.seed, "metric": metric,
                          "dirichlet_minus_iid": float(n[metric] - base[metric])})
    pd.DataFrame(rows_diff).to_csv(out / "paired_differences.csv", index=False)
    (out / "partition_manifest.json").write_text(json.dumps({
        "seed": args.seed, "train_digest": _digest(data["X_train_enc"], data["y_train"]),
        "validation_digest": _digest(Xv, yv), "test_digest": _digest(Xt, yt),
        "client_partition_digests": hashes, "client_partitions": parts,
        "validation_test_sizes": [len(yv), len(yt)],
        "limitations": "single seed and 90-row balanced val/test diagnostics; not a full academic performance estimate",
        "completion_status": "success",
    }, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
