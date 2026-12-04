"""Seed-42 E8 software-simulation pilot; output is created once in a new folder."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.data_pipeline import GlobalPreprocessor, dirichlet_partition, load_ciciot2023_split
from src.federation import run_federated_experiment
from src.scalability import (
    communication_total, nested_stratified_indices, validate_nested_subsets,
    validate_partition_indices,
)

SEED = 42
CONFIG = ROOT / "configs" / "academic_rare_class.yaml"
SPLITS = ROOT / "results" / "academic_e1_rare_class_seed42_20261019" / "data" / "sampled_splits.npz"
OUT = ROOT / "results" / "e8_scalability_pilot_seed42_20261021"
TRAIN_SCALES = (600, 1200, 2400)
CLIENT_SCALES = (3, 5, 8)
ALPHA = 1.0
RANK = 16
SUBSAMPLE = 64


def sha(value: np.ndarray) -> str:
    arr = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode())
    h.update(arr.dtype.str.encode())
    h.update(arr.tobytes())
    return h.hexdigest()


def row_hashes(X: np.ndarray, y: np.ndarray) -> list[str]:
    return [sha(np.concatenate((np.asarray(row, dtype=np.float64), [float(label)])))
            for row, label in zip(X, y)]


class PeakRSS:
    """Sample process RSS while a run executes; peak is approximate at poll interval."""
    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.available = False
        self.peak_bytes = None
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        try:
            import psutil
            self._proc = psutil.Process(os.getpid())
            self.available = True
            self.start_bytes = self._proc.memory_info().rss
            self.peak_bytes = self.start_bytes
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()
        except Exception:
            self.available = False
        return self

    def _sample(self):
        while not self._stop.wait(self.interval):
            try:
                self.peak_bytes = max(self.peak_bytes, self._proc.memory_info().rss)
            except Exception:
                break

    def __exit__(self, *_):
        if self._thread:
            self._stop.set()
            self._thread.join()
            try:
                self.peak_bytes = max(self.peak_bytes, self._proc.memory_info().rss)
            except Exception:
                pass


def class_distribution(y: np.ndarray, names: list[str]) -> dict[str, int]:
    return {name: int(np.sum(y == i)) for i, name in enumerate(names)}


def partition_data(X: np.ndarray, y: np.ndarray, n_clients: int, names: list[str]):
    clients, info = dirichlet_partition(
        X, y, n_clients=n_clients, alpha=ALPHA, seed=SEED, class_names=names
    )
    ids = [np.asarray(x, dtype=int) for x in info["indices_by_client"]]
    validate_partition_indices(ids, len(y))
    for cid, (client_x, client_y) in enumerate(clients):
        ix = ids[cid]
        if not np.array_equal(client_x, X[ix]) or not np.array_equal(client_y, y[ix]):
            raise AssertionError(f"Client {cid} rows differ from recorded partition indices")
    records = []
    for cid, (_, cy) in enumerate(clients):
        counts = class_distribution(cy, names)
        records.append({
            "client_id": cid,
            "n_samples": int(len(cy)),
            "class_counts": counts,
            "class_diversity": int(sum(v > 0 for v in counts.values())),
            "missing_classes": [name for name, count in counts.items() if count == 0],
            "below_kernel_subsample_64": bool(len(cy) < SUBSAMPLE),
            "rows_sha256": sha(np.asarray(sorted(ix.tolist()), dtype=np.int64)),
        })
    return clients, ids, info, records


def execute_condition(condition: str, Xtr: np.ndarray, ytr: np.ndarray,
                      Xv: np.ndarray, yv: np.ndarray, Xte: np.ndarray, yte: np.ndarray,
                      names: list[str], client_count: int, output: Path, cfg,
                      input_rows: dict[str, list[str]], preprocessing_fit_hash: str):
    clients, client_ids, partition_info, client_records = partition_data(Xtr, ytr, client_count, names)
    output.mkdir(parents=True, exist_ok=False)
    (output / "client_partition.json").write_text(json.dumps({
        "alpha": ALPHA, "seed": SEED, "n_clients": client_count,
        "indices_by_client": [a.tolist() for a in client_ids],
        "clients": client_records,
        "forced_rebalance": partition_info["forced_rebalance"],
        "partition_exactly_once": True,
    }, indent=2), encoding="utf-8")

    client_seconds = {cid: 0.0 for cid in range(client_count)}
    client_steps = {cid: 0 for cid in range(client_count)}
    client_local_kernel_sec = {cid: 0.0 for cid in range(client_count)}
    client_nystrom_kernel_sec = {cid: 0.0 for cid in range(client_count)}
    client_nystrom_transform_sec = {cid: 0.0 for cid in range(client_count)}
    round_rows = []
    with PeakRSS() as rss:
        t0 = time.perf_counter()
        result = run_federated_experiment(
            client_datasets=clients,
            X_train_enc=Xtr, y_train=ytr, X_val_enc=Xv, y_val=yv,
            X_test_enc=Xte, y_test=yte, class_names=names,
            n_rounds=5, C=float(cfg.svm.C), aggregation="fed_sample",
            class_weight_exp=0.0, noise_weight_exp=0.0,
            privacy_mode="none", kernel_subsample=SUBSAMPLE, max_sv=RANK,
            landmark_source="synthetic", seed=SEED, results_dir=str(output),
            checkpoint_every=1, federated_config=cfg.federated,
            select_best_validation_checkpoint=True,
        )
        wall_sec = time.perf_counter() - t0
    upload = int(result.get("total_upload_bytes", result["test_metrics"].get("upload_bytes", 0)))
    download = int(result.get("total_download_bytes", result["test_metrics"].get("download_bytes", 0)))
    total_comm = int(result["total_comm_bytes"])
    if total_comm != communication_total(upload, download):
        # Federation result is cumulative and test_metrics reflects the same ledger.
        upload = int(result["test_metrics"].get("upload_bytes", upload))
        download = int(result["test_metrics"].get("download_bytes", download))
        if total_comm != communication_total(upload, download):
            raise AssertionError("Communication accounting differs from upload + download")

    for round_metric in result["round_metrics"]:
        records = round_metric.get("client_training_records", [])
        for rec in records:
            cid = int(rec["client_id"])
            client_seconds[cid] += float(rec.get("local_training_time_sec", 0.0))
            client_steps[cid] += int(rec.get("optimizer_steps", 0))
            client_local_kernel_sec[cid] += float(rec.get("local_kernel_time_sec", 0.0))
            client_nystrom_kernel_sec[cid] += float(rec.get("nystrom_kernel_time_sec", 0.0))
            client_nystrom_transform_sec[cid] += float(rec.get("nystrom_transform_time_sec", 0.0))
        round_rows.append({
            "condition": condition,
            "round": int(round_metric["round"]),
            "validation_macro_f1": float(round_metric["global_val_macro_f1"]),
            "active_clients": json.dumps(round_metric.get("selected_client_ids", [])),
            "round_time_sec": float(round_metric.get("round_time_sec", 0.0)),
            "upload_bytes": int(round_metric.get("round_upload_bytes", 0)),
            "download_bytes": int(round_metric.get("round_download_bytes", 0)),
            "communication_bytes": int(round_metric.get("round_upload_bytes", 0) + round_metric.get("round_download_bytes", 0)),
            "optimizer_steps": int(round_metric.get("total_optimizer_steps", 0)),
            "client_update_norms": json.dumps(round_metric.get("client_update_norms", {})),
            "client_records": json.dumps(records),
        })
    per_client = []
    for row in client_records:
        cid = row["client_id"]
        per_client.append(row | {
            "measured_local_training_sec": client_seconds[cid],
            "measured_optimizer_steps": client_steps[cid],
            "local_kernel_sec": client_local_kernel_sec[cid],
            "nystrom_kernel_sec": client_nystrom_kernel_sec[cid],
            "nystrom_transform_sec": client_nystrom_transform_sec[cid],
        })
    pd.DataFrame(per_client).to_csv(output / "client_resources.csv", index=False)
    pd.DataFrame(round_rows).to_csv(output / "round_metrics.csv", index=False)

    metrics = result["test_metrics"]
    class_rows = []
    for name in names:
        slug = name.lower().replace(" ", "_")
        class_rows.append({
            "class": name,
            "precision": metrics.get(f"per_class_precision_{slug}"),
            "recall": metrics.get(f"per_class_recall_{slug}"),
            "f1": metrics.get(f"per_class_f1_{slug}"),
            "support": metrics.get(f"per_class_support_{slug}"),
        })
    pd.DataFrame(class_rows).to_csv(output / "class_metrics.csv", index=False)
    try:
        confusion = ast.literal_eval(metrics["confusion_matrix"])
    except (KeyError, ValueError, SyntaxError):
        confusion = metrics.get("confusion_matrix")
    test_result = {
        "condition": condition,
        "clients": client_count,
        "n_train": int(len(ytr)),
        "validation": {"best_macro_f1": float(result["best_validation_macro_f1"]),
                       "selected_round": int(result["best_validation_round"])},
        "test": {
            "accuracy": float(metrics["accuracy"]),
            "balanced_accuracy": float(metrics["balanced_accuracy"]),
            "macro_f1": float(metrics["macro_f1"]),
            "per_class": class_rows,
            "confusion_matrix": confusion,
        },
        "training": {
            "wall_sec": wall_sec,
            "measured_client_local_sec_sum": float(sum(client_seconds.values())),
            "client_local_sec": {str(k): v for k, v in client_seconds.items()},
            "client_local_kernel_sec": {str(k): v for k, v in client_local_kernel_sec.items()},
            "client_nystrom_kernel_sec": {str(k): v for k, v in client_nystrom_kernel_sec.items()},
            "client_nystrom_transform_sec": {str(k): v for k, v in client_nystrom_transform_sec.items()},
            "optimizer_steps_by_client": {str(k): v for k, v in client_steps.items()},
            "total_optimizer_steps": int(sum(client_steps.values())),
            "best_validation_round": int(result["best_validation_round"]),
        },
        "communication": {"upload_bytes": upload, "download_bytes": download,
                          "total_bytes": total_comm,
                          "metric_ledger": "serialized payload accounting from federated runner"},
        "memory": {
            "measurement": "sampled process RSS; approximate, 50 ms poll interval",
            "psutil_available": rss.available,
            "peak_rss_bytes": int(rss.peak_bytes) if rss.available else None,
            "peak_rss_delta_bytes": int(rss.peak_bytes - rss.start_bytes) if rss.available else None,
        },
        "landmark_source": "synthetic seeded rank-16 landmarks",
        "noise": {"differential_privacy": "off", "quantum_readout": "off"},
        "partition": {"alpha": ALPHA, "seed": SEED, "clients": client_records,
                      "forced_rebalance": partition_info["forced_rebalance"]},
        "preprocessing_fit_train_sha256": preprocessing_fit_hash,
        "split_row_hashes_sha256": {k: sha(np.asarray(v, dtype="U64")) for k, v in input_rows.items()},
        "heldout_hash_overlap_with_train": {
            split: len(set(input_rows["train"]) & set(input_rows[split])) for split in ("validation", "test")
        },
        "validation_used_for_checkpoint_only": True,
        "test_used_after_checkpoint_selection_only": True,
        "software_simulation_only": True,
    }
    (output / "condition_result.json").write_text(json.dumps(test_result, indent=2), encoding="utf-8")
    return test_result, round_rows, class_rows


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing E8 output: {OUT}")
    if not SPLITS.exists():
        raise FileNotFoundError(f"Fixed validation/test source not found: {SPLITS}")
    raw_cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert (raw_cfg["data"]["n_val_quantum"], raw_cfg["data"]["n_test_quantum"]) == (1000, 5000)
    cfg = load_config(str(CONFIG))
    cfg.data.train_csv = str(ROOT.parent / "CICIOT23" / "train" / "train.csv")
    cfg.data.val_csv = str(ROOT.parent / "CICIOT23" / "validation" / "validation.csv")
    cfg.data.test_csv = str(ROOT.parent / "CICIOT23" / "test" / "test.csv")
    cfg.data.n_train_quantum = 2400
    cfg.data.n_val_quantum = 1000
    cfg.data.n_test_quantum = 5000
    cfg.data.task = "multiclass"
    cfg.federated.n_rounds = 5
    cfg.federated.n_nystrom_landmarks = RANK
    cfg.federated.kernel_subsample = SUBSAMPLE
    cfg.federated.learning_rate = 0.20
    cfg.federated.local_epochs = 3
    cfg.federated.dirichlet_alpha = ALPHA
    cfg.federated.aggregation = "fed_sample"
    cfg.privacy.mode = "none"
    cfg.quantum.noise_enabled = False

    # Load 2,400 train candidates without replacement; independently freeze the
    # existing 1,000/5,000 validation/test rows from the prior academic split.
    Xcandidate, yc, raw_yc, names, train_report = load_ciciot2023_split(
        cfg.data.train_csv, n_total=2400, min_samples_per_raw_label=10,
        task="multiclass", seed=SEED, label="E8 train candidate 2400", return_report=True,
    )
    with np.load(SPLITS, allow_pickle=True) as archive:
        Xv = archive["Xv"].astype(np.float64)
        Xte = archive["Xte"].astype(np.float64)
        yv = archive["yv"].astype(int)
        yte = archive["yte"].astype(int)
        fixed_names = archive["names"].tolist()
    if names != fixed_names:
        raise ValueError(f"Label mapping differs from fixed validation/test rows: {names} vs {fixed_names}")
    if (len(Xv), len(Xte)) != (1000, 5000):
        raise ValueError("Validation/test rows must remain 1,000/5,000")
    subset_ix = nested_stratified_indices(yc, TRAIN_SCALES, seed=SEED)
    validate_nested_subsets(subset_ix)
    X_raw_by_size = {n: Xcandidate[ix] for n, ix in subset_ix.items()}
    y_by_size = {n: yc[ix] for n, ix in subset_ix.items()}

    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "source_config.yaml").write_text(CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    effective_config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    effective_config["data"].update({"n_train_quantum": 2400, "n_val_quantum": 1000, "n_test_quantum": 5000,
                                     "task": "multiclass", "train_csv": cfg.data.train_csv,
                                     "val_csv": cfg.data.val_csv, "test_csv": cfg.data.test_csv})
    effective_config["federated"].update({"n_clients": "3 / 5 / 8 in E8-A; 3 in E8-B", "n_rounds": 5,
                                           "dirichlet_alpha": 1.0, "aggregation": "fed_sample",
                                           "n_nystrom_landmarks": 16, "kernel_subsample": 64,
                                           "learning_rate": 0.20, "local_epochs": 3})
    (OUT / "effective_config.yaml").write_text(yaml.safe_dump(effective_config, sort_keys=False), encoding="utf-8")

    all_results, all_rounds, all_classes = [], [], []
    split_hashes = {"validation": row_hashes(Xv, yv), "test": row_hashes(Xte, yte)}
    nested_hashes = {str(n): row_hashes(X_raw_by_size[n], y_by_size[n]) for n in TRAIN_SCALES}
    train_indices_json = {str(n): subset_ix[n].tolist() for n in TRAIN_SCALES}
    (OUT / "nested_training_indices.json").write_text(json.dumps(train_indices_json), encoding="utf-8")

    # E8-A: fixed 600-row training set and common train-only preprocessing across K.
    n = 600
    pre = GlobalPreprocessor(n_components=cfg.data.n_pca_components,
                             angle_min=cfg.data.angle_range_min, angle_max=cfg.data.angle_range_max,
                             random_state=SEED)
    tprep = time.perf_counter()
    Ztr = pre.fit_transform(X_raw_by_size[n])
    Zv, Zte = pre.transform(Xv), pre.transform(Xte)
    prep_sec = time.perf_counter() - tprep
    prep_fit_hash = sha(X_raw_by_size[n])
    e8a_ids = row_hashes(X_raw_by_size[n], y_by_size[n])
    input_rows = {"train": e8a_ids, **split_hashes}
    for k in CLIENT_SCALES:
        res, rounds, classes = execute_condition(
            f"E8A_clients_{k}", Ztr, y_by_size[n], Zv, yv, Zte, yte, names, k,
            OUT / f"E8A_clients_{k}", cfg, input_rows, prep_fit_hash,
        )
        res["preprocessing"] = {"fit_train_only": True, "fit_sec": prep_sec,
                                 "train_rows_sha256": prep_fit_hash}
        (OUT / f"E8A_clients_{k}" / "condition_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        all_results.append(res)
        all_rounds.extend(rounds)
        all_classes.extend({"scale_type": "clients", "clients": k, "n_train": n, **c} for c in classes)
        print(f"E8-A clients={k}: macroF1={res['test']['macro_f1']:.4f}, runtime={res['training']['wall_sec']:.1f}s", flush=True)

    # E8-B: nested, no-replacement training subsets; independently fit each
    # scaler/PCA on that scale's training rows only. Held-out rows stay fixed.
    for n in TRAIN_SCALES:
        pre = GlobalPreprocessor(n_components=cfg.data.n_pca_components,
                                 angle_min=cfg.data.angle_range_min, angle_max=cfg.data.angle_range_max,
                                 random_state=SEED)
        tprep = time.perf_counter()
        Ztr = pre.fit_transform(X_raw_by_size[n])
        Zv, Zte = pre.transform(Xv), pre.transform(Xte)
        prep_sec = time.perf_counter() - tprep
        prep_fit_hash = sha(X_raw_by_size[n])
        input_rows = {"train": nested_hashes[str(n)], **split_hashes}
        res, rounds, classes = execute_condition(
            f"E8B_train_{n}", Ztr, y_by_size[n], Zv, yv, Zte, yte, names, 3,
            OUT / f"E8B_train_{n}", cfg, input_rows, prep_fit_hash,
        )
        res["preprocessing"] = {"fit_train_only": True, "fit_sec": prep_sec,
                                 "train_rows_sha256": prep_fit_hash}
        res["training_class_support"] = class_distribution(y_by_size[n], names)
        (OUT / f"E8B_train_{n}" / "condition_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        all_results.append(res)
        all_rounds.extend(rounds)
        all_classes.extend({"scale_type": "train_size", "clients": 3, "n_train": n, **c} for c in classes)
        print(f"E8-B train={n}: macroF1={res['test']['macro_f1']:.4f}, runtime={res['training']['wall_sec']:.1f}s", flush=True)

    pd.DataFrame([{k: v for k, v in r.items() if k not in ("test", "training", "communication", "memory", "partition", "split_row_hashes_sha256")} |
                   {"accuracy": r["test"]["accuracy"], "balanced_accuracy": r["test"]["balanced_accuracy"],
                    "macro_f1": r["test"]["macro_f1"], "runtime_sec": r["training"]["wall_sec"],
                    "total_optimizer_steps": r["training"]["total_optimizer_steps"],
                    "total_comm_bytes": r["communication"]["total_bytes"],
                    "peak_rss_bytes": r["memory"]["peak_rss_bytes"],
                    "peak_rss_delta_bytes": r["memory"]["peak_rss_delta_bytes"]}
                   for r in all_results]).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(all_rounds).to_csv(OUT / "round_metrics_all.csv", index=False)
    pd.DataFrame(all_classes).to_csv(OUT / "class_metrics_all.csv", index=False)
    manifest = {
        "experiment": "E8 scalability seed-42 software simulation pilot",
        "seed": SEED, "config": str(CONFIG.relative_to(ROOT)),
        "train_source_report": train_report,
        "validation_test_source": str(SPLITS.relative_to(ROOT)),
        "validation_test_sizes": {"validation": len(yv), "test": len(yte)},
        "nested_train_sizes": TRAIN_SCALES,
        "nested_train_class_support": {str(n): class_distribution(y_by_size[n], names) for n in TRAIN_SCALES},
        "train_raw_candidate_class_support": class_distribution(yc, names),
        "nested_indices_sha256": {str(n): sha(np.asarray(subset_ix[n], dtype=np.int64)) for n in TRAIN_SCALES},
        "row_hashes": {"train_by_scale": nested_hashes, "validation": split_hashes["validation"], "test": split_hashes["test"]},
        "validation_test_content_overlap_counts": {
            "train600_vs_validation": len(set(nested_hashes["600"]) & set(split_hashes["validation"])),
            "train600_vs_test": len(set(nested_hashes["600"]) & set(split_hashes["test"])),
            "train1200_vs_validation": len(set(nested_hashes["1200"]) & set(split_hashes["validation"])),
            "train1200_vs_test": len(set(nested_hashes["1200"]) & set(split_hashes["test"])),
            "train2400_vs_validation": len(set(nested_hashes["2400"]) & set(split_hashes["validation"])),
            "train2400_vs_test": len(set(nested_hashes["2400"]) & set(split_hashes["test"])),
            "validation_vs_test": len(set(split_hashes["validation"]) & set(split_hashes["test"])),
        },
        "nested_sets_unique_and_nested": True,
        "partition_policy": "Dirichlet alpha=1.0; empty-client rows moved without duplication and disclosed",
        "sampling_policy": "train candidates sampled without replacement; nested subsets without replacement",
        "validation_policy": "fixed validation rows; best round selected only by validation Macro-F1",
        "test_policy": "fixed test rows evaluated only after checkpoint selection; no tuning",
        "preprocessing_policy": "RobustScaler/PCA/angle scaler fit separately on each training subset only",
        "comparison_protocol": {"E8-A": "same 600 encoded train rows/validation/test and preprocessing across K=3/5/8",
                                "E8-B": "nested train rows at 600/1200/2400, K=3, same held-out rows"},
        "compute": {"client_count": "in-process sequential software simulation", "network_latency": "not measured",
                    "hardware": platform.platform(), "quantum_noise": "off", "DP": "off"},
        "caveats": ["E8-A changes Dirichlet partition realization with client count; it is a K scalability comparison, not a pure parallel speedup test.",
                    "E8-B retrains train-only preprocessing at every scale, as specified.",
                    "RSS peak is sampled and approximate; no edge-device or physical network measurements."],
        "completed_conditions": len(all_results),
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"E8 pilot complete: {OUT}", flush=True)


if __name__ == "__main__":
    main()
