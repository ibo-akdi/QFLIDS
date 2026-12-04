"""E8 multiseed v2, anchored to the exact E7 H0 600-row reference per seed."""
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
from src.scalability import row_content_hashes, validate_nested_subsets, validate_partition_indices

SEEDS = (42, 123, 2026)
CLIENTS = (3, 5, 8)
SIZES = (600, 1200, 2400)
OUT = ROOT / "results" / "e8_scalability_multiseed_reference_v2_20261021"
E7_ROOT = ROOT / "results" / "e7_budget_matched_multiseed_42_123_2026_20261021"
E4_ROOT = ROOT / "results" / "e4_aggregation_multiseed_seed42_123_2026_20261020"
CONFIG = ROOT / "configs" / "academic_rare_class.yaml"
RANK, SUBSAMPLE, ALPHA = 16, 64, 1.0


def sha(a: np.ndarray) -> str:
    x = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(x.shape).encode())
    h.update(x.dtype.str.encode())
    h.update(x.tobytes())
    return h.hexdigest()


def sha_bytes(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def full_hashes(X, y):
    return row_content_hashes(X, y)[1]


class PeakRSS:
    def __init__(self, interval=0.05):
        self.interval = interval
        self.available = False
        self.peak = None
        self.stop = threading.Event()

    def __enter__(self):
        try:
            import psutil
            self.proc = psutil.Process(os.getpid())
            self.available = True
            self.start = self.proc.memory_info().rss
            self.peak = self.start
            self.thread = threading.Thread(target=self._sample, daemon=True)
            self.thread.start()
        except Exception:
            pass
        return self

    def _sample(self):
        while not self.stop.wait(self.interval):
            try:
                self.peak = max(self.peak, self.proc.memory_info().rss)
            except Exception:
                return

    def __exit__(self, *_):
        if self.available:
            self.stop.set()
            self.thread.join()
            self.peak = max(self.peak, self.proc.memory_info().rss)


def counts(y, names):
    return {name: int(np.sum(np.asarray(y) == i)) for i, name in enumerate(names)}


def candidate_extension(Xbase, ybase, Xcand, ycand, Xval, yval, Xtest, ytest, seed):
    base_features, _ = row_content_hashes(Xbase)
    val_features, _ = row_content_hashes(Xval)
    test_features, _ = row_content_hashes(Xtest)
    excluded = set(base_features) | set(val_features) | set(test_features)
    candidate_features, candidate_full = row_content_hashes(Xcand, ycand)
    assert candidate_full is not None
    seen = set(excluded)
    eligible = []
    for i, fh in enumerate(candidate_features):
        if fh in seen:
            continue
        seen.add(fh)
        eligible.append(i)
    rng = np.random.default_rng(seed + 8801)
    rng.shuffle(eligible)
    if len(eligible) < 1800:
        raise RuntimeError(f"Only {len(eligible)} unique, heldout-disjoint extra train rows available")
    extra = np.asarray(eligible[:1800], dtype=int)
    Xall = np.concatenate([Xbase, Xcand[extra]], axis=0)
    yall = np.concatenate([ybase, ycand[extra]], axis=0)
    indexes = {n: np.arange(n, dtype=int) for n in SIZES}
    validate_nested_subsets(indexes)
    # No added training row has the same feature vector as any heldout row.
    all_features, _ = row_content_hashes(Xall)
    if set(all_features[600:]) & (set(val_features) | set(test_features)):
        raise AssertionError("Extension contains a feature collision with validation/test")
    return Xall, yall, extra, {
        "base_train_feature_hash_count": len(set(base_features)),
        "additional_candidate_rows_available": len(eligible),
        "additional_rows_used": len(extra),
        "added_train_feature_hash_unique": len(set(all_features[600:])) == 1800,
        "added_train_heldout_feature_overlap": 0,
    }


def do_condition(seed, condition, Xtr, ytr, Xv, yv, Xte, yte, names,
                 client_count, epoch_budgets, cfg, outdir, split_hashes, preprocess_time,
                 preproc_fit_hash, indices):
    raw_clients, part_info = dirichlet_partition(
        Xtr, ytr, n_clients=client_count, alpha=ALPHA, seed=seed, class_names=names,
    )
    part_ids = [np.asarray(v, dtype=int) for v in part_info["indices_by_client"]]
    validate_partition_indices(part_ids, len(ytr))
    clients = []
    client_meta = []
    for cid, ((cx, cy), ix) in enumerate(zip(raw_clients, part_ids)):
        if not np.array_equal(cx, Xtr[ix]) or not np.array_equal(cy, ytr[ix]):
            raise AssertionError("Partition indices do not point to the used client rows")
        class_counts = counts(cy, names)
        client_meta.append({
            "client_id": cid, "n_samples": int(len(cy)), "class_counts": class_counts,
            "class_diversity": int(sum(v > 0 for v in class_counts.values())),
            "missing_classes": [k for k, v in class_counts.items() if v == 0],
            "below_subsample_64": bool(len(cy) < SUBSAMPLE),
            "row_index_sha256": sha(np.asarray(sorted(ix.tolist()), dtype=np.int64)),
        })
        clients.append((cx, cy))

    outdir.mkdir(parents=True, exist_ok=False)
    partition = {"seed": seed, "alpha": ALPHA, "indices_by_client": [x.tolist() for x in part_ids],
                 "clients": client_meta, "forced_rebalance": part_info["forced_rebalance"]}
    (outdir / "client_partition.json").write_text(json.dumps(partition, indent=2), encoding="utf-8")
    client_sec = {i: 0.0 for i in range(client_count)}
    client_steps = {i: 0 for i in range(client_count)}
    client_kernel = {i: 0.0 for i in range(client_count)}
    client_nystrom = {i: 0.0 for i in range(client_count)}
    local_budgets = epoch_budgets or [3] * client_count

    with PeakRSS() as rss:
        start = time.perf_counter()
        result = run_federated_experiment(
            client_datasets=clients, X_train_enc=Xtr, y_train=ytr,
            X_val_enc=Xv, y_val=yv, X_test_enc=Xte, y_test=yte,
            class_names=names, n_rounds=5, C=float(cfg.svm.C), aggregation="fed_sample",
            class_weight_exp=0.0, noise_weight_exp=0.0, privacy_mode="none",
            kernel_subsample=SUBSAMPLE, max_sv=RANK, landmark_source="synthetic",
            seed=seed, results_dir=str(outdir), checkpoint_every=1,
            federated_config=cfg.federated, local_epochs_by_client=epoch_budgets,
            select_best_validation_checkpoint=True,
        )
        runtime = time.perf_counter() - start
    test = result["test_metrics"]
    upload, download = int(test["upload_bytes"]), int(test["download_bytes"])
    comm = int(result["total_comm_bytes"])
    if comm != upload + download:
        raise AssertionError("Communication total differs from reported upload + download")

    rounds = []
    for rm in result["round_metrics"]:
        records = rm.get("client_training_records", [])
        for rec in records:
            cid = int(rec["client_id"])
            client_sec[cid] += float(rec.get("local_training_time_sec", 0.0))
            client_steps[cid] += int(rec.get("optimizer_steps", 0))
            client_kernel[cid] += float(rec.get("local_kernel_time_sec", 0.0))
            client_nystrom[cid] += float(rec.get("nystrom_kernel_time_sec", 0.0)) + float(rec.get("nystrom_transform_time_sec", 0.0))
        rounds.append({
            "seed": seed, "condition": condition, "round": int(rm["round"]),
            "validation_macro_f1": float(rm["global_val_macro_f1"]),
            "selected_clients": json.dumps(rm.get("selected_client_ids", [])),
            "local_epochs_by_client": json.dumps(local_budgets),
            "optimizer_steps": int(rm.get("total_optimizer_steps", 0)),
            "round_time_sec": float(rm.get("round_time_sec", 0.0)),
            "upload_bytes": int(rm.get("round_upload_bytes", 0)),
            "download_bytes": int(rm.get("round_download_bytes", 0)),
            "client_update_norms": json.dumps(rm.get("client_update_norms", {})),
            "aggregation_weights": json.dumps(rm.get("aggregation_weights", [])),
            "client_training_records": json.dumps(records),
        })
    per_client_rows = []
    for m in client_meta:
        cid = m["client_id"]
        per_client_rows.append(m | {
            "measured_optimizer_steps": client_steps[cid],
            "measured_local_training_sec": client_sec[cid],
            "local_kernel_sec": client_kernel[cid],
            "nystrom_kernel_transform_sec": client_nystrom[cid],
        })
    pd.DataFrame(rounds).to_csv(outdir / "round_metrics.csv", index=False)
    pd.DataFrame(per_client_rows).to_csv(outdir / "client_resources.csv", index=False)
    classes = []
    for name in names:
        slug = name.lower().replace(" ", "_")
        classes.append({"class": name,
                        "precision": test.get(f"per_class_precision_{slug}"),
                        "recall": test.get(f"per_class_recall_{slug}"),
                        "f1": test.get(f"per_class_f1_{slug}"),
                        "support": test.get(f"per_class_support_{slug}")})
    pd.DataFrame(classes).to_csv(outdir / "class_metrics.csv", index=False)
    cm = ast.literal_eval(test["confusion_matrix"]) if isinstance(test.get("confusion_matrix"), str) else test.get("confusion_matrix")
    initial_hash = result["round_metrics"][0].get("hash_before")
    actual_steps = sum(client_steps.values())
    expected_steps = 5 * sum(local_budgets)
    if actual_steps != expected_steps:
        raise AssertionError(f"Optimizer steps mismatch: {actual_steps} vs {expected_steps}")
    record = {
        "seed": seed, "condition": condition, "clients": client_count,
        "n_train": len(ytr), "local_epochs_by_client": local_budgets,
        "accuracy": float(test["accuracy"]), "balanced_accuracy": float(test["balanced_accuracy"]),
        "macro_f1": float(test["macro_f1"]),
        "best_validation_macro_f1": float(result["best_validation_macro_f1"]),
        "selected_round": int(result["best_validation_round"]),
        "per_class": classes, "confusion_matrix": cm,
        "runtime_sec": runtime, "preprocessing_fit_sec": preprocess_time,
        "measured_client_training_sec_sum": float(sum(client_sec.values())),
        "client_local_training_sec": {str(k): v for k, v in client_sec.items()},
        "client_kernel_sec": {str(k): v for k, v in client_kernel.items()},
        "client_nystrom_sec": {str(k): v for k, v in client_nystrom.items()},
        "optimizer_steps_by_client": {str(k): v for k, v in client_steps.items()},
        "total_optimizer_steps": actual_steps,
        "upload_bytes": upload, "download_bytes": download, "total_comm_bytes": comm,
        "peak_rss_bytes_sampled": int(rss.peak) if rss.available else None,
        "peak_rss_delta_bytes_sampled": int(rss.peak - rss.start) if rss.available else None,
        "peak_rss_measurement": "process RSS sampled every 50 ms; approximate",
        "client_records": client_meta, "partition_indices": [x.tolist() for x in part_ids],
        "partition_exactly_once": True, "forced_empty_client_rebalance": part_info["forced_rebalance"],
        "train_encoded_sha256": sha(Xtr), "val_encoded_sha256": sha(Xv), "test_encoded_sha256": sha(Xte),
        "train_preprocessing_fit_raw_sha256": preproc_fit_hash,
        "split_content_hashes": split_hashes,
        "initial_state_hash_before_round1": initial_hash,
        "noise": {"DP": "off", "readout": "off"},
        "checkpoint_policy": "best validation Macro-F1; test evaluated only after selection",
        "software_simulation_only": True,
    }
    (outdir / "condition_result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record, rounds


def main():
    if OUT.exists() and any(OUT.glob("seed_*/**/condition_result.json")):
        raise FileExistsError(f"Refusing to overwrite: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    raw_config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg = load_config(str(CONFIG))
    cfg.data.train_csv = str(ROOT.parent / "CICIOT23" / "train" / "train.csv")
    cfg.federated.n_rounds = 5
    cfg.federated.n_nystrom_landmarks = RANK
    cfg.federated.kernel_subsample = SUBSAMPLE
    cfg.federated.learning_rate = 0.20
    cfg.federated.local_epochs = 3
    cfg.federated.dirichlet_alpha = ALPHA
    cfg.federated.aggregation = "fed_sample"
    cfg.privacy.mode = "none"
    cfg.quantum.noise_enabled = False
    (OUT / "source_config.yaml").write_text(CONFIG.read_text(encoding="utf-8"), encoding="utf-8")

    all_records, all_rounds = [], []
    identity = {}
    reference_rows = []
    for seed in SEEDS:
        print(f"Preparing seed {seed}", flush=True)
        archive_path = E4_ROOT / f"seed_{seed}" / "fixed_splits_and_map.npz"
        with np.load(archive_path, allow_pickle=False) as z:
            base = {k: z[k].copy() for k in z.files}
        names = base["names"].tolist()
        if (len(base["ytr"]), len(base["yv"]), len(base["yte"])) != (600, 1000, 5000):
            raise ValueError(f"E7 shared reference split sizes invalid for seed {seed}")
        report_seed = E7_ROOT / f"seed_{seed}" / "seed_manifest.json"
        prior_manifest = json.loads(report_seed.read_text(encoding="utf-8"))
        # Verify archived seed manifest against the source arrays before use.
        for key in ("Ztr", "ytr", "Zv", "yv", "Zte", "yte"):
            if sha_bytes(base[key]) != prior_manifest["split_hashes"][key]:
                raise AssertionError(f"E7 archive hash mismatch: seed {seed} {key}")
        Xcand, ycand, _, candidate_names, source_report = load_ciciot2023_split(
            cfg.data.train_csv, n_total=2400, min_samples_per_raw_label=10,
            task="multiclass", seed=seed, label=f"E8 extension candidate seed {seed}", return_report=True,
        )
        if candidate_names != names:
            raise AssertionError("Label map differs between shared reference and training source")
        Xall, yall, added_ids, extension_audit = candidate_extension(
            base["Xtr"], base["ytr"], Xcand, ycand,
            base["Xv"], base["yv"], base["Xte"], base["yte"], seed,
        )
        identity[str(seed)] = {
            "reference_archive": str(archive_path.relative_to(ROOT)),
            "reference_split_hashes": prior_manifest["split_hashes"],
            "reference_train_feature_label_hashes": full_hashes(base["Xtr"], base["ytr"]),
            "validation_feature_label_hashes": full_hashes(base["Xv"], base["yv"]),
            "test_feature_label_hashes": full_hashes(base["Xte"], base["yte"]),
            "reference_train_support": counts(base["ytr"], names),
            "train_support_by_size": {str(n): counts(yall[:n], names) for n in SIZES},
            "added_source_row_indices": added_ids.tolist(),
            "added_train_feature_label_hashes": full_hashes(Xall[600:], yall[600:]),
            "extension_audit": extension_audit,
            "candidate_source_report": source_report,
            "heldout_source_content_collision_counts_from_audit": None,
        }
        seed_results = []
        # Cached E7 encodings are the exact common reference arm. Larger training
        # scales refit the same preprocessing recipe using only their train rows.
        configs = [
            ("E8A_clients_3_reference", 600, 3, [3, 3, 3], True),
            ("E8A_clients_5", 600, 5, [3] * 5, True),
            ("E8A_clients_8", 600, 8, [3] * 8, True),
            ("E8A_clients_5_step_matched", 600, 5, [2, 2, 2, 1, 2], True),
            ("E8A_clients_8_step_matched", 600, 8, [2, 1, 1, 1, 1, 1, 1, 1], True),
            ("E8B_train_1200", 1200, 3, [3, 3, 3], False),
            ("E8B_train_2400", 2400, 3, [3, 3, 3], False),
        ]
        for condition, n, k, epochs, use_reference_encoding in configs:
            if use_reference_encoding:
                Ztr, Zv, Zte = base["Ztr"], base["Zv"], base["Zte"]
                prep_time = 0.0
                preproc_hash = sha(base["Xtr"])
            else:
                pre = GlobalPreprocessor(n_components=cfg.data.n_pca_components,
                                         angle_min=cfg.data.angle_range_min,
                                         angle_max=cfg.data.angle_range_max, random_state=seed)
                prep_start = time.perf_counter()
                Ztr = pre.fit_transform(Xall[:n])
                Zv, Zte = pre.transform(base["Xv"]), pre.transform(base["Xte"])
                prep_time = time.perf_counter() - prep_start
                preproc_hash = sha(Xall[:n])
            split_hashes = {
                "train_raw_feature_label": sha(np.column_stack([Xall[:n], yall[:n]])),
                "validation_raw_feature_label": sha(np.column_stack([base["Xv"], base["yv"]])),
                "test_raw_feature_label": sha(np.column_stack([base["Xte"], base["yte"]])),
                "train_size": n, "validation_size": 1000, "test_size": 5000,
                "training_class_counts": counts(yall[:n], names),
            }
            record, rounds = do_condition(
                seed, condition, Ztr, yall[:n], Zv, base["yv"], Zte, base["yte"], names,
                k, epochs, cfg, OUT / f"seed_{seed}" / condition, split_hashes,
                prep_time, preproc_hash, np.arange(n),
            )
            if condition == "E8A_clients_3_reference":
                saved_e7_partition = json.loads(
                    (E7_ROOT / f"seed_{seed}" / "client_partition.json").read_text(encoding="utf-8")
                )
                if record["partition_indices"] != saved_e7_partition:
                    raise AssertionError(f"Shared E8 reference partition differs from E7 seed {seed}")
            record["nystrom_landmarks_sha256"] = prior_manifest["landmarks_sha256"]
            record["nystrom_transform_sha256"] = prior_manifest["nystrom_transform_sha256"]
            record["raw_training_rows_nested"] = True
            record["reference_identity"] = condition == "E8A_clients_3_reference"
            (OUT / f"seed_{seed}" / condition / "condition_result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            all_records.append(record)
            all_rounds.extend(rounds)
            seed_results.append(record)
            print(f"seed={seed} {condition}: F1={record['macro_f1']:.4f}, steps={record['total_optimizer_steps']}, runtime={record['runtime_sec']:.1f}s", flush=True)

        # Per-seed regression: common E8 reference must reproduce prior E7 H0.
        e7_metrics_path = E7_ROOT / f"seed_{seed}" / "H0_homogeneous_3" / "test_metrics.json"
        e7_metric = json.loads(e7_metrics_path.read_text(encoding="utf-8"))
        e8_ref = next(r for r in seed_results if r["condition"] == "E8A_clients_3_reference")
        if not np.isclose(e8_ref["macro_f1"], float(e7_metric["macro_f1"]), atol=1e-12, rtol=0):
            raise AssertionError(f"E8 common reference did not reproduce E7 H0 for seed {seed}: {e8_ref['macro_f1']} != {e7_metric['macro_f1']}")
        if not np.array_equal(np.asarray(e8_ref["confusion_matrix"]), np.asarray(ast.literal_eval(e7_metric["confusion_matrix"]))):
            raise AssertionError(f"E8 common reference confusion matrix differs from E7 H0 for seed {seed}")
        reference_rows.append({"seed": seed, "e7_macro_f1": float(e7_metric["macro_f1"]),
                               "e8_macro_f1": e8_ref["macro_f1"], "exact_match": True})

    df = pd.DataFrame([{k: v for k, v in r.items() if k not in {"per_class", "confusion_matrix", "client_records", "partition_indices", "split_content_hashes"}} for r in all_records])
    df.to_csv(OUT / "per_seed_condition_results.csv", index=False)
    pd.DataFrame(all_rounds).to_csv(OUT / "round_metrics_all.csv", index=False)
    pd.DataFrame([{"seed": r["seed"], "condition": r["condition"], **c} for r in all_records for c in r["per_class"]]).to_csv(OUT / "class_metrics_all.csv", index=False)
    conf = {f"{r['seed']}/{r['condition']}": r["confusion_matrix"] for r in all_records}
    (OUT / "confusion_matrices.json").write_text(json.dumps(conf, indent=2), encoding="utf-8")

    summary = []
    for condition, frame in df.groupby("condition", sort=False):
        item = {"condition": condition, "n_seeds": int(len(frame))}
        for metric in ["accuracy", "balanced_accuracy", "macro_f1", "runtime_sec", "total_comm_bytes", "total_optimizer_steps", "peak_rss_bytes_sampled"]:
            item[f"{metric}_mean"] = float(frame[metric].mean())
            item[f"{metric}_sd"] = float(frame[metric].std(ddof=1))
        summary.append(item)
    pd.DataFrame(summary).to_csv(OUT / "mean_sd_by_condition.csv", index=False)
    references = df[df.condition == "E8A_clients_3_reference"].set_index("seed")
    paired = []
    for condition in df.condition.unique():
        if condition == "E8A_clients_3_reference":
            continue
        current = df[df.condition == condition].set_index("seed")
        for seed in SEEDS:
            paired.append({"condition": condition, "reference": "E8A_clients_3_reference",
                           "seed": seed,
                           "macro_f1_delta": float(current.loc[seed, "macro_f1"] - references.loc[seed, "macro_f1"]),
                           "balanced_accuracy_delta": float(current.loc[seed, "balanced_accuracy"] - references.loc[seed, "balanced_accuracy"]),
                           "accuracy_delta": float(current.loc[seed, "accuracy"] - references.loc[seed, "accuracy"])})
    pd.DataFrame(paired).to_csv(OUT / "paired_differences_vs_reference.csv", index=False)
    (OUT / "data_identity_by_seed.json").write_text(json.dumps(identity, indent=2), encoding="utf-8")
    (OUT / "reference_regression.json").write_text(json.dumps(reference_rows, indent=2), encoding="utf-8")
    manifest = {
        "experiment": "E8 multi-seed reference-consistent v2 software scalability study",
        "seeds": SEEDS, "config": str(CONFIG.relative_to(ROOT)), "clients": CLIENTS,
        "training_scales": SIZES, "validation": 1000, "test": 5000, "alpha": ALPHA,
        "rank": RANK, "kernel_subsample": SUBSAMPLE, "learning_rate": 0.20,
        "local_epochs_full_budget": 3, "rounds": 5, "aggregation": "sample-weighted FedAvg",
        "dp": "off", "readout_noise": "off",
        "common_reference": "per-seed exact E7 H0 fixed 600 train/1000 validation/5000 test; reused once for E8-A K3 and E8-B N600",
        "step_matched_controls": {"K5": [2, 2, 2, 1, 2], "K8": [2, 1, 1, 1, 1, 1, 1, 1], "total_steps_each": 45},
        "training_extensions": "1,800 extra unique feature rows per seed appended to that seed's E7 600-row train; selected from seed-specific 2,400 source candidate and excluded if matching any base train/validation/test feature row",
        "preprocessing": "use archived E7 train-only encoding for 600 common reference; refit scaler/PCA on train rows only for 1,200 and 2,400",
        "test_policy": "checkpoint selected by validation Macro-F1 only; test after selection",
        "network": "not measured; in-process sequential software simulation",
        "python": sys.version, "platform": platform.platform(),
        "no_prior_results_overwritten": True,
        "validation_test_duplicate_limitations": "Exact content duplicates exist in archived E7 splits (source record IDs absent); per-seed audits and sensitivity bounds are in the preflight audit folder.",
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"E8 multiseed complete: {OUT}", flush=True)


if __name__ == "__main__":
    main()
