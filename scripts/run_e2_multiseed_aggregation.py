"""Three-seed E2 aggregation ablation with validation-only checkpoint choice."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml
from sklearn.svm import SVC

from src.config import load_config
from src.data_pipeline import build_quantum_dataset, iid_partition_indices
from src.federation import (
    FedQKSVMClient,
    FedQKSVMServer,
    _evaluation_report_wire_roundtrip,
    _partition_evaluation_data,
    _squared_hinge_gradient,
    _sum_confusion_matrices,
)
from src.metrics import evaluate_confusion_matrix
from src.quantum_kernel import compute_kernel_matrix


OUT = ROOT / "results" / "e2_multiseed_aggregation_seed42_123_2026_20261020"
CONFIG = ROOT / "configs" / "academic_rare_class.yaml"
E1_42 = ROOT / "results" / "academic_e1_rare_class_seed42_20261019" / "data" / "sampled_splits.npz"
SEEDS = (42, 123, 2026)
METHODS = ("fed_sample", "fed_class_noise")


def array_hash(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.shape).encode("ascii"))
    h.update(a.dtype.str.encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def split_hash(X: np.ndarray, y: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.column_stack([X, y])).view(np.uint8)).hexdigest()


def metric_row(cm: np.ndarray, names: list[str]) -> dict:
    m = evaluate_confusion_matrix(
        cm, class_names=names, task="multiclass", model_name="E2", 
        experiment_name="multiseed_aggregation", seed=0,
        n_train=600, n_test=int(cm.sum()), print_report=False,
    )
    per_class = {}
    for i, name in enumerate(names):
        support = int(cm[i].sum())
        tp = int(cm[i, i])
        predicted = int(cm[:, i].sum())
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        per_class[name] = {
            "precision": precision, "recall": recall, "f1": f1,
            "support": support,
        }
    return {
        "accuracy": float(m.accuracy),
        "balanced_accuracy": float(m.balanced_accuracy),
        "macro_f1": float(m.macro_f1),
        "confusion_matrix": np.asarray(cm, dtype=int).tolist(),
        "per_class": per_class,
    }


def eval_indices(y: np.ndarray, n_clients: int, seed: int) -> list[np.ndarray]:
    """Indices equivalent to _partition_evaluation_data without copying X rows."""
    rng = np.random.default_rng(seed)
    rows: list[list[int]] = [[] for _ in range(n_clients)]
    for label in np.unique(y):
        class_rows = np.flatnonzero(y == label)
        rng.shuffle(class_rows)
        for k, part in enumerate(np.array_split(class_rows, n_clients)):
            rows[k].extend(part.tolist())
    result = []
    for row in rows:
        rng.shuffle(row)
        result.append(np.asarray(row, dtype=int))
    return result


def local_confusion_reports(
    phi: np.ndarray,
    y: np.ndarray,
    indices: list[np.ndarray],
    W: np.ndarray,
    bias: np.ndarray,
    names: list[str],
    include_loss: bool = False,
) -> list[dict]:
    reports = []
    for k, ix in enumerate(indices):
        pred = np.argmax(phi[ix] @ W + bias[None, :], axis=1)
        cm = np.zeros((len(names), len(names)), dtype=np.int64)
        np.add.at(cm, (y[ix], pred), 1)
        loss = None
        if include_loss:
            _, _, loss = _squared_hinge_gradient(phi[ix], y[ix], W, bias)
        local = {
            "client_id": k, "confusion_matrix": cm,
            "n_examples": int(len(ix)), "hinge_loss": loss,
        }
        reports.append(_evaluation_report_wire_roundtrip(local))
    return reports


def load_seed_data(seed: int, cfg, seed_dir: Path) -> dict:
    if seed == 42:
        z = np.load(E1_42, allow_pickle=True)
        data = {
            "X_train": z["Xtr"], "X_train_enc": z["Ztr"], "y_train": z["ytr"],
            "X_val": z["Xv"], "X_val_enc": z["Zv"], "y_val": z["yv"],
            "X_test": z["Xte"], "X_test_enc": z["Zte"], "y_test": z["yte"],
            "class_names": z["names"].tolist(),
        }
        source = "archived academic E1 rare-class seed-42 split"
    else:
        cfg.data.random_seed = seed
        data = build_quantum_dataset(
            cfg.data, seed=seed, results_dir=str(seed_dir / "data_pipeline"),
            preprocessor_save_path=str(seed_dir / "preprocessor.pkl"),
        )
        source = "academic rare-class sampler; preprocessing fit on this seed's train split"
    expected = (600, 1000, 5000)
    actual = (len(data["y_train"]), len(data["y_val"]), len(data["y_test"]))
    if actual != expected:
        raise RuntimeError(f"seed {seed}: expected split sizes {expected}, got {actual}")
    return data | {"split_source": source}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUT}")
    cfg = load_config(str(CONFIG))
    raw_cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if raw_cfg["data"]["n_train_quantum"] != 600 or raw_cfg["data"]["n_val_quantum"] != 1000 or raw_cfg["data"]["n_test_quantum"] != 5000:
        raise RuntimeError("Academic rare-class split sizes changed")
    if raw_cfg["federated"]["kernel_subsample"] != 64:
        raise RuntimeError("Expected kernel_subsample=64")
    OUT.mkdir(parents=True)
    all_test_rows: list[dict] = []
    all_seed_summaries: dict[str, dict] = {}
    seed_manifests: dict[str, dict] = {}
    overall_start = time.perf_counter()

    for seed in SEEDS:
        seed_start = time.perf_counter()
        seed_dir = OUT / f"seed_{seed}"
        seed_dir.mkdir()
        data = load_seed_data(seed, cfg, seed_dir)
        Xtr, Xv, Xte = data["X_train_enc"], data["X_val_enc"], data["X_test_enc"]
        ytr, yv, yte = data["y_train"], data["y_val"], data["y_test"]
        names = list(data["class_names"])
        if len(names) != 9:
            raise RuntimeError(f"seed {seed}: expected 9 classes, got {len(names)}")

        # Save sampled rows and row identities for exact reproducibility.
        split_path = seed_dir / "sampled_splits.npz"
        np.savez_compressed(
            split_path, Xtr=data["X_train"], Ztr=Xtr, ytr=ytr,
            Xv=data["X_val"], Zv=Xv, yv=yv,
            Xte=data["X_test"], Zte=Xte, yte=yte,
            names=np.asarray(names),
        )
        hashes = {
            "train": split_hash(data["X_train"], ytr),
            "validation": split_hash(data["X_val"], yv),
            "test": split_hash(data["X_test"], yte),
        }
        train_parts = iid_partition_indices(ytr, n_clients=3, seed=seed)
        if not np.array_equal(np.sort(np.concatenate(train_parts)), np.arange(len(ytr))):
            raise AssertionError("client partition does not cover train exactly once")
        val_ix = eval_indices(yv, 3, seed + 71)
        test_ix = eval_indices(yte, 3, seed + 97)
        if sorted(np.concatenate(val_ix).tolist()) != list(range(len(yv))):
            raise AssertionError("validation shards do not cover validation exactly once")
        if sorted(np.concatenate(test_ix).tolist()) != list(range(len(yte))):
            raise AssertionError("test shards do not cover test exactly once")

        server_init = FedQKSVMServer(
            n_clients=3, n_qubits=4, C=5.0, aggregation="fed_sample",
            class_weight_exp=0.5, noise_weight_exp=0.5, max_sv=16, seed=seed,
        )
        initial = server_init.initialize(
            None, None, n_classes=len(names), landmark_source="synthetic",
            angle_min=0.0, angle_max=float(np.pi),
        )
        if initial.nystrom_transform.shape[1] != 16:
            raise RuntimeError(f"seed {seed}: expected rank 16")
        landmarks = initial.support_vectors.copy()
        transform = initial.nystrom_transform.copy()
        feature_map_key = hashlib.sha256()
        for array in (landmarks, transform):
            a = np.ascontiguousarray(array)
            feature_map_key.update(str(a.shape).encode("ascii"))
            feature_map_key.update(a.dtype.str.encode("ascii"))
            feature_map_key.update(a.tobytes())
        feature_map_key_hex = feature_map_key.hexdigest()

        # A single shared rank-16 feature map feeds the central SVC and both
        # federated aggregators; no validation/test data selects landmarks.
        feature_start = time.perf_counter()
        Ktr_lm, _ = compute_kernel_matrix(Xtr, landmarks, show_progress=False, desc=f"s{seed}-train-map")
        Kv_lm, _ = compute_kernel_matrix(Xv, landmarks, show_progress=False, desc=f"s{seed}-val-map")
        Phi_tr, Phi_val = Ktr_lm @ transform, Kv_lm @ transform
        shared_feature_time = time.perf_counter() - feature_start

        # Fixed central Nyström SVC; C and class weighting are not tuned here.
        central_start = time.perf_counter()
        K_train_nys = Phi_tr @ Phi_tr.T
        central = SVC(kernel="precomputed", C=5.0, class_weight="balanced", random_state=seed)
        central.fit(K_train_nys, ytr)
        pred_c_val = central.predict(Phi_val @ Phi_tr.T)
        central_val_cm = np.zeros((len(names), len(names)), dtype=np.int64)
        np.add.at(central_val_cm, (yv, pred_c_val), 1)
        central_val_metrics = metric_row(central_val_cm, names)
        central_fit_time = time.perf_counter() - central_start

        # Construct exactly the same clients and class-covering subsamples for
        # both aggregation variants; preseed their shared Phi/K caches.
        clients = []
        for k, row_ix in enumerate(train_parts):
            xv_k, yv_k = Xv[val_ix[k]], yv[val_ix[k]]
            xt_k, yt_k = Xte[test_ix[k]], yte[test_ix[k]]
            client = FedQKSVMClient(
                client_id=k, X_local_enc=Xtr[row_ix], y_local=ytr[row_ix],
                n_qubits=4, C=5.0, kernel_subsample=64, privacy_mode="locality",
                class_names=names, seed=seed + k, optimizer="sgd", local_epochs=3,
                learning_rate=0.20, regularization=0.2,
                multiclass_strategy="crammer_singer",
                X_validation_local=xv_k, y_validation_local=yv_k,
                X_test_local=xt_k, y_test_local=yt_k,
            )
            client._cached_phi_local = Phi_tr[row_ix[client._idx_sub]].copy()
            client._cached_feature_map_key = feature_map_key_hex
            client.K_local, _ = compute_kernel_matrix(
                client.X_sub, show_progress=False, desc=f"s{seed}-client{k}-quality-kernel"
            )
            clients.append(client)

        method_summaries: dict[str, dict] = {}
        method_rounds: list[dict] = []
        selected_states: dict[str, tuple[FedQKSVMServer, object]] = {}
        for method in METHODS:
            server = FedQKSVMServer(
                n_clients=3, n_qubits=4, C=5.0, aggregation=method,
                class_weight_exp=0.5, noise_weight_exp=0.5, max_sv=16, seed=seed,
            )
            server.global_state = copy.deepcopy(initial)
            server.global_state.round_num = 0
            server.global_state.round_metrics = []
            method_start = time.perf_counter()
            val_candidates = []
            for round_num in range(1, 6):
                contributions = [c.local_round(server.global_state, round_num) for c in clients]
                state, round_metrics = server.aggregate(contributions, round_num)
                reports = local_confusion_reports(
                    Phi_val, yv, val_ix, state.global_coefficients, state.global_bias,
                    names, include_loss=True,
                )
                val_cm = _sum_confusion_matrices(reports, len(names))
                val_metrics = metric_row(val_cm, names)
                server.record_local_evaluation(
                    round_metrics, "validation", val_cm,
                    sum(int(x["report_upload_bytes"]) for x in reports),
                    global_loss=float(np.average(
                        [x["hinge_loss"] for x in reports],
                        weights=[x["n_examples"] for x in reports],
                    )),
                )
                local_scores = [c.evaluate_broadcast_model(state) for c in clients]
                server.record_client_scores(round_metrics, local_scores)
                server.global_state.round_metrics[-1] = round_metrics
                val_candidates.append((val_metrics["macro_f1"], round_num, copy.deepcopy(state)))
                method_rounds.append({
                    "seed": seed, "aggregation": method, "round": round_num,
                    "validation": val_metrics,
                    "model_delta_norm": round_metrics["model_delta_norm"],
                    "global_coefficient_norm": round_metrics["global_coefficient_norm"],
                    "client_update_norms": round_metrics["client_update_norms"],
                    "client_gradient_norms": [list(c._last_epoch_gradient_norms) for c in clients],
                    "client_local_epoch_losses": [list(c._last_epoch_losses) for c in clients],
                    "client_class_subsample_support": [c.gradient_subsample_class_counts for c in clients],
                    "sample_fractions": [float(x.n_samples / sum(c.n_samples for c in contributions)) for x in contributions],
                    "aggregation_weights": round_metrics["aggregation_weights"],
                    "kernel_quality": round_metrics.get("client_kernel_quality"),
                    "round_upload_bytes": int(round_metrics["round_upload_bytes"]),
                    "round_download_bytes": int(round_metrics["round_download_bytes"]),
                    "cumulative_communication_bytes": int(round_metrics["total_comm_bytes"]),
                    "round_time_sec": float(round_metrics["round_time_sec"]),
                })
            # Macro-F1 only; ties select fewer rounds (earliest checkpoint).
            _, selected_round, selected_state = max(
                val_candidates, key=lambda x: (x[0], -x[1])
            )
            selected_metrics = next(x for x in val_candidates if x[1] == selected_round)[0]
            selected_states[method] = (server, selected_state)
            method_summaries[method] = {
                "selected_round": selected_round,
                "validation_macro_f1": float(selected_metrics),
                "validation": next(
                    x["validation"] for x in method_rounds
                    if x["seed"] == seed and x["aggregation"] == method and x["round"] == selected_round
                ),
                "training_wall_sec": float(time.perf_counter() - method_start),
                "communication_before_test": {
                    "upload_bytes": int(server.cumulative_upload_bytes),
                    "download_bytes": int(server.cumulative_download_bytes),
                    "total_bytes": int(server.cumulative_upload_bytes + server.cumulative_download_bytes),
                },
            }

        # Test is opened once all validation checkpoint choices are frozen.
        test_map_start = time.perf_counter()
        Kte_lm, _ = compute_kernel_matrix(Xte, landmarks, show_progress=False, desc=f"s{seed}-test-map")
        Phi_test = Kte_lm @ transform
        test_map_time = time.perf_counter() - test_map_start
        test_models = {}
        for method, (server, state) in selected_states.items():
            reports = local_confusion_reports(
                Phi_test, yte, test_ix, state.global_coefficients, state.global_bias,
                names, include_loss=True,
            )
            cm = _sum_confusion_matrices(reports, len(names))
            server.record_local_evaluation(
                server.global_state.round_metrics[-1], "test", cm,
                sum(int(x["report_upload_bytes"]) for x in reports),
                global_loss=float(np.average(
                    [x["hinge_loss"] for x in reports],
                    weights=[x["n_examples"] for x in reports],
                )),
            )
            metrics = metric_row(cm, names)
            method_summaries[method]["test"] = metrics
            method_summaries[method]["selected_round"] = int(state.round_num)
            test_report_bytes = sum(int(x["report_upload_bytes"]) for x in reports)
            selected_round_entry = next(
                x for x in method_rounds
                if x["seed"] == seed and x["aggregation"] == method
                and x["round"] == int(state.round_num)
            )
            method_summaries[method]["selected_checkpoint_communication"] = {
                "upload_bytes_including_test_report": int(
                    selected_round_entry["cumulative_communication_bytes"] + test_report_bytes
                ),
                "selected_round_cumulative_before_test": int(
                    selected_round_entry["cumulative_communication_bytes"]
                ),
                "test_report_upload_bytes": int(test_report_bytes),
                "note": "Communication if the validation-selected checkpoint were the deployed run; the five-round validation sweep cost is reported separately.",
            }
            method_summaries[method]["communication"] = {
                "upload_bytes": int(server.cumulative_upload_bytes),
                "download_bytes": int(server.cumulative_download_bytes),
                "total_bytes": int(server.cumulative_upload_bytes + server.cumulative_download_bytes),
            }
            test_models[method] = metrics

        central_test_start = time.perf_counter()
        pred_c_test = central.predict(Phi_test @ Phi_tr.T)
        central_test_cm = np.zeros((len(names), len(names)), dtype=np.int64)
        np.add.at(central_test_cm, (yte, pred_c_test), 1)
        central_test_metrics = metric_row(central_test_cm, names)
        central_test_time = time.perf_counter() - central_test_start
        central_summary = {
            "validation": central_val_metrics,
            "test": central_test_metrics,
            "communication": {"upload_bytes": 0, "download_bytes": 0, "total_bytes": 0},
            "runtime": {
                "fit_sec": central_fit_time,
                "test_inference_sec": central_test_time,
                "shared_feature_map_sec": shared_feature_time + test_map_time,
            },
        }

        # Capture row identity and client partitions for audit/reproduction.
        (seed_dir / "client_train_indices.json").write_text(json.dumps([
            {"client_id": k, "train_indices": ix.tolist(),
             "class_counts": {names[int(c)]: int(n) for c, n in zip(*np.unique(ytr[ix], return_counts=True))},
             "gradient_subsample_indices": train_parts[k][clients[k]._idx_sub].tolist()}
            for k, ix in enumerate(train_parts)
        ], indent=2), encoding="utf-8")
        (seed_dir / "metrics.json").write_text(json.dumps({
            "seed": seed, "sizes": {"train": len(ytr), "validation": len(yv), "test": len(yte)},
            "split_source": data["split_source"], "split_hashes": hashes,
            "class_names": names,
            "supports": {split: {names[int(c)]: int(n) for c, n in zip(*np.unique(y, return_counts=True))}
                         for split, y in (("train", ytr), ("validation", yv), ("test", yte))},
            "central_nystrom_rank16_svc": central_summary,
            "federated": method_summaries,
            "test_feature_map_shared_all_models": True,
            "same_train_val_test_and_landmarks_for_federated_methods": True,
            "landmarks_sha256": array_hash(landmarks),
            "nystrom_transform_sha256": array_hash(transform),
            "shared_feature_map_generation_sec": float(shared_feature_time + test_map_time),
            "wall_sec_seed": float(time.perf_counter() - seed_start),
        }, indent=2), encoding="utf-8")
        with (seed_dir / "round_validation.csv").open("w", newline="", encoding="utf-8") as f:
            flat = []
            for entry in method_rounds:
                flat.append({k: entry[k] for k in (
                    "seed", "aggregation", "round", "model_delta_norm",
                    "global_coefficient_norm", "round_upload_bytes",
                    "round_download_bytes", "cumulative_communication_bytes", "round_time_sec",
                )} | {
                    "validation_accuracy": entry["validation"]["accuracy"],
                    "validation_balanced_accuracy": entry["validation"]["balanced_accuracy"],
                    "validation_macro_f1": entry["validation"]["macro_f1"],
                })
            writer = csv.DictWriter(f, fieldnames=list(flat[0]))
            writer.writeheader(); writer.writerows(flat)
        (seed_dir / "round_diagnostics.json").write_text(json.dumps(method_rounds, indent=2), encoding="utf-8")
        for model, metrics in [("Central-Nystrom-SVC-rank16", central_test_metrics), *[(m, test_models[m]) for m in METHODS]]:
            all_test_rows.append({
                "seed": seed, "model": model,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "selected_round": (method_summaries[model]["selected_round"] if model in method_summaries else None),
                "communication_bytes": (method_summaries[model]["communication"]["total_bytes"] if model in method_summaries else 0),
                "selected_checkpoint_communication_bytes": (method_summaries[model]["selected_checkpoint_communication"]["upload_bytes_including_test_report"] if model in method_summaries else 0),
                "runtime_sec": (method_summaries[model]["training_wall_sec"] + shared_feature_time + test_map_time if model in method_summaries else central_fit_time + central_test_time + shared_feature_time + test_map_time),
            })
        all_seed_summaries[str(seed)] = {
            "central": central_summary,
            "fed_sample": method_summaries["fed_sample"],
            "fed_class_noise": method_summaries["fed_class_noise"],
        }
        seed_manifests[str(seed)] = {
            "split_hashes": hashes, "split_source": data["split_source"],
            "landmarks_sha256": array_hash(landmarks),
            "nystrom_transform_sha256": array_hash(transform),
            "client_train_sizes": [len(x) for x in train_parts],
        }

    # Per-seed model table and sample-standard-deviation summaries.
    with (OUT / "per_seed_model_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_test_rows[0]))
        writer.writeheader(); writer.writerows(all_test_rows)
    aggregate_rows = []
    for model in ("Central-Nystrom-SVC-rank16", "fed_sample", "fed_class_noise"):
        rows = [r for r in all_test_rows if r["model"] == model]
        aggregate_rows.append({
            "model": model,
            "accuracy_mean": float(np.mean([r["accuracy"] for r in rows])),
            "accuracy_sd": float(np.std([r["accuracy"] for r in rows], ddof=1)),
            "balanced_accuracy_mean": float(np.mean([r["balanced_accuracy"] for r in rows])),
            "balanced_accuracy_sd": float(np.std([r["balanced_accuracy"] for r in rows], ddof=1)),
            "macro_f1_mean": float(np.mean([r["macro_f1"] for r in rows])),
            "macro_f1_sd": float(np.std([r["macro_f1"] for r in rows], ddof=1)),
            "communication_bytes_mean": float(np.mean([r["communication_bytes"] for r in rows])),
            "runtime_sec_mean": float(np.mean([r["runtime_sec"] for r in rows])),
        })
    with (OUT / "three_seed_mean_sd.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregate_rows[0]))
        writer.writeheader(); writer.writerows(aggregate_rows)

    # Per-class seed-level results and mean/sample SD for every model.
    class_rows = []
    for model in ("Central-Nystrom-SVC-rank16", *METHODS):
        for class_name in json.loads((OUT / "seed_42" / "metrics.json").read_text(encoding="utf-8"))["class_names"]:
            seed_values = []
            for seed in SEEDS:
                record = json.loads((OUT / f"seed_{seed}" / "metrics.json").read_text(encoding="utf-8"))
                result = (record["central_nystrom_rank16_svc"] if model.startswith("Central")
                          else record["federated"][model])
                per_class = result["test"]["per_class"][class_name]
                seed_values.append({"seed": seed, **per_class})
            for item in seed_values:
                class_rows.append({"model": model, "class": class_name, **item})
            class_rows.append({
                "model": model, "class": class_name, "seed": "mean±sd",
                "precision": f"{np.mean([x['precision'] for x in seed_values]):.6f} ± {np.std([x['precision'] for x in seed_values], ddof=1):.6f}",
                "recall": f"{np.mean([x['recall'] for x in seed_values]):.6f} ± {np.std([x['recall'] for x in seed_values], ddof=1):.6f}",
                "f1": f"{np.mean([x['f1'] for x in seed_values]):.6f} ± {np.std([x['f1'] for x in seed_values], ddof=1):.6f}",
                "support": int(seed_values[0]["support"]),
            })
    with (OUT / "class_metrics_per_seed_and_mean_sd.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(class_rows[0]))
        writer.writeheader(); writer.writerows(class_rows)

    # Paired quality-weighted minus sample-only aggregation deltas by seed.
    paired = []
    for seed in SEEDS:
        a = all_seed_summaries[str(seed)]["fed_sample"]["test"]
        b = all_seed_summaries[str(seed)]["fed_class_noise"]["test"]
        paired.append({"seed": seed, **{
            key: float(b[key] - a[key])
            for key in ("accuracy", "balanced_accuracy", "macro_f1")
        }})
    (OUT / "aggregation_paired_differences.json").write_text(json.dumps({
        "per_seed_quality_weighted_minus_fedavg": paired,
        "mean": {key: float(np.mean([r[key] for r in paired])) for key in ("accuracy", "balanced_accuracy", "macro_f1")},
        "sample_sd": {key: float(np.std([r[key] for r in paired], ddof=1)) for key in ("accuracy", "balanced_accuracy", "macro_f1")},
    }, indent=2), encoding="utf-8")

    (OUT / "manifest.json").write_text(json.dumps({
        "experiment": "E2 three-seed FedAvg versus kernel-quality-weighted aggregation ablation",
        "config": str(CONFIG.relative_to(ROOT)), "seeds": list(SEEDS),
        "sizes": {"train": 600, "validation": 1000, "test": 5000},
        "rank": 16, "kernel_subsample": 64,
        "optimizer": {"learning_rate": 0.20, "local_epochs": 3, "rounds": 5, "regularization": 0.2,
                      "multiclass_strategy": "crammer_singer"},
        "aggregations": list(METHODS), "central_control": "Nyström rank-16 SVC C=5 class_weight=balanced",
        "selection": "validation Macro-F1 only; checkpoint among rounds 1-5, ties prefer fewer rounds",
        "test_evaluation": "after validation checkpoint selection; one final test evaluation per model and seed",
        "seed_details": seed_manifests,
        "old_results_modified": False, "E3_E9_started": False,
        "runtime_sec_total": time.perf_counter() - overall_start,
    }, indent=2), encoding="utf-8")
    print(OUT)
    print(json.dumps(aggregate_rows, indent=2))


if __name__ == "__main__":
    main()

