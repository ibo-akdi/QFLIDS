"""Controlled, validation-selected E2 optimizer diagnostic (seed 42 only)."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml

from src.data_pipeline import iid_partition_indices
from src.federation import (
    FedQKSVMClient,
    FedQKSVMServer,
    _partition_evaluation_data,
    _sum_confusion_matrices,
    _squared_hinge_gradient,
)


OUT = ROOT / "results" / "e2_optimizer_diagnostic_seed42_20261020"
SPLITS = ROOT / "results" / "academic_e1_rare_class_seed42_20261019" / "data" / "sampled_splits.npz"
CONFIG = ROOT / "configs" / "academic_rare_class.yaml"
PRIOR = ROOT / "results" / "fed_qksvm_diagnostics_rare_seed42_20261020_v3" / "test_reports.json"


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.dtype.str.encode())
    h.update(a.tobytes())
    return h.hexdigest()


def score_confusion(cm: np.ndarray) -> dict:
    support = cm.sum(axis=1)
    tp = np.diag(cm).astype(float)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros_like(tp), where=cm.sum(axis=0) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    total = max(int(cm.sum()), 1)
    return {
        "accuracy": float(tp.sum() / total),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": cm.astype(int).tolist(),
        "per_class": {
            str(i): {"precision": float(precision[i]), "recall": float(recall[i]),
                     "f1": float(f1[i]), "support": int(support[i])}
            for i in range(len(tp))
        },
    }


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert cfg["data"]["n_train_quantum"] == 600
    assert cfg["data"]["n_val_quantum"] == 1000
    assert cfg["data"]["n_test_quantum"] == 5000
    assert cfg["federated"]["kernel_subsample"] == 64
    seed = 42
    data = np.load(SPLITS, allow_pickle=True)
    Xtr, Xv, Xte = data["Ztr"], data["Zv"], data["Zte"]
    ytr, yv, yte = data["ytr"], data["yv"], data["yte"]
    names = data["names"].tolist()
    assert (len(ytr), len(yv), len(yte)) == (600, 1000, 5000)

    # Reuse the exact seeded train partition and validation/test local shards.
    train_parts = iid_partition_indices(ytr, 3, seed=seed)
    assert sorted(np.concatenate(train_parts).tolist()) == list(range(len(ytr)))
    val_parts = _partition_evaluation_data(Xv, yv, 3, seed=seed + 71)
    test_parts = _partition_evaluation_data(Xte, yte, 3, seed=seed + 97)
    clients = []
    for k, idx in enumerate(train_parts):
        xv_k, yv_k = val_parts[k]
        xt_k, yt_k = test_parts[k]
        client = FedQKSVMClient(
            client_id=k, X_local_enc=Xtr[idx], y_local=ytr[idx],
            n_qubits=4, C=5.0, kernel_subsample=64, privacy_mode="locality",
            class_names=names, seed=seed + k, optimizer="sgd", local_epochs=1,
            learning_rate=0.1, regularization=0.2,
            multiclass_strategy="crammer_singer",
            X_validation_local=xv_k, y_validation_local=yv_k,
            X_test_local=xt_k, y_test_local=yt_k,
        )
        clients.append(client)

    # A single synthetic landmark map is shared by all conditions.
    seed_server = FedQKSVMServer(
        n_clients=3, n_qubits=4, C=5.0,
        aggregation=cfg["federated"]["aggregation"],
        class_weight_exp=cfg["federated"]["class_weight_exponent"],
        noise_weight_exp=cfg["federated"]["noise_weight_exponent"],
        max_sv=16, seed=seed,
    )
    initial_state = seed_server.initialize(
        None, None, n_classes=len(names), landmark_source="synthetic",
        angle_min=cfg["data"]["angle_range_min"],
        # Match the previously saved seed-42 map exactly (the config's decimal
        # endpoint differs from np.pi by a few ulps).
        angle_max=float(np.pi),
    )
    if initial_state.nystrom_transform.shape[1] != 16:
        raise RuntimeError(f"Expected Nyström rank 16, got {initial_state.nystrom_transform.shape[1]}")
    # Verify the rank-16 shared map matches the prior controlled diagnostic.
    prior_map = np.load(ROOT / "results/fed_qksvm_diagnostics_rare_seed42_20261020_v3/features/rank16_train_features.npz")
    prior_landmarks = prior_map["anchors"]
    prior_transform = prior_map["transform"]
    assert np.array_equal(initial_state.support_vectors, prior_landmarks)
    assert np.allclose(initial_state.nystrom_transform, prior_transform, rtol=1e-5, atol=1e-8)
    # Use the archived transform verbatim so the central SVC reference and this
    # federated sweep are represented in exactly the same feature coordinates.
    initial_state.nystrom_transform = prior_transform.copy()
    map_hashes = {
        "landmarks": sha256_array(initial_state.support_vectors),
        "transform": sha256_array(initial_state.nystrom_transform),
    }

    conditions = [(0.05, 1), (0.10, 1), (0.20, 1)]
    round_rows: list[dict] = []
    support_rows: list[dict] = []
    run_rows: list[dict] = []
    total_start = time.time()
    best_lr = None
    best_lr_score = -1.0
    for lr, epochs in conditions:
        server = FedQKSVMServer(
            n_clients=3, n_qubits=4, C=5.0, aggregation="fed_class_noise",
            class_weight_exp=0.5, noise_weight_exp=0.5, max_sv=16, seed=seed,
        )
        server.global_state = copy.deepcopy(initial_state)
        server.global_state.round_num = 0
        server.global_state.round_metrics = []
        for c in clients:
            c.learning_rate, c.local_epochs = lr, epochs
        condition_start = time.time()
        for r in range(1, 6):
            old_w = server.global_state.global_coefficients.copy()
            old_b = server.global_state.global_bias.copy()
            contributions = []
            for c in clients:
                contribution = c.local_round(server.global_state, r)
                gw, gb, weighted_loss = _squared_hinge_gradient(
                    c._last_features, c._last_labels, old_w, old_b,
                    "crammer_singer", class_weighting=True,
                )
                uw, ub, unweighted_loss = _squared_hinge_gradient(
                    c._last_features, c._last_labels, old_w, old_b,
                    "crammer_singer", class_weighting=False,
                )
                present, counts = np.unique(c.y_sub, return_counts=True)
                for class_id, count in zip(present, counts):
                    support_rows.append({
                        "learning_rate": lr, "local_epochs": epochs, "round": r,
                        "client_id": c.client_id, "class": names[int(class_id)],
                        "gradient_support": int(count),
                        "client_train_support": int(np.sum(c.y_local == class_id)),
                    })
                contribution._diagnostic = {
                    "gradient_norm_initial": float(np.linalg.norm(np.r_[gw.ravel(), gb.ravel()])),
                    "unweighted_gradient_norm": float(np.linalg.norm(np.r_[uw.ravel(), ub.ravel()])),
                    "gradient_cosine_balanced_vs_unweighted": float(
                        np.dot(np.r_[gw.ravel(), gb.ravel()], np.r_[uw.ravel(), ub.ravel()]) /
                        max(np.linalg.norm(np.r_[gw.ravel(), gb.ravel()]) *
                            np.linalg.norm(np.r_[uw.ravel(), ub.ravel()]), 1e-12)
                    ),
                    "balanced_loss_initial": weighted_loss,
                    "unweighted_loss_initial": unweighted_loss,
                    "epoch_losses": c._last_epoch_losses,
                    "epoch_gradient_norms": c._last_epoch_gradient_norms,
                    "delta_norm": float(np.linalg.norm(np.r_[contribution.gradient.ravel(), contribution.bias_gradient.ravel()])),
                    "gradient_support": {names[int(i)]: int(n) for i, n in zip(present, counts)},
                }
                contributions.append(contribution)

            state, aggregate_metrics = server.aggregate(contributions, r)
            val_reports = [c.evaluate_local_split(state, "validation") for c in clients]
            val_cm = _sum_confusion_matrices(val_reports, len(names))
            val_score = score_confusion(val_cm)
            if r in (2, 5):
                entry = {
                    "learning_rate": lr, "local_epochs": epochs, "round": r,
                    "regularization": 0.2, "aggregation": "fed_class_noise",
                    "validation": val_score,
                    "model_delta_norm": aggregate_metrics["model_delta_norm"],
                    "global_coefficient_norm": aggregate_metrics["global_coefficient_norm"],
                    "client_aggregation": [],
                }
                for j, (contrib, weight) in enumerate(zip(contributions, aggregate_metrics["aggregation_weights"])):
                    d = contrib._diagnostic
                    entry["client_aggregation"].append({
                        "client_id": j, "n_train": int(contrib.n_samples),
                        "sample_fraction": float(contrib.n_samples / sum(x.n_samples for x in contributions)),
                        "kernel_quality": float(contrib.kernel_quality),
                        "actual_fed_class_noise_weight": float(weight),
                        **d,
                    })
                round_rows.append(entry)
                run_rows.append({
                    "learning_rate": lr, "local_epochs": epochs, "round": r,
                    "validation_accuracy": val_score["accuracy"],
                    "validation_balanced_accuracy": val_score["balanced_accuracy"],
                    "validation_macro_f1": val_score["macro_f1"],
                    "model_delta_norm": aggregate_metrics["model_delta_norm"],
                    "global_coefficient_norm": aggregate_metrics["global_coefficient_norm"],
                    "elapsed_sec": time.time() - condition_start,
                })
                if r == 5 and val_score["macro_f1"] > best_lr_score:
                    best_lr_score, best_lr = val_score["macro_f1"], lr

    # Test local-epoch effect only for the validation-best LR.
    lr, epochs = best_lr, 3
    server = FedQKSVMServer(
        n_clients=3, n_qubits=4, C=5.0, aggregation="fed_class_noise",
        class_weight_exp=0.5, noise_weight_exp=0.5, max_sv=16, seed=seed,
    )
    server.global_state = copy.deepcopy(initial_state)
    server.global_state.round_num = 0
    server.global_state.round_metrics = []
    for c in clients:
        c.learning_rate, c.local_epochs = lr, epochs
    condition_start = time.time()
    for r in range(1, 6):
        old_w = server.global_state.global_coefficients.copy()
        old_b = server.global_state.global_bias.copy()
        contributions = []
        for c in clients:
            contribution = c.local_round(server.global_state, r)
            gw, gb, weighted_loss = _squared_hinge_gradient(
                c._last_features, c._last_labels, old_w, old_b,
                "crammer_singer", class_weighting=True,
            )
            uw, ub, unweighted_loss = _squared_hinge_gradient(
                c._last_features, c._last_labels, old_w, old_b,
                "crammer_singer", class_weighting=False,
            )
            present, counts = np.unique(c.y_sub, return_counts=True)
            for class_id, count in zip(present, counts):
                support_rows.append({"learning_rate": lr, "local_epochs": epochs,
                                     "round": r, "client_id": c.client_id,
                                     "class": names[int(class_id)], "gradient_support": int(count),
                                     "client_train_support": int(np.sum(c.y_local == class_id))})
            contribution._diagnostic = {
                "gradient_norm_initial": float(np.linalg.norm(np.r_[gw.ravel(), gb.ravel()])),
                "unweighted_gradient_norm": float(np.linalg.norm(np.r_[uw.ravel(), ub.ravel()])),
                "gradient_cosine_balanced_vs_unweighted": float(
                    np.dot(np.r_[gw.ravel(), gb.ravel()], np.r_[uw.ravel(), ub.ravel()]) /
                    max(np.linalg.norm(np.r_[gw.ravel(), gb.ravel()]) *
                        np.linalg.norm(np.r_[uw.ravel(), ub.ravel()]), 1e-12)
                ),
                "balanced_loss_initial": weighted_loss,
                "unweighted_loss_initial": unweighted_loss,
                "epoch_losses": c._last_epoch_losses,
                "epoch_gradient_norms": c._last_epoch_gradient_norms,
                "delta_norm": float(np.linalg.norm(np.r_[contribution.gradient.ravel(), contribution.bias_gradient.ravel()])),
                "gradient_support": {names[int(i)]: int(n) for i, n in zip(present, counts)},
            }
            contributions.append(contribution)
        state, aggregate_metrics = server.aggregate(contributions, r)
        val_reports = [c.evaluate_local_split(state, "validation") for c in clients]
        val_score = score_confusion(_sum_confusion_matrices(val_reports, len(names)))
        if r in (2, 5):
            entry = {"learning_rate": lr, "local_epochs": epochs, "round": r,
                     "regularization": 0.2, "aggregation": "fed_class_noise",
                     "validation": val_score, "model_delta_norm": aggregate_metrics["model_delta_norm"],
                     "global_coefficient_norm": aggregate_metrics["global_coefficient_norm"],
                     "client_aggregation": []}
            for j, (contrib, weight) in enumerate(zip(contributions, aggregate_metrics["aggregation_weights"])):
                entry["client_aggregation"].append({
                    "client_id": j, "n_train": int(contrib.n_samples),
                    "sample_fraction": float(contrib.n_samples / sum(x.n_samples for x in contributions)),
                    "kernel_quality": float(contrib.kernel_quality),
                    "actual_fed_class_noise_weight": float(weight), **contrib._diagnostic,
                })
            round_rows.append(entry)
            run_rows.append({"learning_rate": lr, "local_epochs": epochs, "round": r,
                             "validation_accuracy": val_score["accuracy"],
                             "validation_balanced_accuracy": val_score["balanced_accuracy"],
                             "validation_macro_f1": val_score["macro_f1"],
                             "model_delta_norm": aggregate_metrics["model_delta_norm"],
                             "global_coefficient_norm": aggregate_metrics["global_coefficient_norm"],
                             "elapsed_sec": time.time() - condition_start})

    # Freeze selection on validation Macro-F1; fixed deterministic tie-break uses fewer epochs/rounds.
    candidate = sorted(
        round_rows,
        key=lambda row: (row["validation"]["macro_f1"],
                         -row["local_epochs"], -row["round"]),
        reverse=True,
    )[0]
    best = (candidate["learning_rate"], candidate["local_epochs"], candidate["round"])
    # Refit only the selected candidate from the same initial state; then one final test pass.
    final_server = FedQKSVMServer(
        n_clients=3, n_qubits=4, C=5.0, aggregation="fed_class_noise",
        class_weight_exp=0.5, noise_weight_exp=0.5, max_sv=16, seed=seed,
    )
    final_server.global_state = copy.deepcopy(initial_state)
    final_server.global_state.round_num = 0
    final_server.global_state.round_metrics = []
    for c in clients:
        c.learning_rate, c.local_epochs = best[0], best[1]
    for r in range(1, best[2] + 1):
        contributions = [c.local_round(final_server.global_state, r) for c in clients]
        state, _ = final_server.aggregate(contributions, r)
    test_reports = [c.evaluate_local_split(state, "test") for c in clients]
    test_cm = _sum_confusion_matrices(test_reports, len(names))
    test_score = score_confusion(test_cm)
    test_score["per_class"] = {
        names[int(i)]: value for i, value in test_score["per_class"].items()
    }
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "validation_rounds.json").write_text(json.dumps(round_rows, indent=2), encoding="utf-8")
    with (OUT / "round_client_gradient_support.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["learning_rate", "local_epochs", "round", "client_id", "class", "gradient_support", "client_train_support"])
        writer.writeheader(); writer.writerows(support_rows)
    with (OUT / "validation_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(run_rows[0]))
        writer.writeheader(); writer.writerows(run_rows)
    (OUT / "selected_test_metrics.json").write_text(json.dumps({
        "selection": {"learning_rate": best[0], "local_epochs": best[1], "round": best[2],
                      "validation_macro_f1": candidate["validation"]["macro_f1"],
                      "validation_balanced_accuracy": candidate["validation"]["balanced_accuracy"]},
        "test": test_score,
        "test_local_client_shards": [int(x["n_examples"]) for x in test_reports],
        "central_nystrom_rank16_reference_test": next(
            row for row in json.loads(PRIOR.read_text(encoding="utf-8"))
            if row.get("model") == "Central-Nystrom-SVC-rank16"
        ),
    }, indent=2), encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps({
        "experiment": "E2 validation-only optimizer diagnostic, then one selected test evaluation",
        "config": str(CONFIG.relative_to(ROOT)), "seed": seed,
        "sizes": {"train": len(ytr), "validation": len(yv), "test": len(yte)},
        "rank": 16, "kernel_subsample": 64, "landmark_source": "synthetic",
        "landmark_hashes": map_hashes,
        "landmarks_match_previous_rank16_diagnostic": True,
        "client_partition_sizes": [len(x) for x in train_parts],
        "client_train_class_counts": [
            {names[int(k)]: int(v) for k, v in zip(*np.unique(ytr[idx], return_counts=True))}
            for idx in train_parts
        ],
        "lr_candidates": [0.05, 0.1, 0.2],
        "local_epoch_conditions": [1, 3], "round_checkpoints": [2, 5],
        "regularization": 0.2, "loss": "locally present-class inverse-frequency weighted Crammer-Singer squared hinge",
        "aggregation": "fed_class_noise; sample fraction multiplied by class-coverage^0.5 and kernel-quality^0.5",
        "selection": "validation Macro-F1 only; deterministic ties prefer fewer local epochs then fewer rounds",
        "test_evaluation_count": 1,
        "previous_results_modified": False, "E3_E9_started": False,
        "runtime_sec_total": time.time() - total_start,
    }, indent=2), encoding="utf-8")
    print(OUT)
    print(json.dumps({"selected": best, "validation_macro_f1": candidate["validation"]["macro_f1"],
                      "test_macro_f1": test_score["macro_f1"], "runtime_sec": time.time()-total_start}, indent=2))


if __name__ == "__main__":
    main()

