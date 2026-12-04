"""E5 single-seed client-update DP utility pilot with validation-only selection."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml

from src.config import load_config
from src.federation import (
    FedQKSVMClient,
    FedQKSVMServer,
    _evaluation_report_wire_roundtrip,
    _sum_confusion_matrices,
)
from src.metrics import evaluate_confusion_matrix
from src.quantum_kernel import compute_kernel_matrix

CONFIG = ROOT / "configs" / "academic_rare_class.yaml"
E4_DIR = ROOT / "results" / "e4_aggregation_multiseed_seed42_123_2026_20261020"
SOURCE = E4_DIR / "seed_42"
OUT = ROOT / "results" / "e5_dp_mechanism_diagnostic_seed42_alpha1_20261020"
EPSILONS = (0.5, 1.0, 2.0, 5.0)
DELTA = 1e-5
CLIP_NORM = 1.0
SEED = 42


def sha(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.shape).encode("ascii"))
    h.update(a.dtype.str.encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


def split_hash(x: np.ndarray, y: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(np.column_stack([x, y])).view(np.uint8)
    ).hexdigest()


def shard_ids(y: np.ndarray, n_clients: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    rows = [[] for _ in range(n_clients)]
    for cls in np.unique(y):
        indices = np.flatnonzero(y == cls)
        rng.shuffle(indices)
        for client, part in enumerate(np.array_split(indices, n_clients)):
            rows[client].extend(part.tolist())
    for row in rows:
        rng.shuffle(row)
    return [np.asarray(row, dtype=int) for row in rows]


def evaluate(phi: np.ndarray, y: np.ndarray, shards: list[np.ndarray], state, names, split: str) -> dict:
    confusion = np.zeros((len(names), len(names)), dtype=np.int64)
    reports = []
    for client_id, indices in enumerate(shards):
        pred = np.argmax(
            phi[indices] @ state.global_coefficients + state.global_bias[None, :],
            axis=1,
        )
        client_confusion = np.zeros_like(confusion)
        np.add.at(client_confusion, (y[indices], pred), 1)
        reports.append(_evaluation_report_wire_roundtrip({
            "client_id": client_id,
            "confusion_matrix": client_confusion,
            "n_examples": len(indices),
        }))
        confusion += client_confusion
    m = evaluate_confusion_matrix(
        confusion, class_names=names, task="multiclass", model_name="Fed-QKSVM-Nystrom",
        experiment_name=f"E5-DP-{split}", seed=SEED, n_train=600,
        n_test=int(confusion.sum()), print_report=False,
    )
    per_class = {}
    for i, name in enumerate(names):
        support = int(confusion[i].sum())
        predicted = int(confusion[:, i].sum())
        tp = int(confusion[i, i])
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": precision, "recall": recall, "f1": f1, "support": support,
        }
    return {
        "accuracy": float(m.accuracy),
        "balanced_accuracy": float(m.balanced_accuracy),
        "macro_f1": float(m.macro_f1),
        "confusion_matrix": confusion.astype(int).tolist(),
        "per_class": per_class,
        "report_upload_bytes": int(sum(r["report_upload_bytes"] for r in reports)),
    }


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    load_config(str(CONFIG))
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert [cfg["data"][k] for k in ("n_train_quantum", "n_val_quantum", "n_test_quantum")] == [600, 1000, 5000]
    assert cfg["federated"]["n_clients"] == 3

    started = time.perf_counter()
    OUT.mkdir(parents=True)
    z = np.load(SOURCE / "fixed_splits_and_map.npz", allow_pickle=True)
    Xtr, Xv, Xte = z["Ztr"], z["Zv"], z["Zte"]
    ytr, yv, yte = z["ytr"], z["yv"], z["yte"]
    names = z["names"].tolist()
    landmarks, transform = z["landmarks"], z["transform"]
    assert (len(ytr), len(yv), len(yte), len(names)) == (600, 1000, 5000, 9)

    split_hashes = {
        "train": split_hash(z["Xtr"], ytr),
        "validation": split_hash(z["Xv"], yv),
        "test": split_hash(z["Xte"], yte),
    }
    old_seed_manifest = json.loads((SOURCE / "seed_manifest.json").read_text(encoding="utf-8"))
    assert split_hashes == old_seed_manifest["split_hashes"]
    old_e4 = json.loads((SOURCE / "alpha_1_metrics.json").read_text(encoding="utf-8"))
    e4_partition = json.loads((SOURCE / "client_partitions.json").read_text(encoding="utf-8"))["1.0"]
    client_indices = [np.asarray(ids, dtype=int) for ids in e4_partition["train_indices_by_client"]]
    assert e4_partition["same_rows_and_map_across_methods"]
    assert len(client_indices) == 3 and sum(map(len, client_indices)) == 600

    # The shared map is the archived E4 seed-42 map; it was fit without test rows.
    map_hashes = {"landmarks": sha(landmarks), "transform": sha(transform)}
    e4_map = {
        "landmarks": old_seed_manifest["landmarks_sha256"],
        "transform": old_seed_manifest["transform_sha256"],
    }
    assert map_hashes == e4_map
    Ktr, _ = compute_kernel_matrix(Xtr, landmarks, show_progress=False, desc="E5 train map")
    Phi_tr = Ktr @ transform
    Kv, _ = compute_kernel_matrix(Xv, landmarks, show_progress=False, desc="E5 validation map")
    Phi_v = Kv @ transform

    validation_shards = shard_ids(yv, 3, SEED + 71)
    trained = {}
    round_records = []
    results = {}
    conditions = [("A_clip_off_noise_off", False, None),
                  ("B_clip_on_noise_off", True, None)] + [
                      (f"{letter}_epsilon_{e:g}", True, e)
                      for letter, e in zip("CDEF", EPSILONS)
                  ]
    common_weights = None
    for condition, clipping_on, epsilon in conditions:
        is_dp = epsilon is not None
        # Deterministic initialization reproduces the fixed E4 public synthetic map.
        server = FedQKSVMServer(
            n_clients=3, n_qubits=4, C=5.0, aggregation="uniform",
            class_weight_exp=0.5, noise_weight_exp=0.5, max_sv=16, seed=SEED,
        )
        state = server.initialize(None, None, n_classes=9, landmark_source="synthetic", angle_min=0.0, angle_max=float(np.pi))
        assert np.array_equal(state.support_vectors, landmarks)
        assert np.allclose(state.nystrom_transform, transform, atol=0.0, rtol=0.0)
        clients = []
        for k, indices in enumerate(client_indices):
            client = FedQKSVMClient(
                client_id=k, X_local_enc=Xtr[indices], y_local=ytr[indices], n_qubits=4,
                C=5.0, kernel_subsample=64,
                privacy_mode="dp" if is_dp else ("clip" if clipping_on else "locality"),
                dp_epsilon=float(epsilon) if is_dp else float("inf"),
                dp_delta=DELTA, dp_clip_norm=CLIP_NORM, dp_rounds=5,
                dp_randomness_mode="simulation" if is_dp else None,
                class_names=names, seed=SEED + k, optimizer="sgd", local_epochs=3,
                learning_rate=0.20, regularization=0.20,
                multiclass_strategy="crammer_singer",
                X_validation_local=Xv[validation_shards[k]],
                y_validation_local=yv[validation_shards[k]],
            )
            client._cached_phi_local = Phi_tr[indices[client._idx_sub]].copy()
            # Same client row IDs and common feature transform for every condition.
            assert np.array_equal(client.X_local_enc, Xtr[indices])
            clients.append(client)

        checkpoints = []
        method_rounds = []
        run_start = time.perf_counter()
        for round_num in range(1, 6):
            contributions = [c.local_round(server.global_state, round_num) for c in clients]
            local_norms = []
            clipped_norms = []
            realized_noise_norms = []
            sigma_values = []
            clip_scales = []
            noise_seeds = []
            for k, contribution in enumerate(contributions):
                if is_dp:
                    d = clients[k]._last_dp_diagnostics
                    local_norms.append(d["preclip_norm"])
                    clipped_norms.append(d["postclip_norm"])
                    realized_noise_norms.append(d["realized_noise_norm"])
                    sigma_values.append(d["noise_std"])
                    clip_scales.append(d["clip_scale"])
                    noise_seeds.append(d["noise_seed"])
                else:
                    if clipping_on:
                        d = clients[k]._last_dp_diagnostics
                        local_norms.append(d["preclip_norm"])
                        clipped_norms.append(d["postclip_norm"])
                        clip_scales.append(d["clip_scale"])
                    else:
                        raw_norm = float(np.linalg.norm(np.r_[
                            contribution.gradient.ravel(), contribution.bias_gradient.ravel()
                        ]))
                        local_norms.append(raw_norm)
                        clipped_norms.append(raw_norm)
                        clip_scales.append(1.0)
                    realized_noise_norms.append(0.0)
                    sigma_values.append(0.0)
                    noise_seeds.append(None)
            new_state, round_metrics = server.aggregate(contributions, round_num)
            if common_weights is None:
                common_weights = round_metrics["aggregation_weights"]
            assert np.allclose(round_metrics["aggregation_weights"], common_weights)
            val = evaluate(Phi_v, yv, validation_shards, new_state, names, "validation")
            # Validation confusion counts are client-local but not noised. They are
            # explicitly outside this update-only DP mechanism and are used only
            # for checkpoint choice in this pilot.
            server.record_local_evaluation(
                round_metrics, "validation", np.asarray(val["confusion_matrix"], dtype=np.int64),
                report_upload_bytes=val["report_upload_bytes"],
            )
            server.global_state.round_metrics[-1] = round_metrics
            checks = []
            for k, c in enumerate(clients):
                d = c._last_dp_diagnostics if is_dp else {}
                checks.append({
                    "client_id": k, "preclip_update_norm_local_diagnostic": local_norms[k],
                    "postclip_update_norm_local_diagnostic": clipped_norms[k],
                    "postmechanism_update_norm": round_metrics["client_update_norms"][k],
                    "clip_scale_local_diagnostic": clip_scales[k],
                    "noise_std_per_coordinate": sigma_values[k],
                    "sigma_over_preclip_update_norm": sigma_values[k] / max(local_norms[k], 1e-12),
                    "realized_noise_l2_norm": realized_noise_norms[k],
                    "realized_noise_l2_over_preclip_norm": realized_noise_norms[k] / max(local_norms[k], 1e-12),
                    "noise_seed": noise_seeds[k],
                    "per_round_epsilon": d.get("per_round_epsilon"),
                    "per_round_delta": d.get("per_round_delta"),
                    "l2_sensitivity": d.get("l2_sensitivity"),
                })
            entry = {
                "condition": condition, "epsilon": epsilon, "round": round_num,
                "validation": val,
                "client_update_norms_after_mechanism": round_metrics["client_update_norms"],
                "model_delta_norm": round_metrics["model_delta_norm"],
                "aggregation_weights": round_metrics["aggregation_weights"],
                "round_upload_bytes": round_metrics["round_upload_bytes"],
                "round_download_bytes": round_metrics["round_download_bytes"],
                "round_time_sec": round_metrics["round_time_sec"],
                "client_local_update_diagnostics": checks,
                "aggregation_weights": round_metrics["aggregation_weights"],
            }
            round_records.append(entry)
            method_rounds.append(entry)
            checkpoints.append((val["macro_f1"], round_num, copy.deepcopy(new_state)))
        _, selected_round, selected_state = max(checkpoints, key=lambda x: (x[0], -x[1]))
        results[condition] = {
            "epsilon": epsilon, "delta": DELTA if is_dp else None,
            "selected_round": selected_round,
            "selected_validation": next(x["validation"] for x in method_rounds if x["round"] == selected_round),
            "validation_macro_f1_by_round": [x["validation"]["macro_f1"] for x in method_rounds],
            "client_update_norms_after_mechanism_by_round": [x["client_update_norms_after_mechanism"] for x in method_rounds],
            "aggregation_weights_by_round": [x["aggregation_weights"] for x in method_rounds],
            "communication_before_test": {
                "upload_bytes": server.cumulative_upload_bytes,
                "download_bytes": server.cumulative_download_bytes,
                "total_bytes": server.cumulative_upload_bytes + server.cumulative_download_bytes,
            },
            "training_wall_sec": time.perf_counter() - run_start,
        }
        trained[condition] = selected_state

    # All model and round choices are frozen before touching test labels/features.
    Kte, _ = compute_kernel_matrix(Xte, landmarks, show_progress=False, desc="E5 test map after validation selection")
    Phi_te = Kte @ transform
    test_shards = shard_ids(yte, 3, SEED + 97)
    for condition, clipping_on, epsilon in conditions:
        results[condition]["test"] = evaluate(Phi_te, yte, test_shards, trained[condition], names, "test")
        results[condition]["test_report_upload_bytes"] = results[condition]["test"]["report_upload_bytes"]

    # Verify every diagnostic uses the same equal-client aggregation rule.
    client_sizes = [int(len(ix)) for ix in client_indices]
    for condition, clipping_on, epsilon in conditions:
        weights = results[condition]["aggregation_weights_by_round"][0]
        results[condition]["aggregation_semantics"] = "uniform_equal_client_weights"
        results[condition]["first_round_aggregation_weights"] = weights

    results_payload = {
        "experiment": "E5 differential privacy mechanism diagnostic",
        "config": str(CONFIG.relative_to(ROOT)), "seed": SEED, "alpha": 1.0,
        "sizes": {"train": 600, "validation": 1000, "test": 5000},
        "rank": 16, "kernel_subsample": 64, "learning_rate": 0.20,
        "local_epochs": 3, "rounds": 5, "clients": 3,
        "aggregation": "Uniform Averaging in all six diagnostic conditions",
        "condition_definitions": {
            "A_clip_off_noise_off": {"clipping": False, "gaussian_noise": False},
            "B_clip_on_noise_off": {"clipping": True, "gaussian_noise": False},
            **{f"{letter}_epsilon_{e:g}": {"clipping": True, "gaussian_noise": True, "epsilon": e}
               for letter, e in zip("CDEF", EPSILONS)},
        },
        "client_sizes_by_fixed_alpha1_partition": client_sizes,
        "split_hashes": split_hashes, "map_hashes": map_hashes,
        "same_split_partition_and_map_for_all_conditions": True,
        "privacy_mechanism": {
            "unit": "client-level replacement adjacency per clipped model update",
            "neighbor_definition": "replace one client's entire local dataset contribution while keeping other clients fixed",
            "mechanism": "analytic Gaussian, joint coefficient+bias delta",
            "epsilon_grid": list(EPSILONS), "delta": DELTA,
            "clip_norm": CLIP_NORM, "sensitivity": 2.0 * CLIP_NORM,
            "composition": "basic across 5 rounds; epsilon/5 and delta/5 per client update; all 3 clients participate each round; no sampling amplification",
            "randomness": "NumPy default_rng with deterministic recorded seed per client/round; reproducible experiment noise, not cryptographic randomness",
            "scope": "only the client model update vector is clipped/noised; validation metrics/checkpoint choice, test metrics, client identity, participation, initialization/configuration, and any external outputs are outside the mechanism",
            "secure_aggregation": False,
            "sample_level_dp": False,
            "end_to_end_dp_claim": False,
        },
        "selection": "validation Macro-F1; earliest round breaks ties; no test-based selection",
        "conditions": results,
        "round_diagnostics": round_records,
        "test_access_policy": "test features and labels evaluated only after all checkpoints were selected",
        "wall_sec": time.perf_counter() - started,
    }
    (OUT / "e5_results.json").write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
    (OUT / "run_manifest.json").write_text(json.dumps({
        "config": str(CONFIG.relative_to(ROOT)), "seed": SEED, "alpha": 1.0,
        "epsilon": [None, *EPSILONS], "delta": DELTA, "clip_norm": CLIP_NORM,
        "privacy_unit": "client-level update replacement adjacency",
        "noise_seeds_recorded": True,
        "split_source": str((SOURCE / "fixed_splits_and_map.npz").relative_to(ROOT)),
        "partition_source": str((SOURCE / "client_partitions.json").relative_to(ROOT)),
        "selection": "validation Macro-F1 only",
        "test_used_after_selection": True,
        "wall_sec": results_payload["wall_sec"],
    }, indent=2), encoding="utf-8")
    print(f"E5 DP pilot complete: {OUT}", flush=True)


if __name__ == "__main__":
    main()
